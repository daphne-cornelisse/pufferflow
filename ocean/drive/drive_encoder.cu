// Drive observation encoder. Included by src/ocean.cu.
//
// Replaces a single max-pool. Ego, partners, and roads each go through
// Linear -> LayerNorm -> Tanh (width DRIVE_D). A slot is valid when any
// raw feature is non-zero. Partners (MAX_AGENTS) and roads
// (MAX_ROAD_SEGMENT_OBSERVATIONS) then take two paths:
//   masked max (empty slots are -1e4, so an all-masked row stays finite),
//   masked mean (denominator clamped to at least 1),
//   active count / slot count.
// Ego is the only query. Keys and values are the road tokens then the
// partner tokens, split into 4 heads. Q length is 1, so the attention
// kernel is one block per row and does not call into cuDNN. An all-masked
// context writes a zero vector instead of a softmax over underflowed
// scores. The concatenation is Linear -> LayerNorm -> Tanh into the
// recurrent width. Scratch is allocated before capture.

#define DRIVE_D 64
#define DRIVE_HEADS 4
#define DRIVE_HEAD_DIM (DRIVE_D / DRIVE_HEADS)
#define DRIVE_ENC_CHUNK 8192
#define DRIVE_LN_EPS 1.0e-5f
#define DRIVE_LN_ROWS 8
#define DRIVE_MASK_FILL (-1.0e4f)
#define DRIVE_ROAD_CONT (ROAD_FEATURES - 1)
#define DRIVE_ROAD_CLASSES (DRIVEWAY - ROAD_LANE + 1)
#define DRIVE_ROAD_IN (DRIVE_ROAD_CONT + DRIVE_ROAD_CLASSES)
#define DRIVE_KV (MAX_ROAD_SEGMENT_OBSERVATIONS + MAX_AGENTS)
#define DRIVE_ATTN_THREADS 160
#define DRIVE_OFF_EGO 0
#define DRIVE_OFF_RMAX DRIVE_D
#define DRIVE_OFF_RMEAN (2 * DRIVE_D)
#define DRIVE_OFF_RCNT (3 * DRIVE_D)
#define DRIVE_OFF_PMAX (3 * DRIVE_D + 1)
#define DRIVE_OFF_PMEAN (4 * DRIVE_D + 1)
#define DRIVE_OFF_PCNT (5 * DRIVE_D + 1)
#define DRIVE_OFF_ATTN (5 * DRIVE_D + 2)
#define DRIVE_CAT (6 * DRIVE_D + 2)
#define DRIVE_CAT_PAD (((DRIVE_CAT) + 7) & ~7)

struct DriveEncWeights {
    Prec ego_w, ego_b, ego_g, ego_be;
    Prec part_w, part_b, part_g, part_be;
    Prec road_w, road_b, road_g, road_be;
    Prec fc_w, fc_b, fc_g, fc_be;
    int hidden;
};

enum {
    DRIVE_ACC_EGO_B = 0,
    DRIVE_ACC_EGO_BE,
    DRIVE_ACC_EGO_G,
    DRIVE_ACC_PART_B,
    DRIVE_ACC_PART_BE,
    DRIVE_ACC_PART_G,
    DRIVE_ACC_ROAD_B,
    DRIVE_ACC_ROAD_BE,
    DRIVE_ACC_ROAD_G,
    DRIVE_ACC_FC_B,
    DRIVE_ACC_FC_BE,
    DRIVE_ACC_FC_G,
    DRIVE_ACC_N,
};

struct DriveEncActs {
    Prec out, saved_obs;
    Prec ego_w_g, ego_b_g, ego_g_g, ego_be_g;
    Prec part_w_g, part_b_g, part_g_g, part_be_g;
    Prec road_w_g, road_b_g, road_g_g, road_be_g;
    Prec fc_w_g, fc_b_g, fc_g_g, fc_be_g;
    Prec pack_ego, pack_part, pack_road;
    Prec part_valid, road_valid;
    Prec ego_h, ego_ln, ego_emb;
    Prec part_h, part_ln, part_emb;
    Prec road_h, road_ln, road_emb;
    Prec road_max, road_mean, road_count;
    Prec part_max, part_mean, part_count;
    Prec cat, pre, fln, dcat;
    Prec ego_dh, part_dh, road_dh;
    Prec dln, dh, dg;
    Int part_arg, road_arg;
    Float acc[DRIVE_ACC_N];
};

__device__ float drive_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__global__ void drive_fill_kernel(precision_t* dst, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = from_float(v);
    }
}

__global__ void drive_store_kernel(precision_t* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = from_float(src[i]);
    }
}

__global__ void drive_bias_kernel(precision_t* y, const precision_t* b,
        int n, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = from_float(to_float(y[i]) + to_float(b[i % H]));
    }
}

__global__ void drive_colsum_kernel(float* acc, const precision_t* src,
        int rows, int cols, int rows_per) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r0 = blockIdx.y * rows_per;
    if (c >= cols || r0 >= rows) {
        return;
    }
    int r1 = r0 + rows_per;
    if (r1 > rows) {
        r1 = rows;
    }
    float s = 0.0f;
    for (int r = r0; r < r1; r++) {
        s += to_float(src[(long)r * cols + c]);
    }
    atomicAdd(acc + c, s);
}

__global__ void drive_pack_copy_kernel(precision_t* dst,
        const precision_t* obs, int rows, int obs_size,
        int off, int slots, int feat) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * slots * feat;
    if (idx >= total) {
        return;
    }
    int f = idx % feat;
    int tmp = idx / feat;
    int n = tmp % slots;
    int r = tmp / slots;
    dst[idx] = obs[(long)r * obs_size + off + (long)n * feat + f];
}

__global__ void drive_pack_road_kernel(precision_t* dst,
        const precision_t* obs, int rows, int obs_size, int off) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int slots = MAX_ROAD_SEGMENT_OBSERVATIONS;
    int total = rows * slots;
    if (idx >= total) {
        return;
    }
    int n = idx % slots;
    int r = idx / slots;
    const precision_t* src = obs + (long)r * obs_size + off
        + (long)n * ROAD_FEATURES;
    precision_t* d = dst + (long)idx * DRIVE_ROAD_IN;
    for (int k = 0; k < DRIVE_ROAD_CONT; k++) {
        d[k] = src[k];
    }
    int cls = (int)to_float(src[DRIVE_ROAD_CONT]);
    if (cls < 0) {
        cls = 0;
    }
    if (cls >= DRIVE_ROAD_CLASSES) {
        cls = DRIVE_ROAD_CLASSES - 1;
    }
    for (int k = 0; k < DRIVE_ROAD_CLASSES; k++) {
        d[DRIVE_ROAD_CONT + k] = from_float(k == cls ? 1.0f : 0.0f);
    }
}

// A slot is valid when any raw feature is non-zero. Padding is all zeros.
__global__ void drive_valid_kernel(precision_t* dst, const precision_t* obs,
        int rows, int obs_size, int off, int slots, int feat) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * slots;
    if (idx >= total) {
        return;
    }
    int n = idx % slots;
    int r = idx / slots;
    const precision_t* src = obs + (long)r * obs_size + off
        + (long)n * feat;
    int any = 0;
    for (int k = 0; k < feat; k++) {
        if (to_float(src[k]) != 0.0f) {
            any = 1;
        }
    }
    dst[idx] = from_float(any ? 1.0f : 0.0f);
}

__global__ void drive_ln_fwd_kernel(precision_t* y, const precision_t* x,
        const precision_t* gamma, const precision_t* beta, int H, int rows) {
    int row = blockIdx.x * DRIVE_LN_ROWS + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const precision_t* xr = x + (long)row * H;
    precision_t* yr = y + (long)row * H;
    float sum = 0.0f;
    for (int i = lane; i < H; i += 32) {
        sum += to_float(xr[i]);
    }
    float mean = drive_warp_sum(sum) / (float)H;
    float var = 0.0f;
    for (int i = lane; i < H; i += 32) {
        float d = to_float(xr[i]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(drive_warp_sum(var) / (float)H + DRIVE_LN_EPS);
    for (int i = lane; i < H; i += 32) {
        float xhat = (to_float(xr[i]) - mean) * inv;
        yr[i] = from_float(xhat * to_float(gamma[i]) + to_float(beta[i]));
    }
}

__global__ void drive_ln_bwd_kernel(precision_t* dx, precision_t* dgamma,
        const precision_t* dy, const precision_t* x,
        const precision_t* gamma, int H, int rows) {
    int row = blockIdx.x * DRIVE_LN_ROWS + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }
    const precision_t* xr = x + (long)row * H;
    const precision_t* dyr = dy + (long)row * H;
    precision_t* dxr = dx + (long)row * H;
    precision_t* dgr = dgamma + (long)row * H;
    float sum = 0.0f;
    for (int i = lane; i < H; i += 32) {
        sum += to_float(xr[i]);
    }
    float mean = drive_warp_sum(sum) / (float)H;
    float var = 0.0f;
    for (int i = lane; i < H; i += 32) {
        float d = to_float(xr[i]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(drive_warp_sum(var) / (float)H + DRIVE_LN_EPS);
    float s1 = 0.0f;
    float s2 = 0.0f;
    for (int i = lane; i < H; i += 32) {
        float xhat = (to_float(xr[i]) - mean) * inv;
        float dxhat = to_float(dyr[i]) * to_float(gamma[i]);
        s1 += dxhat;
        s2 += dxhat * xhat;
    }
    float mean1 = drive_warp_sum(s1) / (float)H;
    float mean2 = drive_warp_sum(s2) / (float)H;
    for (int i = lane; i < H; i += 32) {
        float xhat = (to_float(xr[i]) - mean) * inv;
        float dxhat = to_float(dyr[i]) * to_float(gamma[i]);
        dxr[i] = from_float(inv * (dxhat - mean1 - xhat * mean2));
        dgr[i] = from_float(to_float(dyr[i]) * xhat);
    }
}

__global__ void drive_tanh_kernel(precision_t* y, const precision_t* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = from_float(tanhf(to_float(x[i])));
    }
}

// dy is the gradient of tanh(x). Writes d(x) = dy * (1 - tanh(x)^2).
__global__ void drive_tanh_bwd_kernel(precision_t* dx, const precision_t* dy,
        const precision_t* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = tanhf(to_float(x[i]));
        dx[i] = from_float(to_float(dy[i]) * (1.0f - t * t));
    }
}

__global__ void drive_set_kernel(precision_t* vmax, int* arg,
        precision_t* vmean, precision_t* count,
        const precision_t* emb, const precision_t* valid,
        int rows, int slots, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * D) {
        return;
    }
    int d = i % D;
    int r = i / D;
    const precision_t* e = emb + (long)r * slots * D + d;
    const precision_t* m = valid + (long)r * slots;
    float best = DRIVE_MASK_FILL;
    int which = 0;
    float sum = 0.0f;
    int n = 0;
    for (int s = 0; s < slots; s++) {
        int ok = to_float(m[s]) > 0.5f;
        if (!ok) {
            continue;
        }
        float v = to_float(e[(long)s * D]);
        if (n == 0 || v > best) {
            best = v;
            which = s;
        }
        sum += v;
        n++;
    }
    if (n == 0) {
        best = DRIVE_MASK_FILL;
        which = 0;
    }
    vmax[i] = from_float(best);
    arg[i] = which;
    float denom = (float)n;
    if (denom < 1.0f) {
        denom = 1.0f;
    }
    vmean[i] = from_float(sum / denom);
    if (d == 0) {
        count[r] = from_float((float)n / (float)slots);
    }
}

__global__ void drive_cat_kernel(precision_t* cat, const precision_t* ego,
        const precision_t* rmax, const precision_t* rmean,
        const precision_t* rcount, const precision_t* pmax,
        const precision_t* pmean, const precision_t* pcount,
        const precision_t* attn, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int width = DRIVE_CAT_PAD;
    if (i >= rows * width) {
        return;
    }
    int c = i % width;
    int r = i / width;
    float v = 0.0f;
    if (c < DRIVE_D) {
        v = to_float(ego[(long)r * DRIVE_D + c]);
    } else if (c < 2 * DRIVE_D) {
        v = to_float(rmax[(long)r * DRIVE_D + (c - DRIVE_D)]);
    } else if (c < 3 * DRIVE_D) {
        v = to_float(rmean[(long)r * DRIVE_D + (c - 2 * DRIVE_D)]);
    } else if (c == DRIVE_OFF_RCNT) {
        v = to_float(rcount[r]);
    } else if (c >= DRIVE_OFF_PMAX && c < DRIVE_OFF_PMAX + DRIVE_D) {
        v = to_float(pmax[(long)r * DRIVE_D + (c - DRIVE_OFF_PMAX)]);
    } else if (c >= DRIVE_OFF_PMEAN && c < DRIVE_OFF_PMEAN + DRIVE_D) {
        v = to_float(pmean[(long)r * DRIVE_D + (c - DRIVE_OFF_PMEAN)]);
    } else if (c == DRIVE_OFF_PCNT) {
        v = to_float(pcount[r]);
    } else if (c >= DRIVE_OFF_ATTN && c < DRIVE_OFF_ATTN + DRIVE_D) {
        v = to_float(attn[(long)r * DRIVE_D + (c - DRIVE_OFF_ATTN)]);
    }
    cat[i] = from_float(v);
}

__device__ void drive_kv_ptr(int kv, int row, const precision_t* road,
        const precision_t* part, const precision_t* road_m,
        const precision_t* part_m, const precision_t** emb,
        int* valid) {
    if (kv < MAX_ROAD_SEGMENT_OBSERVATIONS) {
        *emb = road + ((long)row * MAX_ROAD_SEGMENT_OBSERVATIONS + kv)
            * DRIVE_D;
        *valid = to_float(road_m[(long)row * MAX_ROAD_SEGMENT_OBSERVATIONS
            + kv]) > 0.5f;
    } else {
        int s = kv - MAX_ROAD_SEGMENT_OBSERVATIONS;
        *emb = part + ((long)row * MAX_AGENTS + s) * DRIVE_D;
        *valid = to_float(part_m[(long)row * MAX_AGENTS + s]) > 0.5f;
    }
}

// One row. Q is the ego embedding. K and V are road tokens, then partners.
// All-masked context writes zeros. Stable softmax, scores in float.
__global__ void drive_attn_fwd_kernel(precision_t* attn,
        const precision_t* ego, const precision_t* road,
        const precision_t* part, const precision_t* road_m,
        const precision_t* part_m, int rows) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float q[DRIVE_D];
    __shared__ float scores[DRIVE_HEADS][DRIVE_KV];
    __shared__ int alive;
    if (tid < DRIVE_D) {
        q[tid] = to_float(ego[(long)row * DRIVE_D + tid]);
    }
    if (tid == 0) {
        alive = 0;
    }
    __syncthreads();
    if (tid < DRIVE_KV) {
        const precision_t* e = NULL;
        int ok = 0;
        drive_kv_ptr(tid, row, road, part, road_m, part_m, &e, &ok);
        if (ok) {
            atomicAdd(&alive, 1);
        }
        float scale = 1.0f / sqrtf((float)DRIVE_HEAD_DIM);
        for (int h = 0; h < DRIVE_HEADS; h++) {
            float dot = 0.0f;
            for (int d = 0; d < DRIVE_HEAD_DIM; d++) {
                int f = h * DRIVE_HEAD_DIM + d;
                dot += q[f] * to_float(e[f]);
            }
            scores[h][tid] = ok ? dot * scale : DRIVE_MASK_FILL;
        }
    }
    __syncthreads();
    if (alive == 0) {
        if (tid < DRIVE_D) {
            attn[(long)row * DRIVE_D + tid] = from_float(0.0f);
        }
        return;
    }
    if (tid == 0) {
        for (int h = 0; h < DRIVE_HEADS; h++) {
            float m = scores[h][0];
            for (int i = 1; i < DRIVE_KV; i++) {
                if (scores[h][i] > m) {
                    m = scores[h][i];
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < DRIVE_KV; i++) {
                float e = expf(scores[h][i] - m);
                scores[h][i] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < DRIVE_KV; i++) {
                scores[h][i] *= inv;
            }
        }
    }
    __syncthreads();
    if (tid < DRIVE_D) {
        int h = tid / DRIVE_HEAD_DIM;
        int d = tid - h * DRIVE_HEAD_DIM;
        float acc = 0.0f;
        for (int i = 0; i < DRIVE_KV; i++) {
            const precision_t* e = NULL;
            int ok = 0;
            drive_kv_ptr(i, row, road, part, road_m, part_m, &e, &ok);
            acc += scores[h][i] * to_float(e[h * DRIVE_HEAD_DIM + d]);
        }
        attn[(long)row * DRIVE_D + tid] = from_float(acc);
    }
}

// Adds attention grads into ego_dh (query) and the token grads (key+value).
__global__ void drive_attn_bwd_kernel(precision_t* ego_dh,
        precision_t* road_dh, precision_t* part_dh,
        const precision_t* dattn, const precision_t* ego,
        const precision_t* road, const precision_t* part,
        const precision_t* road_m, const precision_t* part_m, int rows) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float q[DRIVE_D];
    __shared__ float dout[DRIVE_D];
    __shared__ float scores[DRIVE_HEADS][DRIVE_KV];
    __shared__ float ds[DRIVE_HEADS][DRIVE_KV];
    __shared__ int alive;
    if (tid < DRIVE_D) {
        q[tid] = to_float(ego[(long)row * DRIVE_D + tid]);
        dout[tid] = to_float(dattn[(long)row * DRIVE_CAT_PAD
            + DRIVE_OFF_ATTN + tid]);
    }
    if (tid == 0) {
        alive = 0;
    }
    __syncthreads();
    if (tid < DRIVE_KV) {
        const precision_t* e = NULL;
        int ok = 0;
        drive_kv_ptr(tid, row, road, part, road_m, part_m, &e, &ok);
        if (ok) {
            atomicAdd(&alive, 1);
        }
        float scale = 1.0f / sqrtf((float)DRIVE_HEAD_DIM);
        for (int h = 0; h < DRIVE_HEADS; h++) {
            float dot = 0.0f;
            for (int d = 0; d < DRIVE_HEAD_DIM; d++) {
                int f = h * DRIVE_HEAD_DIM + d;
                dot += q[f] * to_float(e[f]);
            }
            scores[h][tid] = ok ? dot * scale : DRIVE_MASK_FILL;
        }
    }
    __syncthreads();
    if (alive == 0) {
        return;
    }
    if (tid == 0) {
        for (int h = 0; h < DRIVE_HEADS; h++) {
            float m = scores[h][0];
            for (int i = 1; i < DRIVE_KV; i++) {
                if (scores[h][i] > m) {
                    m = scores[h][i];
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < DRIVE_KV; i++) {
                float e = expf(scores[h][i] - m);
                scores[h][i] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int i = 0; i < DRIVE_KV; i++) {
                scores[h][i] *= inv;
            }
            float dot_a = 0.0f;
            for (int i = 0; i < DRIVE_KV; i++) {
                const precision_t* e = NULL;
                int ok = 0;
                drive_kv_ptr(i, row, road, part, road_m, part_m, &e, &ok);
                float da = 0.0f;
                for (int d = 0; d < DRIVE_HEAD_DIM; d++) {
                    da += dout[h * DRIVE_HEAD_DIM + d]
                        * to_float(e[h * DRIVE_HEAD_DIM + d]);
                }
                ds[h][i] = da;
                dot_a += scores[h][i] * da;
            }
            float scale = 1.0f / sqrtf((float)DRIVE_HEAD_DIM);
            for (int i = 0; i < DRIVE_KV; i++) {
                ds[h][i] = scores[h][i] * (ds[h][i] - dot_a) * scale;
            }
        }
    }
    __syncthreads();
    if (tid < DRIVE_D) {
        int h = tid / DRIVE_HEAD_DIM;
        int d = tid - h * DRIVE_HEAD_DIM;
        float acc = to_float(ego_dh[(long)row * DRIVE_D + tid]);
        for (int i = 0; i < DRIVE_KV; i++) {
            const precision_t* e = NULL;
            int ok = 0;
            drive_kv_ptr(i, row, road, part, road_m, part_m, &e, &ok);
            acc += ds[h][i] * to_float(e[h * DRIVE_HEAD_DIM + d]);
        }
        ego_dh[(long)row * DRIVE_D + tid] = from_float(acc);
    }
    if (tid < DRIVE_KV) {
        const precision_t* e = NULL;
        int ok = 0;
        drive_kv_ptr(tid, row, road, part, road_m, part_m, &e, &ok);
        (void)e;
        (void)ok;
        precision_t* dst;
        int slot;
        if (tid < MAX_ROAD_SEGMENT_OBSERVATIONS) {
            dst = road_dh;
            slot = tid;
            dst += ((long)row * MAX_ROAD_SEGMENT_OBSERVATIONS + slot)
                * DRIVE_D;
        } else {
            dst = part_dh;
            slot = tid - MAX_ROAD_SEGMENT_OBSERVATIONS;
            dst += ((long)row * MAX_AGENTS + slot) * DRIVE_D;
        }
        for (int f = 0; f < DRIVE_D; f++) {
            int h = f / DRIVE_HEAD_DIM;
            float dk = ds[h][tid] * q[f];
            float dv = scores[h][tid] * dout[f];
            float g = to_float(dst[f]) + dk + dv;
            dst[f] = from_float(g);
        }
    }
}

__global__ void drive_copy_ego_kernel(precision_t* ego_dh,
        const precision_t* dcat, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * DRIVE_D) {
        return;
    }
    int d = i % DRIVE_D;
    int r = i / DRIVE_D;
    ego_dh[i] = dcat[(long)r * DRIVE_CAT_PAD + d];
}

__global__ void drive_pool_bwd_kernel(precision_t* dst, const precision_t* dcat,
        const int* arg, const precision_t* valid, int rows, int slots,
        int max_off, int mean_off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int D = DRIVE_D;
    if (i >= rows * D) {
        return;
    }
    int d = i % D;
    int r = i / D;
    const precision_t* row = dcat + (long)r * DRIVE_CAT_PAD;
    float dmax = to_float(row[max_off + d]);
    float dmean = to_float(row[mean_off + d]);
    int which = arg[i];
    int n = 0;
    for (int s = 0; s < slots; s++) {
        if (to_float(valid[(long)r * slots + s]) > 0.5f) {
            n++;
        }
    }
    if (n == 0) {
        return;
    }
    float inv = 1.0f / (float)n;
    precision_t* base = dst + (long)r * slots * D;
    for (int s = 0; s < slots; s++) {
        if (to_float(valid[(long)r * slots + s]) <= 0.5f) {
            continue;
        }
        float g = to_float(base[(long)s * D + d]);
        g += dmean * inv;
        if (s == which) {
            g += dmax;
        }
        base[(long)s * D + d] = from_float(g);
    }
}

static Prec drive_view(precision_t* data, int rows, int cols) {
    Prec t = {.data = data, .shape = {rows, cols}};
    return t;
}

static void drive_fill(precision_t* dst, float v, int n, cudaStream_t stream) {
    drive_fill_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(dst, v, n);
}

static void drive_bias(precision_t* y, precision_t* b, int rows, int H,
        cudaStream_t stream) {
    int n = rows * H;
    drive_bias_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(y, b, n, H);
}

static void drive_colsum(float* acc, precision_t* src, int rows, int cols,
        cudaStream_t stream) {
    const int rows_per = 512;
    dim3 block(256);
    dim3 grid((cols + 255) / 256, (rows + rows_per - 1) / rows_per);
    drive_colsum_kernel<<<grid, block, 0, stream>>>(
        acc, src, rows, cols, rows_per);
}

static void drive_ln_fwd(precision_t* y, precision_t* x,
        precision_t* gamma, precision_t* beta, int rows, int H,
        cudaStream_t stream) {
    dim3 block(32, DRIVE_LN_ROWS);
    dim3 grid((rows + DRIVE_LN_ROWS - 1) / DRIVE_LN_ROWS);
    drive_ln_fwd_kernel<<<grid, block, 0, stream>>>(
        y, x, gamma, beta, H, rows);
}

static void drive_ln_bwd(precision_t* dx, precision_t* dgamma,
        precision_t* dy, precision_t* x, precision_t* gamma,
        int rows, int H, cudaStream_t stream) {
    dim3 block(32, DRIVE_LN_ROWS);
    dim3 grid((rows + DRIVE_LN_ROWS - 1) / DRIVE_LN_ROWS);
    drive_ln_bwd_kernel<<<grid, block, 0, stream>>>(
        dx, dgamma, dy, x, gamma, H, rows);
}

static void drive_zero_prec(Prec* t, cudaStream_t stream) {
    cudaMemsetAsync(t->data, 0, numel(t->shape) * sizeof(precision_t), stream);
}

static int drive_rows(Prec input) {
    assert(ndim(input.shape) == 2);
    return (int)input.shape[0];
}

static void drive_mlp(Prec x, Prec w, Prec b, Prec g, Prec be,
        Prec h, Prec ln, Prec y, int rows, int width, cudaStream_t stream) {
    puf_mm(&x, &w, &h, stream);
    drive_bias(h.data, b.data, rows, width, stream);
    drive_ln_fwd(ln.data, h.data, g.data, be.data, rows, width, stream);
    int n = rows * width;
    drive_tanh_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
        y.data, ln.data, n);
}

static void drive_mlp_bwd(Prec x, Prec h, Prec ln, Prec demb,
        Prec w, Prec g, Prec dw, Prec* dh, Prec* dln, Prec* dg,
        Float* acc_b, Float* acc_be, Float* acc_g,
        int rows, int width, cudaStream_t stream) {
    int n = rows * width;
    drive_tanh_bwd_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
        dln->data, demb.data, ln.data, n);
    drive_ln_bwd(dh->data, dg->data, dln->data, h.data, g.data,
        rows, width, stream);
    drive_colsum(acc_be->data, dln->data, rows, width, stream);
    drive_colsum(acc_g->data, dg->data, rows, width, stream);
    drive_colsum(acc_b->data, dh->data, rows, width, stream);
    puf_mm_tn(dh, &x, &dw, stream, 1.0f, 1.0f);
}

static void drive_features(DriveEncWeights* ew, DriveEncActs* a,
        const precision_t* obs, int rows, cudaStream_t stream) {
    int D = DRIVE_D;
    int part_n = rows * MAX_AGENTS;
    int road_n = rows * MAX_ROAD_SEGMENT_OBSERVATIONS;
    int ego_n = rows * EGO_FEATURES;
    int part_pack = part_n * PARTNER_FEATURES;
    int road_off = EGO_FEATURES + PARTNER_FEATURES * MAX_AGENTS;
    drive_pack_copy_kernel<<<grid_size(ego_n), BLOCK_SIZE, 0, stream>>>(
        a->pack_ego.data, obs, rows, OBS_SIZE, 0, 1, EGO_FEATURES);
    drive_pack_copy_kernel<<<grid_size(part_pack), BLOCK_SIZE, 0, stream>>>(
        a->pack_part.data, obs, rows, OBS_SIZE, EGO_FEATURES,
        MAX_AGENTS, PARTNER_FEATURES);
    drive_pack_road_kernel<<<grid_size(road_n), BLOCK_SIZE, 0, stream>>>(
        a->pack_road.data, obs, rows, OBS_SIZE, road_off);
    drive_valid_kernel<<<grid_size(part_n), BLOCK_SIZE, 0, stream>>>(
        a->part_valid.data, obs, rows, OBS_SIZE, EGO_FEATURES,
        MAX_AGENTS, PARTNER_FEATURES);
    drive_valid_kernel<<<grid_size(road_n), BLOCK_SIZE, 0, stream>>>(
        a->road_valid.data, obs, rows, OBS_SIZE, road_off,
        MAX_ROAD_SEGMENT_OBSERVATIONS, ROAD_FEATURES);
    drive_mlp(drive_view(a->pack_ego.data, rows, EGO_FEATURES),
        ew->ego_w, ew->ego_b, ew->ego_g, ew->ego_be,
        drive_view(a->ego_h.data, rows, D),
        drive_view(a->ego_ln.data, rows, D),
        drive_view(a->ego_emb.data, rows, D),
        rows, D, stream);
    drive_mlp(drive_view(a->pack_part.data, part_n, PARTNER_FEATURES),
        ew->part_w, ew->part_b, ew->part_g, ew->part_be,
        drive_view(a->part_h.data, part_n, D),
        drive_view(a->part_ln.data, part_n, D),
        drive_view(a->part_emb.data, part_n, D),
        part_n, D, stream);
    drive_mlp(drive_view(a->pack_road.data, road_n, DRIVE_ROAD_IN),
        ew->road_w, ew->road_b, ew->road_g, ew->road_be,
        drive_view(a->road_h.data, road_n, D),
        drive_view(a->road_ln.data, road_n, D),
        drive_view(a->road_emb.data, road_n, D),
        road_n, D, stream);
    drive_set_kernel<<<grid_size(rows * D), BLOCK_SIZE, 0, stream>>>(
        a->part_max.data, a->part_arg.data, a->part_mean.data,
        a->part_count.data, a->part_emb.data, a->part_valid.data,
        rows, MAX_AGENTS, D);
    drive_set_kernel<<<grid_size(rows * D), BLOCK_SIZE, 0, stream>>>(
        a->road_max.data, a->road_arg.data, a->road_mean.data,
        a->road_count.data, a->road_emb.data, a->road_valid.data,
        rows, MAX_ROAD_SEGMENT_OBSERVATIONS, D);
}

static void drive_head(DriveEncWeights* ew, DriveEncActs* a,
        precision_t* y, int rows, cudaStream_t stream) {
    int H = ew->hidden;
    drive_attn_fwd_kernel<<<rows, DRIVE_ATTN_THREADS, 0, stream>>>(
        a->ego_dh.data, a->ego_emb.data, a->road_emb.data, a->part_emb.data,
        a->road_valid.data, a->part_valid.data, rows);
    drive_cat_kernel<<<grid_size(rows * DRIVE_CAT_PAD), BLOCK_SIZE, 0, stream>>>(
        a->cat.data, a->ego_emb.data, a->road_max.data, a->road_mean.data,
        a->road_count.data, a->part_max.data, a->part_mean.data,
        a->part_count.data, a->ego_dh.data, rows);
    Prec cat = drive_view(a->cat.data, rows, DRIVE_CAT_PAD);
    Prec pre = drive_view(a->pre.data, rows, H);
    Prec ln = drive_view(a->fln.data, rows, H);
    Prec out = drive_view(y, rows, H);
    drive_mlp(cat, ew->fc_w, ew->fc_b, ew->fc_g, ew->fc_be,
        pre, ln, out, rows, H, stream);
}

static void drive_chunk_fwd(DriveEncWeights* ew, DriveEncActs* a,
        const precision_t* obs, precision_t* y, int rows,
        cudaStream_t stream) {
    drive_features(ew, a, obs, rows, stream);
    drive_head(ew, a, y, rows, stream);
}

static void drive_chunk_bwd(DriveEncWeights* ew, DriveEncActs* a,
        const precision_t* obs, precision_t* grad, int rows,
        cudaStream_t stream) {
    int D = DRIVE_D;
    int H = ew->hidden;
    int part_n = rows * MAX_AGENTS;
    int road_n = rows * MAX_ROAD_SEGMENT_OBSERVATIONS;
    drive_features(ew, a, obs, rows, stream);
    drive_attn_fwd_kernel<<<rows, DRIVE_ATTN_THREADS, 0, stream>>>(
        a->ego_dh.data, a->ego_emb.data, a->road_emb.data, a->part_emb.data,
        a->road_valid.data, a->part_valid.data, rows);
    drive_cat_kernel<<<grid_size(rows * DRIVE_CAT_PAD), BLOCK_SIZE, 0, stream>>>(
        a->cat.data, a->ego_emb.data, a->road_max.data, a->road_mean.data,
        a->road_count.data, a->part_max.data, a->part_mean.data,
        a->part_count.data, a->ego_dh.data, rows);
    Prec cat = drive_view(a->cat.data, rows, DRIVE_CAT_PAD);
    Prec pre = drive_view(a->pre.data, rows, H);
    Prec fln = drive_view(a->fln.data, rows, H);
    puf_mm(&cat, &ew->fc_w, &pre, stream);
    drive_bias(pre.data, ew->fc_b.data, rows, H, stream);
    drive_ln_fwd(fln.data, pre.data, ew->fc_g.data, ew->fc_be.data,
        rows, H, stream);
    Prec dy = drive_view(grad, rows, H);
    Prec dln = drive_view(a->dln.data, rows, H);
    Prec dh = drive_view(a->dh.data, rows, H);
    Prec dg = drive_view(a->dg.data, rows, H);
    int nout = rows * H;
    drive_tanh_bwd_kernel<<<grid_size(nout), BLOCK_SIZE, 0, stream>>>(
        dln.data, dy.data, fln.data, nout);
    drive_ln_bwd(dh.data, dg.data, dln.data, pre.data, ew->fc_g.data,
        rows, H, stream);
    drive_colsum(a->acc[DRIVE_ACC_FC_BE].data, dln.data, rows, H, stream);
    drive_colsum(a->acc[DRIVE_ACC_FC_G].data, dg.data, rows, H, stream);
    drive_colsum(a->acc[DRIVE_ACC_FC_B].data, dh.data, rows, H, stream);
    puf_mm_tn(&dh, &cat, &a->fc_w_g, stream, 1.0f, 1.0f);
    Prec dcat = drive_view(a->dcat.data, rows, DRIVE_CAT_PAD);
    puf_mm_nn(&dh, &ew->fc_w, &dcat, stream);
    drive_zero_prec(&a->part_dh, stream);
    drive_zero_prec(&a->road_dh, stream);
    drive_copy_ego_kernel<<<grid_size(rows * D), BLOCK_SIZE, 0, stream>>>(
        a->ego_dh.data, a->dcat.data, rows);
    drive_attn_bwd_kernel<<<rows, DRIVE_ATTN_THREADS, 0, stream>>>(
        a->ego_dh.data, a->road_dh.data, a->part_dh.data, a->dcat.data,
        a->ego_emb.data, a->road_emb.data, a->part_emb.data,
        a->road_valid.data, a->part_valid.data, rows);
    drive_pool_bwd_kernel<<<grid_size(rows * D), BLOCK_SIZE, 0, stream>>>(
        a->road_dh.data, a->dcat.data, a->road_arg.data, a->road_valid.data,
        rows, MAX_ROAD_SEGMENT_OBSERVATIONS, DRIVE_OFF_RMAX, DRIVE_OFF_RMEAN);
    drive_pool_bwd_kernel<<<grid_size(rows * D), BLOCK_SIZE, 0, stream>>>(
        a->part_dh.data, a->dcat.data, a->part_arg.data, a->part_valid.data,
        rows, MAX_AGENTS, DRIVE_OFF_PMAX, DRIVE_OFF_PMEAN);
    Prec ego_dln = drive_view(a->dln.data, rows, D);
    Prec ego_dh1 = drive_view(a->dh.data, rows, D);
    Prec ego_dg = drive_view(a->dg.data, rows, D);
    drive_mlp_bwd(drive_view(a->pack_ego.data, rows, EGO_FEATURES),
        drive_view(a->ego_h.data, rows, D),
        drive_view(a->ego_ln.data, rows, D),
        drive_view(a->ego_dh.data, rows, D),
        ew->ego_w, ew->ego_g, a->ego_w_g,
        &ego_dh1, &ego_dln, &ego_dg,
        &a->acc[DRIVE_ACC_EGO_B], &a->acc[DRIVE_ACC_EGO_BE],
        &a->acc[DRIVE_ACC_EGO_G], rows, D, stream);
    Prec part_dln = drive_view(a->dln.data, part_n, D);
    Prec part_dh1 = drive_view(a->dh.data, part_n, D);
    Prec part_dg = drive_view(a->dg.data, part_n, D);
    drive_mlp_bwd(drive_view(a->pack_part.data, part_n, PARTNER_FEATURES),
        drive_view(a->part_h.data, part_n, D),
        drive_view(a->part_ln.data, part_n, D),
        drive_view(a->part_dh.data, part_n, D),
        ew->part_w, ew->part_g, a->part_w_g,
        &part_dh1, &part_dln, &part_dg,
        &a->acc[DRIVE_ACC_PART_B], &a->acc[DRIVE_ACC_PART_BE],
        &a->acc[DRIVE_ACC_PART_G], part_n, D, stream);
    Prec road_dln = drive_view(a->dln.data, road_n, D);
    Prec road_dh1 = drive_view(a->dh.data, road_n, D);
    Prec road_dg = drive_view(a->dg.data, road_n, D);
    drive_mlp_bwd(drive_view(a->pack_road.data, road_n, DRIVE_ROAD_IN),
        drive_view(a->road_h.data, road_n, D),
        drive_view(a->road_ln.data, road_n, D),
        drive_view(a->road_dh.data, road_n, D),
        ew->road_w, ew->road_g, a->road_w_g,
        &road_dh1, &road_dln, &road_dg,
        &a->acc[DRIVE_ACC_ROAD_B], &a->acc[DRIVE_ACC_ROAD_BE],
        &a->acc[DRIVE_ACC_ROAD_G], road_n, D, stream);
}

static Prec drive_enc_forward(void* w, void* activations, Prec input,
        cudaStream_t stream) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    DriveEncActs* a = (DriveEncActs*)activations;
    int B = drive_rows(input);
    assert(a->out.shape[0] == B);
    assert(a->out.shape[1] == ew->hidden);
    const precision_t* obs = input.data;
    if (a->saved_obs.data) {
        puf_copy(&a->saved_obs, &input, stream);
        obs = a->saved_obs.data;
    }
    for (int b0 = 0; b0 < B; b0 += DRIVE_ENC_CHUNK) {
        int rows = B - b0;
        if (rows > DRIVE_ENC_CHUNK) {
            rows = DRIVE_ENC_CHUNK;
        }
        drive_chunk_fwd(ew, a, obs + (long)b0 * OBS_SIZE,
            a->out.data + (long)b0 * ew->hidden, rows, stream);
    }
    return a->out;
}

static void drive_store_acc(Prec* dst, Float* src, cudaStream_t stream) {
    int n = (int)numel(src->shape);
    assert(n == (int)numel(dst->shape));
    drive_store_kernel<<<grid_size(n), BLOCK_SIZE, 0, stream>>>(
        dst->data, src->data, n);
}

static void drive_enc_backward(void* w, void* activations, Prec grad,
        cudaStream_t stream) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    DriveEncActs* a = (DriveEncActs*)activations;
    assert(ndim(grad.shape) == 2);
    assert(grad.shape[1] == ew->hidden);
    int B = (int)grad.shape[0];
    assert(a->saved_obs.data);
    assert(a->saved_obs.shape[0] == B);
    Prec* grads[] = {
        &a->ego_w_g, &a->ego_b_g, &a->ego_g_g, &a->ego_be_g,
        &a->part_w_g, &a->part_b_g, &a->part_g_g, &a->part_be_g,
        &a->road_w_g, &a->road_b_g, &a->road_g_g, &a->road_be_g,
        &a->fc_w_g, &a->fc_b_g, &a->fc_g_g, &a->fc_be_g,
    };
    for (int i = 0; i < 16; i++) {
        drive_zero_prec(grads[i], stream);
    }
    for (int i = 0; i < DRIVE_ACC_N; i++) {
        cudaMemsetAsync(a->acc[i].data, 0,
            numel(a->acc[i].shape) * sizeof(float), stream);
    }
    for (int b0 = 0; b0 < B; b0 += DRIVE_ENC_CHUNK) {
        int rows = B - b0;
        if (rows > DRIVE_ENC_CHUNK) {
            rows = DRIVE_ENC_CHUNK;
        }
        drive_chunk_bwd(ew, a, a->saved_obs.data + (long)b0 * OBS_SIZE,
            grad.data + (long)b0 * ew->hidden, rows, stream);
    }
    drive_store_acc(&a->ego_b_g, &a->acc[DRIVE_ACC_EGO_B], stream);
    drive_store_acc(&a->ego_be_g, &a->acc[DRIVE_ACC_EGO_BE], stream);
    drive_store_acc(&a->ego_g_g, &a->acc[DRIVE_ACC_EGO_G], stream);
    drive_store_acc(&a->part_b_g, &a->acc[DRIVE_ACC_PART_B], stream);
    drive_store_acc(&a->part_be_g, &a->acc[DRIVE_ACC_PART_BE], stream);
    drive_store_acc(&a->part_g_g, &a->acc[DRIVE_ACC_PART_G], stream);
    drive_store_acc(&a->road_b_g, &a->acc[DRIVE_ACC_ROAD_B], stream);
    drive_store_acc(&a->road_be_g, &a->acc[DRIVE_ACC_ROAD_BE], stream);
    drive_store_acc(&a->road_g_g, &a->acc[DRIVE_ACC_ROAD_G], stream);
    drive_store_acc(&a->fc_b_g, &a->acc[DRIVE_ACC_FC_B], stream);
    drive_store_acc(&a->fc_be_g, &a->acc[DRIVE_ACC_FC_BE], stream);
    drive_store_acc(&a->fc_g_g, &a->acc[DRIVE_ACC_FC_G], stream);
}

static void drive_init_mlp(Prec w, Prec b, Prec gamma, Prec beta,
        ulong* seed, cudaStream_t stream) {
    puf_kaiming_init(&w, 1.0f, (*seed)++, stream);
    int n = (int)numel(b.shape);
    drive_fill(b.data, 0.0f, n, stream);
    drive_fill(beta.data, 0.0f, n, stream);
    drive_fill(gamma.data, 1.0f, n, stream);
}

static void drive_enc_init(void* w, ulong* seed, cudaStream_t stream) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    drive_init_mlp(ew->ego_w, ew->ego_b, ew->ego_g, ew->ego_be, seed, stream);
    drive_init_mlp(ew->part_w, ew->part_b, ew->part_g, ew->part_be, seed, stream);
    drive_init_mlp(ew->road_w, ew->road_b, ew->road_g, ew->road_be, seed, stream);
    drive_init_mlp(ew->fc_w, ew->fc_b, ew->fc_g, ew->fc_be, seed, stream);
}

static void drive_reg_vec(Allocator* alloc, Prec* t, int n) {
    *t = (Prec){.shape = {n}};
    alloc_register(alloc, t);
}

static void drive_reg_mat(Allocator* alloc, Prec* t, int rows, int cols) {
    *t = (Prec){.shape = {rows, cols}};
    alloc_register(alloc, t);
}

static void drive_reg_mlp(Allocator* alloc, int width, int feat,
        Prec* w, Prec* b, Prec* gamma, Prec* beta) {
    drive_reg_mat(alloc, w, width, feat);
    drive_reg_vec(alloc, b, width);
    drive_reg_vec(alloc, gamma, width);
    drive_reg_vec(alloc, beta, width);
}

static void drive_reg_scratch(DriveEncActs* a, Allocator* alloc, int H) {
    int D = DRIVE_D;
    int rows = DRIVE_ENC_CHUNK;
    int part_n = rows * MAX_AGENTS;
    int road_n = rows * MAX_ROAD_SEGMENT_OBSERVATIONS;
    drive_reg_mat(alloc, &a->pack_ego, rows, EGO_FEATURES);
    drive_reg_mat(alloc, &a->pack_part, part_n, PARTNER_FEATURES);
    drive_reg_mat(alloc, &a->pack_road, road_n, DRIVE_ROAD_IN);
    drive_reg_mat(alloc, &a->part_valid, rows, MAX_AGENTS);
    drive_reg_mat(alloc, &a->road_valid, rows, MAX_ROAD_SEGMENT_OBSERVATIONS);
    drive_reg_mat(alloc, &a->ego_h, rows, D);
    drive_reg_mat(alloc, &a->ego_ln, rows, D);
    drive_reg_mat(alloc, &a->ego_emb, rows, D);
    drive_reg_mat(alloc, &a->part_h, part_n, D);
    drive_reg_mat(alloc, &a->part_ln, part_n, D);
    drive_reg_mat(alloc, &a->part_emb, part_n, D);
    drive_reg_mat(alloc, &a->road_h, road_n, D);
    drive_reg_mat(alloc, &a->road_ln, road_n, D);
    drive_reg_mat(alloc, &a->road_emb, road_n, D);
    drive_reg_mat(alloc, &a->road_max, rows, D);
    drive_reg_mat(alloc, &a->road_mean, rows, D);
    drive_reg_vec(alloc, &a->road_count, rows);
    drive_reg_mat(alloc, &a->part_max, rows, D);
    drive_reg_mat(alloc, &a->part_mean, rows, D);
    drive_reg_vec(alloc, &a->part_count, rows);
    drive_reg_mat(alloc, &a->cat, rows, DRIVE_CAT_PAD);
    drive_reg_mat(alloc, &a->pre, rows, H);
    drive_reg_mat(alloc, &a->fln, rows, H);
    drive_reg_mat(alloc, &a->dcat, rows, DRIVE_CAT_PAD);
    drive_reg_mat(alloc, &a->ego_dh, rows, D);
    drive_reg_mat(alloc, &a->part_dh, part_n, D);
    drive_reg_mat(alloc, &a->road_dh, road_n, D);
    drive_reg_mat(alloc, &a->dln, road_n, D);
    drive_reg_mat(alloc, &a->dh, road_n, D);
    drive_reg_mat(alloc, &a->dg, road_n, D);
    a->part_arg = (Int){.shape = {rows, D}};
    a->road_arg = (Int){.shape = {rows, D}};
    alloc_register(alloc, &a->part_arg);
    alloc_register(alloc, &a->road_arg);
}

static void drive_reg_params(void* w, Allocator* alloc) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    int H = ew->hidden;
    int D = DRIVE_D;
    assert(H > 0 && H % 8 == 0 && H <= 4096);
    assert(D % 8 == 0 && D % DRIVE_HEADS == 0);
    assert(DRIVE_HEAD_DIM * DRIVE_HEADS == D);
    assert(DRIVE_KV <= DRIVE_ATTN_THREADS);
    assert(DRIVE_CAT_PAD % 8 == 0);
    assert(H <= MAX_ROAD_SEGMENT_OBSERVATIONS * D);
    assert(DRIVE_ROAD_CLASSES == 7);
    assert(EGO_FEATURES + PARTNER_FEATURES * MAX_AGENTS
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS == OBS_SIZE);
    drive_reg_mlp(alloc, D, EGO_FEATURES,
        &ew->ego_w, &ew->ego_b, &ew->ego_g, &ew->ego_be);
    drive_reg_mlp(alloc, D, PARTNER_FEATURES,
        &ew->part_w, &ew->part_b, &ew->part_g, &ew->part_be);
    drive_reg_mlp(alloc, D, DRIVE_ROAD_IN,
        &ew->road_w, &ew->road_b, &ew->road_g, &ew->road_be);
    drive_reg_mat(alloc, &ew->fc_w, H, DRIVE_CAT_PAD);
    drive_reg_vec(alloc, &ew->fc_b, H);
    drive_reg_vec(alloc, &ew->fc_g, H);
    drive_reg_vec(alloc, &ew->fc_be, H);
}

static void drive_enc_reg_train(void* w, void* activations,
        Allocator* acts, Allocator* grads, int B_TT) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    DriveEncActs* a = (DriveEncActs*)activations;
    int H = ew->hidden;
    int D = DRIVE_D;
    drive_reg_mat(acts, &a->out, B_TT, H);
    drive_reg_mat(acts, &a->saved_obs, B_TT, OBS_SIZE);
    drive_reg_scratch(a, acts, H);
    int acc_n[DRIVE_ACC_N];
    for (int i = 0; i < DRIVE_ACC_N; i++) {
        acc_n[i] = D;
    }
    acc_n[DRIVE_ACC_FC_B] = H;
    acc_n[DRIVE_ACC_FC_BE] = H;
    acc_n[DRIVE_ACC_FC_G] = H;
    for (int i = 0; i < DRIVE_ACC_N; i++) {
        a->acc[i] = (Float){.shape = {acc_n[i]}};
        alloc_register(acts, &a->acc[i]);
    }
    drive_reg_mlp(grads, D, EGO_FEATURES,
        &a->ego_w_g, &a->ego_b_g, &a->ego_g_g, &a->ego_be_g);
    drive_reg_mlp(grads, D, PARTNER_FEATURES,
        &a->part_w_g, &a->part_b_g, &a->part_g_g, &a->part_be_g);
    drive_reg_mlp(grads, D, DRIVE_ROAD_IN,
        &a->road_w_g, &a->road_b_g, &a->road_g_g, &a->road_be_g);
    drive_reg_mat(grads, &a->fc_w_g, H, DRIVE_CAT_PAD);
    drive_reg_vec(grads, &a->fc_b_g, H);
    drive_reg_vec(grads, &a->fc_g_g, H);
    drive_reg_vec(grads, &a->fc_be_g, H);
}

static void drive_enc_reg_rollout(void* w, void* activations,
        Allocator* alloc, int B) {
    DriveEncWeights* ew = (DriveEncWeights*)w;
    DriveEncActs* a = (DriveEncActs*)activations;
    drive_reg_mat(alloc, &a->out, B, ew->hidden);
    drive_reg_scratch(a, alloc, ew->hidden);
}

static void* drive_enc_create(void* self) {
    Encoder* e = (Encoder*)self;
    DriveEncWeights* ew = (DriveEncWeights*)calloc(1, sizeof(DriveEncWeights));
    ew->hidden = e->out_dim;
    return ew;
}

static void create_drive_encoder(Encoder* enc) {
    int in_dim = enc->in_dim;
    int out_dim = enc->out_dim;
    assert(in_dim == OBS_SIZE);
    assert(out_dim > 0 && out_dim % 8 == 0);
    *enc = (Encoder){
        .forward = drive_enc_forward,
        .backward = drive_enc_backward,
        .init_weights = drive_enc_init,
        .reg_params = drive_reg_params,
        .reg_train = drive_enc_reg_train,
        .reg_rollout = drive_enc_reg_rollout,
        .create_weights = drive_enc_create,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .activation_size = sizeof(DriveEncActs),
    };
}
