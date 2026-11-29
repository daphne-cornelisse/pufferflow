#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include <sys/stat.h>
#include <dirent.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

const char* __asan_default_options(void) { return "detect_leaks=0"; }

// File format: flat fp32 tensors.
typedef struct Weights {
    float* data;
    int size;
    int idx;
} Weights;

Weights* load_weights(const char* filename) {
    FILE* file = fopen(filename, "rb");
    if (!file) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    rewind(file);
    size_t num_weights = file_size / sizeof(float);
    // +7 pad so 8-float-aligned bf16 reads never go past the buffer.
    Weights* weights = calloc(1, sizeof(Weights) + (num_weights + 7)*sizeof(float));
    weights->data = (float*)(weights + 1);
    size_t read_size = fread(weights->data, sizeof(float), num_weights, file);
    fclose(file);
    if (read_size != num_weights) {
        perror("Error reading file");
    }
    weights->size = num_weights + 7;
    weights->idx = 0;
    return weights;
}

float* get_weights(Weights* weights, int num_weights) {
    float* data = &weights->data[weights->idx];
    weights->idx += num_weights;
    assert(weights->idx <= weights->size);
    return data;
}

// Advances index to next 8-float (16-byte) boundary after reading, matching
// the native backend's Allocator which aligns to 16 bytes with bf16 params.
float* get_weights_aligned(Weights* weights, int num_weights) {
    float* data = &weights->data[weights->idx];
    weights->idx += num_weights;
    weights->idx = (weights->idx + 7) & ~7;
    assert(weights->idx <= weights->size);
    return data;
}

// PufferNet implementation of PyTorch functions
// These are tested against the PyTorch implementation
void _relu(float* input, float* output, int size) {
    for (int i = 0; i < size; i++) {
        output[i] = fmaxf(0.0f, input[i]);
    }
}

float _sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void _linear(float* input, float* weights, float* bias, float* output,
        int batch_size, int input_dim, int output_dim) {
    for (int b = 0; b < batch_size; b++) {
        for (int o = 0; o < output_dim; o++) {
            float sum = 0.0f;
            for (int i = 0; i < input_dim; i++)
                sum += input[b*input_dim + i] * weights[o*input_dim + i];
            output[b*output_dim + o] = sum + bias[o];
        }
    }
}

void _conv2d(float* input, float* weights,
        float* output, int batch_size, int in_width, int in_height,
        int in_channels, int out_channels, int kernel_size, int stride) {
    int h_out = (in_height - kernel_size)/stride + 1;
    int w_out = (in_width - kernel_size)/stride + 1;
    for (int b = 0; b < batch_size; b++) {
        for (int oc = 0; oc < out_channels; oc++) {
            for (int h = 0; h < h_out; h++) {
                for (int w = 0; w < w_out; w++) {
                    int out_adr = (
                        b*out_channels*h_out*w_out
                        + oc*h_out*w_out+ 
                        + h*w_out
                        + w
                    );
                    output[out_adr] = 0.0f;
                    for (int ic = 0; ic < in_channels; ic++) {
                        for (int kh = 0; kh < kernel_size; kh++) {
                            for (int kw = 0; kw < kernel_size; kw++) {
                                int in_adr = (
                                    b*in_channels*in_height*in_width
                                    + ic*in_height*in_width
                                    + (h*stride + kh)*in_width
                                    + (w*stride + kw)
                                );
                                int weight_adr = (
                                    oc*in_channels*kernel_size*kernel_size
                                    + ic*kernel_size*kernel_size
                                    + kh*kernel_size
                                    + kw
                                );
                                output[out_adr] += input[in_adr]*weights[weight_adr];
                            }
                        }
                    }
               }
            }
        }
    }
}

void _embedding(int* input, float* weights, float* output, int batch_size, int num_embeddings, int embedding_dim) {
    for (int b = 0; b < batch_size; b++) {
        memcpy(output + b*embedding_dim, weights + input[b]*embedding_dim, embedding_dim*sizeof(float));
    }
}

void _one_hot(int* input, int* output, int batch_size, int input_size, int num_classes) {
    for (int b = 0; b < batch_size; b++) {
        for (int i = 0; i < input_size; i++) {
            int in_adr = b*input_size + i;
            int out_adr = (
                b*input_size*num_classes
                + i*num_classes
                + input[in_adr]
            );
            output[out_adr] = 1;
        }
    }
}

double _randn(double mean, double std) {
    static int has_spare = 0;
    static double spare;

    if (has_spare) {
        has_spare = 0;
        return mean + std * spare;
    }

    has_spare = 1;
    double u, v, s;
    do {
        u = 2.0 * rand() / RAND_MAX - 1.0;
        v = 2.0 * rand() / RAND_MAX - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    return mean + std * (u * s);
}

void _gaussian_sample(float* input, float* log_std, float* output, int batch_size, int num_actions) {
    for (int b = 0; b < batch_size; b++) {
        // +1 skips the value head fused into the decoder output
        int in_adr = b * (num_actions + 1);
        for (int a = 0; a < num_actions; a++) {
            int out_adr = b * num_actions + a;
            float mean = input[in_adr + a];
            float std = expf(log_std[a]);
            output[out_adr] = _randn(mean, std);
        }
    }
}

// hard=1: argmax; hard=0: softmax sample. +1 on in_adr skips fused value head.
// mask is optional (batch * atn_sum); NULL means every logit is legal.
void _multidiscrete(float* input, float* output, int batch_size, int logit_sizes[],
        int num_actions, int hard, const unsigned char* mask) {
    int atn_sum = 0;
    for (int a = 0; a < num_actions; a++) {
        atn_sum += logit_sizes[a];
    }
    for (int b = 0; b < batch_size; b++) {
        int in_adr = b * (atn_sum + 1);
        int mask_adr = b * atn_sum;
        for (int a = 0; a < num_actions; a++) {
            int out_adr = b * num_actions + a;
            int n = logit_sizes[a];
            const unsigned char* head_mask = mask ? mask + mask_adr : NULL;
            output[out_adr] = 0.0f;
            int first = -1;
            for (int i = 0; i < n; i++) {
                if (!head_mask || head_mask[i]) {
                    first = i;
                    break;
                }
            }
            if (first < 0) {
                in_adr += n;
                mask_adr += n;
                continue;
            }
            if (hard) {
                float max_logit = input[in_adr + first];
                output[out_adr] = first;
                for (int i = first + 1; i < n; i++) {
                    if (head_mask && !head_mask[i]) {
                        continue;
                    }
                    float out = input[in_adr + i];
                    if (out > max_logit) {
                        max_logit = out;
                        output[out_adr] = i;
                    }
                }
            } else {
                float max_logit = input[in_adr + first];
                for (int i = first + 1; i < n; i++) {
                    if ((!head_mask || head_mask[i]) &&
                            input[in_adr + i] > max_logit) {
                        max_logit = input[in_adr + i];
                    }
                }
                float logit_exp_sum = 0.0f;
                for (int i = 0; i < n; i++) {
                    if (!head_mask || head_mask[i]) {
                        logit_exp_sum += expf(input[in_adr + i] - max_logit);
                    }
                }
                float prob = rand() / (float)RAND_MAX;
                float logit_prob = 0.0f;
                output[out_adr] = first;
                for (int i = 0; i < n; i++) {
                    if (head_mask && !head_mask[i]) {
                        continue;
                    }
                    logit_prob += expf(input[in_adr + i] - max_logit) / logit_exp_sum;
                    if (prob < logit_prob) {
                        output[out_adr] = i;
                        break;
                    }
                }
            }
            in_adr += n;
            mask_adr += n;
        }
    }
}

void _max_dim1(float* input, float* output, int batch_size, int seq_len, int feature_dim) {
    for (int b = 0; b < batch_size; b++) {
        for (int f = 0; f < feature_dim; f++) {
            float max_val = input[b*seq_len*feature_dim + f];
            for (int s = 1; s < seq_len; s++) {
                float val = input[b*seq_len*feature_dim + s*feature_dim + f];
                if (val > max_val) {
                    max_val = val;
                }
            }
            output[b*feature_dim + f] = max_val;
        }
    }
}

// User API. Provided to help organize layers
typedef struct Linear {
    float* output;
    float* weights;
    int batch_size;
    int input_dim;
    int output_dim;
} Linear;

Linear* make_linear(Weights* weights, int batch_size, int input_dim, int output_dim) {
    size_t buffer_size = batch_size*output_dim*sizeof(float);
    Linear* layer = calloc(1, sizeof(Linear) + buffer_size);
    *layer = (Linear){
        .output = (float*)(layer + 1),
        .weights = get_weights_aligned(weights, output_dim*input_dim),
        .batch_size = batch_size,
        .input_dim = input_dim,
        .output_dim = output_dim,
    };
    return layer;
}

void linear(Linear* layer, float* input) {
    int B = layer->batch_size;
    int Id = layer->input_dim;
    int O = layer->output_dim;
    // One car is a small matmul. A fleet of 8 or more covers the fork.
    int parallel = B >= 8;
#ifdef _OPENMP
#pragma omp parallel for if (parallel) schedule(static)
#endif
    for (int b = 0; b < B; b++) {
        const float* in = input + b * Id;
        float* out = layer->output + b * O;
        for (int o = 0; o < O; o++) {
            const float* w = layer->weights + (size_t)o * Id;
            float sum = 0.0f;
            for (int i = 0; i < Id; i++) {
                sum += in[i] * w[i];
            }
            out[o] = sum;
        }
    }
}

typedef struct ReLU {
    float* output;
    int batch_size;
    int input_dim;
} ReLU;

ReLU* make_relu(int batch_size, int input_dim) {
    size_t buffer_size = batch_size*input_dim*sizeof(float);
    ReLU* layer = calloc(1, sizeof(ReLU) + buffer_size);
    *layer = (ReLU){
        .output = (float*)(layer + 1),
        .batch_size = batch_size,
        .input_dim = input_dim,
    };
    return layer;
}

void relu(ReLU* layer, float* input) {
    _relu(input, layer->output, layer->batch_size*layer->input_dim);
}

typedef struct MaxDim1 {
    float* output;
    int batch_size;
    int seq_len;
    int feature_dim;
} MaxDim1;

MaxDim1* make_max_dim1(int batch_size, int seq_len, int feature_dim) {
    size_t buffer_size = batch_size*feature_dim*sizeof(float);
    MaxDim1* layer = calloc(1, sizeof(MaxDim1) + buffer_size);
    *layer = (MaxDim1){
        .output = (float*)(layer + 1),
        .batch_size = batch_size,
        .seq_len = seq_len,
        .feature_dim = feature_dim,
    };
    return layer;
}

void max_dim1(MaxDim1* layer, float* input) {
    _max_dim1(input, layer->output, layer->batch_size, layer->seq_len, layer->feature_dim);
}

typedef struct Conv2D {
    float* output;
    float* weights;
    int batch_size;
    int in_width;
    int in_height;
    int in_channels;
    int out_channels;
    int kernel_size;
    int stride;
} Conv2D;

Conv2D* make_conv2d(Weights* weights, int batch_size, int in_width, int in_height,
        int in_channels, int out_channels, int kernel_size, int stride) {
    size_t buffer_size = batch_size*out_channels*in_height*in_width*sizeof(float);
    int num_weights = out_channels*in_channels*kernel_size*kernel_size;
    Conv2D* layer = calloc(1, sizeof(Conv2D) + buffer_size);
    *layer = (Conv2D){
        .output = (float*)(layer + 1),
        .weights = get_weights(weights, num_weights),
        .batch_size = batch_size,
        .in_width = in_width,
        .in_height = in_height,
        .in_channels = in_channels,
        .out_channels = out_channels,
        .kernel_size = kernel_size,
        .stride = stride,
    };
    return layer;
}

void conv2d(Conv2D* layer, float* input) {
    _conv2d(input, layer->weights, layer->output,
        layer->batch_size, layer->in_width, layer->in_height,
        layer->in_channels, layer->out_channels, layer->kernel_size, layer->stride);
}

typedef struct Embedding {
    float* output;
    float* weights;
    int batch_size;
    int num_embeddings;
    int embedding_dim;
} Embedding;

Embedding* make_embedding(Weights* weights, int batch_size, int num_embeddings, int embedding_dim) {
    size_t output_size = batch_size*embedding_dim*sizeof(float);
    Embedding* layer = calloc(1, sizeof(Embedding) + batch_size + output_size);
    *layer = (Embedding){
        .output = (float*)(layer + 1),
        .weights = get_weights(weights, num_embeddings*embedding_dim),
        .batch_size = batch_size,
        .num_embeddings = num_embeddings,
        .embedding_dim = embedding_dim,
    };
    return layer;
}

void embedding(Embedding* layer, int* input) {
    _embedding(input, layer->weights, layer->output, layer->batch_size, layer->num_embeddings, layer->embedding_dim);
}

typedef struct OneHot {
    int* output;
    int batch_size;
    int input_size;
    int num_classes;
} OneHot;

OneHot* make_one_hot(int batch_size, int input_size, int num_classes) {
    size_t buffer_size = batch_size*input_size*num_classes*sizeof(int);
    OneHot* layer = calloc(1, sizeof(OneHot) + buffer_size);
    *layer = (OneHot){
        .output = (int*)(layer + 1),
        .batch_size = batch_size,
        .input_size = input_size,
        .num_classes = num_classes,
    };
    return layer;
}

void one_hot(OneHot* layer, int* input) {
    _one_hot(input, layer->output, layer->batch_size, layer->input_size, layer->num_classes);
}

typedef struct Multidiscrete {
    int batch_size;
    int logit_sizes[32];
    int num_actions;
} Multidiscrete;

Multidiscrete* make_multidiscrete(int batch_size, int logit_sizes[], int num_actions) {
    Multidiscrete* layer = calloc(1, sizeof(Multidiscrete));
    layer->batch_size = batch_size;
    layer->num_actions = num_actions;
    memcpy(layer->logit_sizes, logit_sizes, num_actions*sizeof(int));
    return layer;
}

void multidiscrete(Multidiscrete* layer, float* input, float* output, int hard,
        const unsigned char* mask) {
    _multidiscrete(input, output, layer->batch_size, layer->logit_sizes,
        layer->num_actions, hard, mask);
}

// MinGRU: inference-only single-step recurrent layer.
// Matches the fused gate + highway connection in models.cu mingru_gate kernel.
// Each layer has a bias-free projection (hidden -> 3*hidden).
// State layout: (num_layers, batch_size, hidden_size).
typedef struct MinGRU {
    float* state;    // (num_layers, batch_size, hidden_size) - persists across steps
    float* output;   // (batch_size, hidden_size)
    Linear** proj;   // [num_layers], each projects hidden -> 3*hidden
    int batch_size;
    int hidden_size;
    int num_layers;
} MinGRU;

MinGRU* make_mingru(Weights* weights, int batch_size, int hidden_size, int num_layers) {
    MinGRU* layer = calloc(1, sizeof(MinGRU));
    layer->state = calloc(num_layers * batch_size * hidden_size, sizeof(float));
    layer->output = calloc(batch_size * hidden_size, sizeof(float));
    layer->proj = calloc(num_layers, sizeof(Linear*));
    layer->batch_size  = batch_size;
    layer->hidden_size = hidden_size;
    layer->num_layers  = num_layers;
    for (int l = 0; l < num_layers; l++) {
        layer->proj[l] = make_linear(weights, batch_size, hidden_size, 3 * hidden_size);
    }
    return layer;
}

void mingru(MinGRU* layer, float* input) {
    int B = layer->batch_size;
    int H = layer->hidden_size;
    float* x = input;
    for (int l = 0; l < layer->num_layers; l++) {
        float* state_l = layer->state + l * B * H;
        linear(layer->proj[l], x);
        float* combined = layer->proj[l]->output;
#ifdef _OPENMP
#pragma omp parallel for if (B >= 8) schedule(static)
#endif
        for (int b = 0; b < B; b++) {
            float* cb = combined + b * 3 * H;
            float* sb = state_l + b * H;
            float* xb = x + b * H;
            float* ob = layer->output + b * H;
            for (int h = 0; h < H; h++) {
                float hidden     = cb[h];
                float gate       = cb[H + h];
                float hw         = cb[2*H + h];
                float s          = sb[h];
                float gate_s     = _sigmoid(gate);
                float h_tilde    = (hidden >= 0.0f) ? hidden + 0.5f : _sigmoid(hidden);
                float mingru_out = s + gate_s * (h_tilde - s);
                float hw_s       = _sigmoid(hw);
                ob[h] = hw_s * mingru_out + (1.0f - hw_s) * xb[h];
                sb[h] = mingru_out;
            }
        }
        x = layer->output;
    }
}

void free_mingru(MinGRU* layer) {
    for (int l = 0; l < layer->num_layers; l++) free(layer->proj[l]);
    free(layer->state);
    free(layer->output);
    free(layer->proj);
    free(layer);
}

// Trainer zero_term_state: clear carry before encoding a post-terminal obs.
void mingru_zero_term(MinGRU* layer, const float* terminals) {
    int B = layer->batch_size;
    int H = layer->hidden_size;
    for (int b = 0; b < B; b++) {
        if (terminals[b] <= 0.5f) {
            continue;
        }
        for (int l = 0; l < layer->num_layers; l++) {
            memset(layer->state + (l * B + b) * H, 0, H * sizeof(float));
        }
    }
}

// PufferNet: default policy matching the native backend Arch in algo.cu.
// Architecture: Linear encoder -> N x MinGRU -> Linear decoder (fused value).
// Weight file order (matches weights_create reg_params call order):
//   encoder weight (hidden_dim x input_dim)
//   decoder weight ((atn_sum+1) x hidden_dim, last output is value)
//   decoder logstd (1 x num_actions) IF continuous
//   mingru weights[0..num_layers-1] (3*hidden_dim x hidden_dim each)
// Drive replaces the linear encoder. Its parameter order is the tower
// list in ocean/drive/drive_encoder.cu.
#ifdef PUFFER_DRIVE
typedef struct DriveEnc DriveEnc;
#endif
typedef struct PufferNet {
    int num_agents;
    float* obs;
    Linear* encoder;
    MinGRU* mingru;
    Linear* decoder;   // output_dim = atn_sum+1; last element is value
    float* log_std;
    int is_continuous;
    int num_actions;
    Multidiscrete* multidiscrete;
#ifdef PUFFER_DRIVE
    DriveEnc* drive;
#endif
} PufferNet;

#ifdef PUFFER_DRIVE
#include "constants.h"

#define DRIVE_ROAD_CONT (ROAD_FEATURES - 1)
#define DRIVE_ROAD_CLASSES (DRIVEWAY - ROAD_LANE + 1)
#define DRIVE_ROAD_IN (DRIVE_ROAD_CONT + DRIVE_ROAD_CLASSES)

#define DRIVE_D 64
#define DRIVE_HEADS 4
#define DRIVE_HEAD_DIM (DRIVE_D / DRIVE_HEADS)
#define DRIVE_MASK_FILL (-1.0e4f)
#define DRIVE_OFF_ATTN (5 * DRIVE_D + 2)
#define DRIVE_CAT (6 * DRIVE_D + 2)
#define DRIVE_CAT_PAD (((DRIVE_CAT) + 7) & ~7)

struct DriveEnc {
    int hidden;
    int batch;
    float* ego_w; float* ego_b; float* ego_g; float* ego_be;
    float* part_w; float* part_b; float* part_g; float* part_be;
    float* road_w; float* road_b; float* road_g; float* road_be;
    float* fc_w; float* fc_b; float* fc_g; float* fc_be;
};

static int drive_align8(int n) {
    return (n + 7) & ~7;
}

static int drive_mlp_nfloats(int n, int width, int feat) {
    n = drive_align8(n + width * feat);
    n = drive_align8(n + width);
    n = drive_align8(n + width);
    n = drive_align8(n + width);
    return n;
}

static int drive_encoder_nfloats(int H) {
    int n = 0;
    int D = DRIVE_D;
    n = drive_mlp_nfloats(n, D, EGO_FEATURES);
    n = drive_mlp_nfloats(n, D, PARTNER_FEATURES);
    n = drive_mlp_nfloats(n, D, DRIVE_ROAD_IN);
    n = drive_align8(n + H * DRIVE_CAT_PAD);
    n = drive_align8(n + H);
    n = drive_align8(n + H);
    n = drive_align8(n + H);
    return n;
}

static float* drive_take(Weights* w, int n) {
    return get_weights_aligned(w, n);
}

static void drive_load_mlp(Weights* w, int width, int feat,
        float** wt, float** b, float** g, float** be) {
    *wt = drive_take(w, width * feat);
    *b = drive_take(w, width);
    *g = drive_take(w, width);
    *be = drive_take(w, width);
}

static DriveEnc* drive_enc_load(Weights* w, int batch, int H) {
    DriveEnc* d = calloc(1, sizeof(DriveEnc));
    int D = DRIVE_D;
    d->hidden = H;
    d->batch = batch;
    drive_load_mlp(w, D, EGO_FEATURES,
        &d->ego_w, &d->ego_b, &d->ego_g, &d->ego_be);
    drive_load_mlp(w, D, PARTNER_FEATURES,
        &d->part_w, &d->part_b, &d->part_g, &d->part_be);
    drive_load_mlp(w, D, DRIVE_ROAD_IN,
        &d->road_w, &d->road_b, &d->road_g, &d->road_be);
    d->fc_w = drive_take(w, H * DRIVE_CAT_PAD);
    d->fc_b = drive_take(w, H);
    d->fc_g = drive_take(w, H);
    d->fc_be = drive_take(w, H);
    return d;
}

static void drive_linear(float* y, const float* x, const float* w,
        const float* b, int In, int Out) {
    int o;
    int i;
    for (o = 0; o < Out; o++) {
        const float* wr = w + (size_t)o * In;
        float sum = b[o];
        for (i = 0; i < In; i++) {
            sum += x[i] * wr[i];
        }
        y[o] = sum;
    }
}

static void drive_ln_vec(float* y, const float* x, const float* g,
        const float* be, int H) {
    float mean = 0.0f;
    int i;
    for (i = 0; i < H; i++) {
        mean += x[i];
    }
    mean /= (float)H;
    float var = 0.0f;
    for (i = 0; i < H; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)H;
    float inv = 1.0f / sqrtf(var + 1.0e-5f);
    for (i = 0; i < H; i++) {
        y[i] = (x[i] - mean) * inv * g[i] + be[i];
    }
}

static int drive_slot_valid(const float* raw, int feat) {
    int k;
    for (k = 0; k < feat; k++) {
        if (raw[k] != 0.0f) {
            return 1;
        }
    }
    return 0;
}

static void drive_mlp_cpu(float* y, const float* x, int F,
        const float* w, const float* b, const float* g, const float* be,
        float* h, float* ln) {
    int d;
    drive_linear(h, x, w, b, F, DRIVE_D);
    drive_ln_vec(ln, h, g, be, DRIVE_D);
    for (d = 0; d < DRIVE_D; d++) {
        y[d] = tanhf(ln[d]);
    }
}

static void drive_set_cpu(float* vmax, float* vmean, float* count,
        const float emb[][DRIVE_D], const int* valid, int slots) {
    int d;
    int s;
    int n = 0;
    for (d = 0; d < DRIVE_D; d++) {
        vmax[d] = DRIVE_MASK_FILL;
        vmean[d] = 0.0f;
    }
    for (s = 0; s < slots; s++) {
        if (!valid[s]) {
            continue;
        }
        for (d = 0; d < DRIVE_D; d++) {
            if (n == 0 || emb[s][d] > vmax[d]) {
                vmax[d] = emb[s][d];
            }
            vmean[d] += emb[s][d];
        }
        n++;
    }
    if (n == 0) {
        for (d = 0; d < DRIVE_D; d++) {
            vmax[d] = DRIVE_MASK_FILL;
            vmean[d] = 0.0f;
        }
    } else {
        for (d = 0; d < DRIVE_D; d++) {
            vmean[d] /= (float)n;
        }
    }
    *count = (float)n / (float)slots;
}

static void drive_attn_cpu(float* out, const float* q,
        const float road[][DRIVE_D], const int* road_ok,
        const float part[][DRIVE_D], const int* part_ok) {
    int kv = MAX_ROAD_SEGMENT_OBSERVATIONS + MAX_AGENTS;
    int alive = 0;
    int i;
    int h;
    int d;
    float scale = 1.0f / sqrtf((float)DRIVE_HEAD_DIM);
    float scores[4][MAX_ROAD_SEGMENT_OBSERVATIONS + MAX_AGENTS];
    for (h = 0; h < DRIVE_D; h++) {
        out[h] = 0.0f;
    }
    for (i = 0; i < kv; i++) {
        const float* e;
        int ok;
        if (i < MAX_ROAD_SEGMENT_OBSERVATIONS) {
            e = road[i];
            ok = road_ok[i];
        } else {
            e = part[i - MAX_ROAD_SEGMENT_OBSERVATIONS];
            ok = part_ok[i - MAX_ROAD_SEGMENT_OBSERVATIONS];
        }
        if (ok) {
            alive = 1;
        }
        for (h = 0; h < DRIVE_HEADS; h++) {
            float dot = 0.0f;
            for (d = 0; d < DRIVE_HEAD_DIM; d++) {
                int f = h * DRIVE_HEAD_DIM + d;
                dot += q[f] * e[f];
            }
            scores[h][i] = ok ? dot * scale : DRIVE_MASK_FILL;
        }
    }
    if (!alive) {
        return;
    }
    for (h = 0; h < DRIVE_HEADS; h++) {
        float m = scores[h][0];
        float sum = 0.0f;
        for (i = 1; i < kv; i++) {
            if (scores[h][i] > m) {
                m = scores[h][i];
            }
        }
        for (i = 0; i < kv; i++) {
            scores[h][i] = expf(scores[h][i] - m);
            sum += scores[h][i];
        }
        for (i = 0; i < kv; i++) {
            scores[h][i] /= sum;
        }
    }
    for (d = 0; d < DRIVE_D; d++) {
        int head = d / DRIVE_HEAD_DIM;
        int hd = d - head * DRIVE_HEAD_DIM;
        float acc = 0.0f;
        for (i = 0; i < kv; i++) {
            const float* e = (i < MAX_ROAD_SEGMENT_OBSERVATIONS)
                ? road[i] : part[i - MAX_ROAD_SEGMENT_OBSERVATIONS];
            acc += scores[head][i] * e[head * DRIVE_HEAD_DIM + hd];
        }
        out[d] = acc;
    }
}

// One car. y is the encoder output (hidden).
static void drive_encode_row(DriveEnc* d, const float* row, float* y) {
    int D = DRIVE_D;
    int H = d->hidden;
    int part_off = EGO_FEATURES;
    int road_off = EGO_FEATURES + PARTNER_FEATURES * MAX_AGENTS;
    float h[DRIVE_D];
    float ln[DRIVE_D];
    float ego[DRIVE_D];
    float attn[DRIVE_D];
    float rmax[DRIVE_D];
    float rmean[DRIVE_D];
    float pmax[DRIVE_D];
    float pmean[DRIVE_D];
    float road[MAX_ROAD_SEGMENT_OBSERVATIONS][DRIVE_D];
    float part[MAX_AGENTS][DRIVE_D];
    int road_ok[MAX_ROAD_SEGMENT_OBSERVATIONS];
    int part_ok[MAX_AGENTS];
    float feat[16];
    float cat[DRIVE_CAT_PAD];
    float lin[4096];
    float nrm[4096];
    float rcount;
    float pcount;
    int n;
    int k;
    assert(H <= 4096);
    drive_mlp_cpu(ego, row, EGO_FEATURES,
        d->ego_w, d->ego_b, d->ego_g, d->ego_be, h, ln);
    for (n = 0; n < MAX_ROAD_SEGMENT_OBSERVATIONS; n++) {
        const float* raw = row + road_off + n * ROAD_FEATURES;
        int cls = (int)raw[DRIVE_ROAD_CONT];
        road_ok[n] = drive_slot_valid(raw, ROAD_FEATURES);
        if (cls < 0) {
            cls = 0;
        }
        if (cls >= DRIVE_ROAD_CLASSES) {
            cls = DRIVE_ROAD_CLASSES - 1;
        }
        for (k = 0; k < DRIVE_ROAD_CONT; k++) {
            feat[k] = raw[k];
        }
        for (k = 0; k < DRIVE_ROAD_CLASSES; k++) {
            feat[DRIVE_ROAD_CONT + k] = (k == cls) ? 1.0f : 0.0f;
        }
        drive_mlp_cpu(road[n], feat, DRIVE_ROAD_IN,
            d->road_w, d->road_b, d->road_g, d->road_be, h, ln);
    }
    for (n = 0; n < MAX_AGENTS; n++) {
        const float* raw = row + part_off + n * PARTNER_FEATURES;
        part_ok[n] = drive_slot_valid(raw, PARTNER_FEATURES);
        drive_mlp_cpu(part[n], raw, PARTNER_FEATURES,
            d->part_w, d->part_b, d->part_g, d->part_be, h, ln);
    }
    drive_set_cpu(rmax, rmean, &rcount, road, road_ok,
        MAX_ROAD_SEGMENT_OBSERVATIONS);
    drive_set_cpu(pmax, pmean, &pcount, part, part_ok, MAX_AGENTS);
    drive_attn_cpu(attn, ego, road, road_ok, part, part_ok);
    for (k = 0; k < DRIVE_CAT_PAD; k++) {
        cat[k] = 0.0f;
    }
    for (k = 0; k < D; k++) {
        cat[k] = ego[k];
        cat[D + k] = rmax[k];
        cat[2 * D + k] = rmean[k];
        cat[3 * D + 1 + k] = pmax[k];
        cat[4 * D + 1 + k] = pmean[k];
        cat[DRIVE_OFF_ATTN + k] = attn[k];
    }
    cat[3 * D] = rcount;
    cat[5 * D + 1] = pcount;
    drive_linear(lin, cat, d->fc_w, d->fc_b, DRIVE_CAT_PAD, H);
    drive_ln_vec(nrm, lin, d->fc_g, d->fc_be, H);
    for (k = 0; k < H; k++) {
        y[k] = tanhf(nrm[k]);
    }
}

static void drive_encode(PufferNet* net, float* obs) {
    DriveEnc* d = net->drive;
    int B = d->batch;
    int H = d->hidden;
    int b;
    for (b = 0; b < B; b++) {
        drive_encode_row(d, obs + (size_t)b * OBS_SIZE,
            net->encoder->output + (size_t)b * H);
    }
}
#endif

static void puf_encode(PufferNet* net, float* obs) {
#ifdef PUFFER_DRIVE
    drive_encode(net, obs);
#else
    linear(net->encoder, obs);
#endif
}

PufferNet* make_puffernet(Weights* weights, int num_agents, int input_dim,
        int hidden_dim, int num_layers, int logit_sizes[], int num_actions) {
    PufferNet* net = calloc(1, sizeof(PufferNet));
    net->num_agents = num_agents;
    net->obs = calloc(num_agents * input_dim, sizeof(float));
    int atn_sum = 0;
    int is_continuous = 1;
    for (int i = 0; i < num_actions; i++) {
        atn_sum += logit_sizes[i];
        if (logit_sizes[i] != 1) is_continuous = 0;
    }
    net->is_continuous = is_continuous;
    net->num_actions = num_actions;

#ifdef PUFFER_DRIVE
    assert(input_dim == OBS_SIZE);
    assert(hidden_dim % 8 == 0);
    net->encoder = calloc(1, sizeof(Linear)
        + (size_t)num_agents * hidden_dim * sizeof(float));
    net->encoder->output = (float*)(net->encoder + 1);
    net->encoder->batch_size = num_agents;
    net->encoder->input_dim = input_dim;
    net->encoder->output_dim = hidden_dim;
    net->drive = drive_enc_load(weights, num_agents, hidden_dim);
#else
    net->encoder = make_linear(weights, num_agents, input_dim, hidden_dim);
#endif
    net->decoder = make_linear(weights, num_agents, hidden_dim, atn_sum + 1);
    if (net->is_continuous) {
        net->log_std = get_weights_aligned(weights, num_actions);
    }
    net->mingru  = make_mingru(weights, num_agents, hidden_dim, num_layers);
    if (!net->is_continuous) {
        net->multidiscrete = make_multidiscrete(num_agents, logit_sizes, num_actions);
    }
    return net;
}

void _gaussian_mean(float* input, float* output, int batch_size, int num_actions) {
    for (int b = 0; b < batch_size; b++) {
        // +1 skips the value head fused into the decoder output
        int in_adr = b * (num_actions + 1);
        for (int a = 0; a < num_actions; a++)
            output[b * num_actions + a] = input[in_adr + a];
    }
}

// Recordings show the mode. Rollout sampling stays the default.
static int puf_forward_hard = 0;

void forward_puffernet(PufferNet* net, float* observations, float* actions,
        const unsigned char* mask, const float* terminals) {
    mingru_zero_term(net->mingru, terminals);
    puf_encode(net, observations);
    mingru(net->mingru, net->encoder->output);
    linear(net->decoder, net->mingru->output);
    if (net->is_continuous) {
        _gaussian_mean(net->decoder->output, actions, net->num_agents, net->num_actions);
    } else {
        multidiscrete(net->multidiscrete, net->decoder->output, actions,
            puf_forward_hard, mask);
    }
}

#ifdef PUFFER_DRIVE
// Critic head for one car. Reads the MinGRU state and does not write it,
// so the action forward still consumes this observation once.
static float puffernet_value(PufferNet* net, const float* obs, int agent) {
    DriveEnc* d = net->drive;
    MinGRU* g = net->mingru;
    int H = d->hidden;
    static float* hid = NULL;
    static float* nxt = NULL;
    static float* combined = NULL;
    static int hid_n = 0;
    int l;
    assert(agent >= 0 && agent < d->batch);
    assert(H == g->hidden_size);
    if (hid_n < 3 * H) {
        hid = (float*)realloc(hid, (size_t)H * sizeof(float));
        nxt = (float*)realloc(nxt, (size_t)H * sizeof(float));
        combined = (float*)realloc(combined, (size_t)3 * H * sizeof(float));
        assert(hid && nxt && combined);
        hid_n = 3 * H;
    }
    drive_encode_row(d, obs, hid);
    for (l = 0; l < g->num_layers; l++) {
        Linear* proj = g->proj[l];
        int Id = proj->input_dim;
        int O = proj->output_dim;
        const float* sb = g->state + ((size_t)l * g->batch_size + agent) * H;
        int o;
        int h;
        assert(Id == H && O == 3 * H);
        for (o = 0; o < O; o++) {
            const float* w = proj->weights + (size_t)o * Id;
            float sum = 0.0f;
            int i;
            for (i = 0; i < Id; i++) {
                sum += hid[i] * w[i];
            }
            combined[o] = sum;
        }
        for (h = 0; h < H; h++) {
            float hidden = combined[h];
            float gate = combined[H + h];
            float hw = combined[2 * H + h];
            float s = sb[h];
            float gate_s = _sigmoid(gate);
            float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : _sigmoid(hidden);
            float mingru_out = s + gate_s * (h_tilde - s);
            float hw_s = _sigmoid(hw);
            nxt[h] = hw_s * mingru_out + (1.0f - hw_s) * hid[h];
        }
        memcpy(hid, nxt, (size_t)H * sizeof(float));
    }
    {
        Linear* dec = net->decoder;
        int Id = dec->input_dim;
        int row = dec->output_dim - 1;
        const float* w = dec->weights + (size_t)row * Id;
        float sum = 0.0f;
        int i;
        assert(row >= 0 && Id == H);
        for (i = 0; i < Id; i++) {
            sum += hid[i] * w[i];
        }
        return sum;
    }
}
#endif

void free_puffernet(PufferNet* net) {
    free(net->obs);
#ifdef PUFFER_DRIVE
    if (net->drive) {
        free(net->drive);
    }
#endif
    free(net->encoder);
    free(net->decoder);
    free_mingru(net->mingru);
    free(net->multidiscrete);
    free(net);
}

#ifdef PUFFERCPU_EVAL_MAIN

#ifndef ENV_HEADER
#error "ENV_HEADER required for PUFFERCPU_EVAL_MAIN"
#endif

#include ENV_HEADER

#ifdef PUFFER_DRIVE
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "cJSON.c"
#include "offline.h"
#pragma clang diagnostic pop
#include "anchor_interactive.h"
#include "eval.h"
#endif

#if !defined(PUF_NMMO3_NET) && !defined(PUF_ASTEROIDS_NET) && !defined(PUF_MINIMAL_NET) && !defined(PUF_CRAFTAX_NET)
static int puf_align8(int n) {
    return (n + 7) & ~7;
}

static int puffernet_weight_count(int input_dim, int hidden, int layers,
        const int act_sizes[], int num_actions) {
    int atn_sum = 0;
    int continuous = 1;
    for (int i = 0; i < num_actions; i++) {
        atn_sum += act_sizes[i];
        if (act_sizes[i] != 1) {
            continuous = 0;
        }
    }
    int n = 0;
#ifdef PUFFER_DRIVE
    assert(input_dim == OBS_SIZE);
    n = drive_encoder_nfloats(hidden);
#else
    n = puf_align8(n + hidden * input_dim);
#endif
    n = puf_align8(n + (atn_sum + 1) * hidden);
    if (continuous) {
        n = puf_align8(n + num_actions);
    }
    for (int l = 0; l < layers; l++) {
        n = puf_align8(n + 3 * hidden * hidden);
    }
    return n;
}

#ifdef MAX_AGENTS
// An old checkpoint has 7 ego features and 63 partners (973 inputs).
// Extra ego features and the extra partner slot are zero, so that
// policy's actions stay put.
static Weights* puf_widen_partner_ckpt(Weights* weights, int hidden,
        int layers, const int act_sizes[], int num_actions,
        int file_floats) {
    const int legacy_ego = 7;
    const int legacy_partners = 63;
    if (EGO_FEATURES < legacy_ego) return weights;
    if (MAX_AGENTS < legacy_partners) return weights;
    int legacy_in = legacy_ego
        + PARTNER_FEATURES * legacy_partners
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS;
    int ego_insert = EGO_FEATURES - legacy_ego;
    int partner_insert =
        (MAX_AGENTS - legacy_partners) * PARTNER_FEATURES;
    if (OBS_SIZE != legacy_in + ego_insert + partner_insert) {
        return weights;
    }
    int legacy_need = puffernet_weight_count(legacy_in, hidden, layers,
        act_sizes, num_actions);
    if (file_floats != legacy_need) return weights;

    int road_at = legacy_ego + PARTNER_FEATURES * legacy_partners;
    int old_enc = puf_align8(hidden * legacy_in);
    int new_enc = puf_align8(hidden * OBS_SIZE);
    int tail = file_floats - old_enc;
    if (tail < 0) return weights;
    int new_floats = new_enc + tail;
    int need = puffernet_weight_count(OBS_SIZE, hidden, layers,
        act_sizes, num_actions);
    if (new_floats != need) return weights;

    Weights* grown = calloc(1, sizeof(Weights)
        + (size_t)(new_floats + 7) * sizeof(float));
    if (!grown) {
        perror("calloc");
        exit(1);
    }
    grown->data = (float*)(grown + 1);
    grown->size = new_floats + 7;
    int partner_n = road_at - legacy_ego;
    int new_road = legacy_ego + ego_insert + partner_n + partner_insert;
    for (int o = 0; o < hidden; o++) {
        float* src = weights->data + (size_t)o * (size_t)legacy_in;
        float* dst = grown->data + (size_t)o * (size_t)OBS_SIZE;
        memcpy(dst, src, (size_t)legacy_ego * sizeof(float));
        memcpy(dst + legacy_ego + ego_insert, src + legacy_ego,
            (size_t)partner_n * sizeof(float));
        memcpy(dst + new_road, src + road_at,
            (size_t)(legacy_in - road_at) * sizeof(float));
    }
    memcpy(grown->data + new_enc, weights->data + old_enc,
        (size_t)tail * sizeof(float));
    free(weights);
    fprintf(stderr,
        "loaded a %d-input checkpoint; added ego and partner inputs are zero\n",
        legacy_in);
    return grown;
}

// The previous ego block has no target speed. That input is one column
// at the end of the ego features, and its weight is zero.
static Weights* puf_widen_target_ckpt(Weights* weights, int hidden,
        int layers, const int act_sizes[], int num_actions,
        int file_floats) {
    int old_ego = EGO_TARGET_SPEED;
    int old_in = old_ego
        + PARTNER_FEATURES * MAX_AGENTS
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS;
    if (OBS_SIZE != old_in + 1) {
        return weights;
    }
    int old_need = puffernet_weight_count(old_in, hidden, layers,
        act_sizes, num_actions);
    if (file_floats != old_need) {
        return weights;
    }
    int old_enc = puf_align8(hidden * old_in);
    int new_enc = puf_align8(hidden * OBS_SIZE);
    int tail = file_floats - old_enc;
    if (tail < 0) {
        return weights;
    }
    int new_floats = new_enc + tail;
    int need = puffernet_weight_count(OBS_SIZE, hidden, layers,
        act_sizes, num_actions);
    if (new_floats != need) {
        return weights;
    }

    Weights* grown = calloc(1, sizeof(Weights)
        + (size_t)(new_floats + 7) * sizeof(float));
    if (!grown) {
        perror("calloc");
        exit(1);
    }
    grown->data = (float*)(grown + 1);
    grown->size = new_floats + 7;
    for (int o = 0; o < hidden; o++) {
        float* src = weights->data + (size_t)o * (size_t)old_in;
        float* dst = grown->data + (size_t)o * (size_t)OBS_SIZE;
        memcpy(dst, src, (size_t)old_ego * sizeof(float));
        memcpy(dst + old_ego + 1, src + old_ego,
            (size_t)(old_in - old_ego) * sizeof(float));
    }
    memcpy(grown->data + new_enc, weights->data + old_enc,
        (size_t)tail * sizeof(float));
    free(weights);
    fprintf(stderr,
        "loaded a %d-input checkpoint; target-speed input has zero weight\n",
        old_in);
    return grown;
}
#endif
#endif

static void puf_find_latest_checkpoint(const char* dir,
        char* out, size_t out_size, time_t* best_time) {
    DIR* dp = opendir(dir);
    if (!dp) {
        return;
    }

    struct dirent* ent;
    while ((ent = readdir(dp))) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
            continue;
        }

        char path[4096];
        snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);

        struct stat st;
        if (stat(path, &st) != 0) {
            continue;
        }

        size_t pn = strlen(path);
        if (S_ISDIR(st.st_mode)) {
            puf_find_latest_checkpoint(path, out, out_size, best_time);
        } else if (S_ISREG(st.st_mode) && pn >= 4 &&
                strcmp(path + pn - 4, ".bin") == 0 &&
                st.st_ctime >= *best_time) {
            *best_time = st.st_ctime;
            snprintf(out, out_size, "%s", path);
        }
    }

    closedir(dp);
}

static const char* puf_model_path(const char* env_name, const char* cli_path,
        int latest, char* out, size_t out_size) {
    if (cli_path) {
        return cli_path;
    }
    if (latest) {
        char root[2048];
        snprintf(root, sizeof(root), "checkpoints/%s", env_name);
        out[0] = 0;
        time_t best_time = 0;
        puf_find_latest_checkpoint(root, out, out_size, &best_time);
        return out[0] ? out : NULL;
    }
#ifdef PLATFORM_WEB
    snprintf(out, out_size, "resources/%s/%s_weights.bin", env_name, env_name);
    return out;
#else
    return NULL;
#endif
}

#ifdef PUFFER_DRIVE
// Value of the observation the sim panel is about to draw.
static void drive_note_value(PufferNet* net, Drive* env) {
    int n = env->active_agent_count;
    int slot = env->selected_agent_idx;
    float* obs;
    if (!net || n <= 0) {
        env->predicted_ready = 0;
        return;
    }
    if (slot < 0 || slot >= n) {
        slot = 0;
    }
    obs = env->agents[slot].observations;
    if (!obs) {
        env->predicted_ready = 0;
        return;
    }
    env->predicted_value = puffernet_value(net, obs, slot);
    env->predicted_ready = 1;
}

static obs_t* vis_obs;
static float* vis_act;
static float* vis_rew;
static float* vis_term;
static unsigned char* vis_mask;
static int vis_mask_n;

static void vis_rebind(Drive* env) {
    int n = env->num_agents;
    int i;
    for (i = 0; i < n; i++) {
        env->agents[i].observations = vis_obs + (size_t)i * OBS_SIZE;
        env->agents[i].actions = vis_act + (size_t)i * NUM_ATNS;
        env->agents[i].rewards = vis_rew + i;
        env->agents[i].terminals = vis_term + i;
        env->agents[i].action_mask = vis_mask + (size_t)i * vis_mask_n;
        env->agents[i].policy = 0;
    }
}

static int vis_nmaps(Drive* env) {
    DictItem* item = dict_find(env->cfg, "num_maps");
    if (item && item->value > 1.0) {
        return (int)item->value;
    }
    return 1;
}

// mixed_big order: Waymo 0..9999, I24 10000..10002, CARLA 10003..10006.
static int vis_family(int map, int nmaps, int* lo, int* hi) {
    if (nmaps > 10003 && map >= 10003) {
        *lo = 10003;
        *hi = nmaps < 10007 ? nmaps : 10007;
        return 2;
    }
    if (nmaps > 10000 && map >= 10000) {
        *lo = 10000;
        *hi = nmaps < 10003 ? nmaps : 10003;
        return 1;
    }
    *lo = 0;
    *hi = nmaps < 10000 ? nmaps : 10000;
    if (*hi < 1) {
        *hi = 1;
    }
    return 0;
}

static const char* vis_kind(int map, int nmaps) {
    int lo;
    int hi;
    int fam = vis_family(map, nmaps, &lo, &hi);
    if (fam == 2) {
        static const char* towns[] = {
            "Town01", "Town02", "Town06", "Town10HD"
        };
        int i = map - 10003;
        if (i >= 0 && i < 4) {
            return towns[i];
        }
        return "CARLA";
    }
    if (fam == 1) {
        return "I24";
    }
    return "Waymo";
}

static int vis_last[3] = {0, 10000, 10003};

static void vis_goto(Drive* env, int id);
static void vis_next_map(Drive* env);

static Rectangle vis_btn(int i) {
    return (Rectangle){16.0f + (float)i * 92.0f, 16.0f, 86.0f, 26.0f};
}

static int vis_hot(Drive* env) {
    Vector2 mouse;
    int i;
    if (!env->client || !IsWindowReady()) {
        return 0;
    }
    mouse = GetMousePosition();
    for (i = 0; i < 5; i++) {
        if (CheckCollisionPointRec(mouse, vis_btn(i))) {
            return 1;
        }
    }
    return 0;
}

static void vis_hud(Drive* env) {
    static const char* labels[] = {
        "Waymo", "I24", "CARLA", "Prev", "Next"
    };
    int nmaps = vis_nmaps(env);
    int lo;
    int hi;
    int fam = vis_family(env->map_id, nmaps, &lo, &hi);
    int i;
    char line[128];
    if (!env->client) {
        return;
    }
    for (i = 0; i < 5; i++) {
        Rectangle r = vis_btn(i);
        int on = (i < 3 && i == fam);
        Vector2 mouse = GetMousePosition();
        int hot = CheckCollisionPointRec(mouse, r);
        DrawRectangleRec(r, on ? (Color){32, 96, 64, 230} : CARD);
        DrawRectangleLinesEx(r, 1.0f, LINE);
        DrawText(labels[i], (int)r.x + 8, (int)r.y + 6, 16,
            hot || on ? INK : MUTED);
    }
    snprintf(line, sizeof(line), "%s   map %d",
        vis_kind(env->map_id, nmaps), env->map_id);
    DrawText(line, 16, 48, 18, INK);
}

static void vis_goto(Drive* env, int id) {
    int nmaps = vis_nmaps(env);
    int lo;
    int hi;
    int fam;
    Client* client;
    int follow;
    int paused;
    float span;
    if (nmaps < 2) {
        return;
    }
    if (id < 0) {
        id = 0;
    }
    if (id >= nmaps) {
        id = nmaps - 1;
    }
    fam = vis_family(id, nmaps, &lo, &hi);
    vis_last[fam] = id;
    dict_set(env->cfg, "map_id", (double)id);
    client = env->client;
    follow = env->sim_follow;
    paused = env->sim_paused;
    puf_close(env);
    free(env->map_name);
    env->map_name = NULL;
    env->client = client;
    puf_init(env, env->cfg);
    env->client = client;
    env->sim_follow = follow;
    env->sim_paused = paused;
    env->sim_scene = vis_next_map;
    env->hud_extra = vis_hud;
    env->ui_hot = vis_hot;
    vis_rebind(env);
    puf_reset(env);
    sim_frame_camera(env);
    if (IsWindowReady()) {
        SetWindowTitle(TextFormat("Pufferflow  %s  %d",
            vis_kind(env->map_id, nmaps), env->map_id));
    }
    span = 0.0f;
    if (env->map_corners) {
        span = env->map_corners[2] - env->map_corners[0];
    }
    printf("map %d  %s  horizon %d  span %.0f m  %s\n",
        env->map_id, vis_kind(env->map_id, nmaps),
        env->episode_length, span, env->map_name);
    fflush(stdout);
}

static void vis_step_family(Drive* env, int dir) {
    int nmaps = vis_nmaps(env);
    int lo;
    int hi;
    int id;
    vis_family(env->map_id, nmaps, &lo, &hi);
    id = env->map_id + dir;
    if (id >= hi) {
        id = lo;
    }
    if (id < lo) {
        id = hi - 1;
    }
    vis_goto(env, id);
}

static void vis_jump_family(Drive* env, int fam) {
    int nmaps = vis_nmaps(env);
    int lo;
    int hi;
    int cur = vis_family(env->map_id, nmaps, &lo, &hi);
    int id;
    if (fam == cur) {
        vis_step_family(env, 1);
        return;
    }
    id = vis_last[fam];
    if (fam == 1) {
        lo = 10000;
        hi = nmaps < 10003 ? nmaps : 10003;
    } else if (fam == 2) {
        lo = 10003;
        hi = nmaps < 10007 ? nmaps : 10007;
    } else {
        lo = 0;
        hi = nmaps < 10000 ? nmaps : 10000;
    }
    if (hi <= lo || lo >= nmaps) {
        return;
    }
    if (id < lo || id >= hi) {
        id = lo;
    }
    vis_goto(env, id);
}

static void vis_next_map(Drive* env) {
    vis_step_family(env, 1);
}

static void vis_poll_maps(Drive* env) {
    int i;
    if (!env->sim_scene || !IsWindowReady()) {
        return;
    }
    if (IsKeyPressed(KEY_ONE)) {
        vis_jump_family(env, 0);
    } else if (IsKeyPressed(KEY_TWO)) {
        vis_jump_family(env, 1);
    } else if (IsKeyPressed(KEY_THREE)) {
        vis_jump_family(env, 2);
    } else if (IsKeyPressed(KEY_RIGHT_BRACKET) || IsKeyPressed(KEY_N)) {
        vis_step_family(env, 1);
    } else if (IsKeyPressed(KEY_LEFT_BRACKET)) {
        vis_step_family(env, -1);
    }
    if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        return;
    }
    for (i = 0; i < 5; i++) {
        if (!CheckCollisionPointRec(GetMousePosition(), vis_btn(i))) {
            continue;
        }
        if (i < 3) {
            vis_jump_family(env, i);
        } else if (i == 3) {
            vis_step_family(env, -1);
        } else {
            vis_step_family(env, 1);
        }
        return;
    }
}
#endif

int main(int argc, char** argv) {
    const char* env_name = PUFFER_ENV_NAME;
    int argi = 1;
    if (argc >= 2 && argv[1][0] && argv[1][0] != '-' &&
            strchr(argv[1], '=') == NULL && strchr(argv[1], '/') == NULL &&
            strstr(argv[1], ".bin") == NULL && strcmp(argv[1], "latest") != 0) {
        if (strcmp(argv[1], "eval") != 0 && strcmp(argv[1], "train") != 0
                && strcmp(argv[1], "match") != 0 && strcmp(argv[1], "sweep") != 0) {
            env_name = argv[1];
        }
        argi = 2;
    }
    Ini ini = {0};
    int headless = 0;
    int record = 0;
    int record_frames = 91;
    const char* record_path = NULL;
    const char* cli_path = NULL;
    int cli_latest = 0;
    const char* anchor_path = NULL;
    int do_eval = 0;
    int saw_data_dir = 0;
    int saw_map_id = 0;
    int saw_episode = 0;

    char* ini_argv[argc > 0 ? argc : 1];
    int ini_argc = 0;
    for (int i = argi; i < argc; i++) {
        if (strstr(argv[i], "data_dir") != NULL) {
            saw_data_dir = 1;
        }
        if (strstr(argv[i], "map_id") != NULL) {
            saw_map_id = 1;
        }
        if (strstr(argv[i], "episode_length") != NULL) {
            saw_episode = 1;
        }
        if (strcmp(argv[i], "--anchor") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "--anchor needs a checkpoint path\n");
                return 1;
            }
            anchor_path = argv[++i];
            continue;
        }
        if (strncmp(argv[i], "--anchor=", 9) == 0) {
            anchor_path = argv[i] + 9;
            continue;
        }
        if (strcmp(argv[i], "--eval") == 0) {
            do_eval = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cli_path = argv[++i];
            }
            continue;
        }
        if (strncmp(argv[i], "--eval=", 7) == 0) {
            do_eval = 1;
            cli_path = argv[i] + 7;
            continue;
        }
        if (strcmp(argv[i], "--headless") == 0) {
            headless = 1;
            continue;
        }
        if (strcmp(argv[i], "--record") == 0) {
            record = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                record_path = argv[++i];
            }
            continue;
        }
        if (strcmp(argv[i], "--record-frames") == 0 && i + 1 < argc) {
            record_frames = atoi(argv[++i]);
            continue;
        }
        if (strcmp(argv[i], "latest") == 0) {
            cli_latest = 1;
            continue;
        }
        if (strchr(argv[i], '=') == NULL &&
                (strstr(argv[i], ".bin") != NULL || strchr(argv[i], '/'))) {
            cli_path = argv[i];
            continue;
        }
        ini_argv[ini_argc++] = argv[i];
    }
#ifndef PUFFER_DRIVE
    if (anchor_path) {
        fprintf(stderr, "--anchor is the drive player\n");
        return 1;
    }
    if (do_eval) {
        fprintf(stderr, "--eval is the drive player\n");
        return 1;
    }
#else
    // The anchor demo loads the BC anchor and the regularized Town01
    // policy together. A positional .bin replaces that policy.
    if (do_eval && anchor_path) {
        fprintf(stderr, "--eval cannot be combined with --anchor\n");
        return 1;
    }
    if (anchor_path && !cli_path && !cli_latest) {
        cli_path = "checkpoints/drive/town01_bc1000/0000000578813952.bin";
    }
#endif
    puf_ini_load_env(&ini, env_name, ini_argc, ini_argv);
#ifdef PUFFER_DRIVE
    if (do_eval) {
        puf_ini_load_file(&ini, "config/benchmark.ini");
    }
#endif
#ifdef PUFFER_DRIVE
    EvalPick pick = {0};
    if (do_eval && !cli_path && !cli_latest) {
        eval_save_best(&ini, &pick);
        cli_path = pick.path;
    }
#endif
    if (record) {
        char default_path[256];
        snprintf(default_path, sizeof(default_path), "logs/%s.mp4", env_name);
        puf_record_request(record_path ? record_path : default_path, record_frames, 10);
    }
    // Trainer default.ini eval_episodes is for ./puffer eval, not CPU play.
    // Honor it only when the CLI actually passed --eval_episodes=N.
    int eval_episodes = 0;
    for (int i = 0; i < ini_argc; i++) {
        if (strstr(ini_argv[i], "eval_episodes") != NULL) {
            eval_episodes = puf_ini_get(&ini, "base", "eval_episodes");
            break;
        }
    }

    int act_sizes[] = ACT_SIZES;
    int num_actions = sizeof(act_sizes) / sizeof(act_sizes[0]);
    char path_buf[1024];
    const char* path = puf_model_path(env_name, cli_path, cli_latest,
        path_buf, sizeof(path_buf));
    Weights* weights = path ? load_weights(path) : NULL;
    int hidden_size = puf_ini_get(&ini, "policy", "hidden_size");
    int num_layers = puf_ini_get(&ini, "policy", "num_layers");
    int file_floats = weights ? (weights->size - 7) : 0;
#ifdef PUF_NMMO3_NET
    int need = nmmo3_weight_count(hidden_size, num_layers);
#elif defined(PUF_ASTEROIDS_NET)
    int need = asteroids_weight_count(hidden_size, num_layers);
#elif defined(PUF_MINIMAL_NET)
    int need = minimal_weight_count(hidden_size, num_layers);
#elif defined(PUF_CRAFTAX_NET)
    int need = craftax_weight_count(hidden_size, num_layers);
#else
    int need = puffernet_weight_count(OBS_SIZE, hidden_size, num_layers,
        act_sizes, num_actions);
#ifdef MAX_AGENTS
    if (weights && file_floats + 7 < need) {
        weights = puf_widen_partner_ckpt(weights, hidden_size, num_layers,
            act_sizes, num_actions, file_floats);
        file_floats = weights->size - 7;
    }
    if (weights && file_floats + 7 < need) {
        weights = puf_widen_target_ckpt(weights, hidden_size, num_layers,
            act_sizes, num_actions, file_floats);
        file_floats = weights->size - 7;
    }
#endif
#endif
    // A missing file or the wrong network used to abort, or play action 0
    // with no message. Keep going and say so.
    int opened = weights != NULL;
    int raw_floats = file_floats;
    int fits = !weights || (need - file_floats <= 7 && file_floats <= need);
#if !defined(PUF_NMMO3_NET) && !defined(PUF_ASTEROIDS_NET) \
        && !defined(PUF_MINIMAL_NET) && !defined(PUF_CRAFTAX_NET)
    // A sweep trial's width and depth are not in config/drive.ini.
    // One power-of-two width and layer count matches the file.
    if (do_eval && weights && !fits) {
        int match_h = 0;
        int match_l = 0;
        int hits = 0;
        for (int h = 64; h <= 512; h *= 2) {
            for (int layers = 1; layers <= 4; layers++) {
                int alt = puffernet_weight_count(OBS_SIZE, h, layers,
                    act_sizes, num_actions);
                if (file_floats <= alt && alt - file_floats <= 7) {
                    match_h = h;
                    match_l = layers;
                    hits++;
                }
            }
        }
        if (hits == 1) {
            hidden_size = match_h;
            num_layers = match_l;
            need = puffernet_weight_count(OBS_SIZE, hidden_size,
                num_layers, act_sizes, num_actions);
            fits = 1;
            fprintf(stderr,
                "eval weights match hidden %d layers %d\n",
                hidden_size, num_layers);
        }
    }
#endif
    if (weights && !fits) {
        free(weights);
        weights = NULL;
        file_floats = 0;
    }
    int have_net = weights != NULL;
    int shown_floats = have_net ? file_floats : raw_floats;
    if (headless && eval_episodes > 0) {
        printf("CPU_META env=%s path=%s file_floats=%d need=%d untrained=%d hidden=%d layers=%d\n",
            env_name, path ? path : "-", shown_floats, need, !have_net,
            hidden_size, num_layers);
        fflush(stdout);
    }

    Dict* env_sec = puf_ini_section(&ini, "env", 0);
    int frameskip = 1;
    DictItem* fs_item = dict_find(env_sec, "frameskip");
    if (fs_item && fs_item->value > 1.0) {
        frameskip = fs_item->value;
        dict_set(env_sec, "frameskip", 1);
    }
#ifdef PUF_EVAL_SHOULD_FORWARD
    frameskip = 1;
#endif

#ifdef PUFFER_DRIVE
    if (do_eval) {
        if (!have_net) {
            fprintf(stderr, "eval checkpoint did not load (%s)\n",
                path ? path : "-");
            return 1;
        }
        if (!pick.path[0]) {
            snprintf(pick.path, sizeof(pick.path), "%s", path);
        }
        eval_run(&ini, env_sec, weights, hidden_size, num_layers,
            act_sizes, num_actions, &pick);
        free(weights);
        puf_ini_free(&ini);
        return 0;
    }
    if (anchor_path) {
        if (!saw_data_dir) {
            dict_set_str(env_sec, "data_dir", "data/womd");
        }
        if (!saw_episode) {
            dict_set(env_sec, "episode_length", 100000);
        }
        if (headless || record) {
            fprintf(stderr, "--anchor opens a window\n");
            return 1;
        }
        Env env = {0};
        env.checkpoint_ok = 1;
        env.checkpoint_error[0] = 0;
        env.sim_follow = 1;
        env.sim_lock_actions = 1;
        env.sim_user_size = 1;
        int start = 0;
        if (saw_map_id) {
            start = ademo_scene_index((int)dict_get(env_sec, "map_id"));
        }
        PufferNet* policy = NULL;
        if (have_net) {
            policy = make_puffernet(weights, 1, OBS_SIZE,
                hidden_size, num_layers, act_sizes, num_actions);
            printf("policy %s  hidden %d  layers %d\n",
                path, hidden_size, num_layers);
            fflush(stdout);
        } else if (path) {
            if (!opened) {
                fprintf(stderr, "policy did not load (%s: file not found)\n",
                    path);
            } else {
                fprintf(stderr,
                    "policy did not load (%s: %d floats, network wants %d)\n",
                    path, raw_floats, need);
            }
        }
        ademo_open(anchor_path);
        ademo_link(policy);
        ademo_boot(&env, env_sec, start);
        env.hud_extra = ademo_hud;
        env.ui_hot = ademo_hot;
        env.sim_reset = ademo_on_reset;
        env.sim_scene = ademo_on_scene;
        ademo_run(&env);
        ademo_close();
        if (policy) {
            free_puffernet(policy);
        }
        free(weights);
        ademo_shutdown();
        puf_close(&env);
        free(env.map_name);
        env.map_name = NULL;
        puf_ini_free(&ini);
        return 0;
    }
#endif
    Env env = {0};
    puf_init(&env, env_sec);
#ifdef PUF_HAS_SIM_CONTROL
#ifdef PUFFER_DRIVE
    if (anchor_path) {
        env.checkpoint_ok = 1;
        env.checkpoint_error[0] = 0;
        env.sim_follow = 1;
        env.sim_lock_actions = 1;
        env.sim_user_size = 1;
    } else
#endif
    {
    env.checkpoint_ok = have_net;
    if (!have_net) {
        if (!path) {
            snprintf(env.checkpoint_error, sizeof(env.checkpoint_error),
                "Checkpoint cannot be loaded, showing random behavior");
        } else if (!opened) {
            snprintf(env.checkpoint_error, sizeof(env.checkpoint_error),
                "Checkpoint cannot be loaded, showing random behavior (%s: file not found)",
                path);
        } else {
            snprintf(env.checkpoint_error, sizeof(env.checkpoint_error),
                "Checkpoint cannot be loaded, showing random behavior (%s: %d floats, network wants %d)",
                path, raw_floats, need);
        }
        sim_checkpoint_rejected(&env);
    }
    }
#endif

    // Heap, not VLAs: snake=256 / obs=968 overflows the 512KB WASM stack.
    size_t n_obs = (size_t)env.num_agents * (size_t)OBS_SIZE;
    size_t n_atn = (size_t)env.num_agents * (size_t)NUM_ATNS;
    size_t n_agt = env.num_agents;
    obs_t* observations = calloc(n_obs, sizeof(obs_t));
#if !defined(PUF_NMMO3_NET) && !defined(PUF_ASTEROIDS_NET) && !defined(PUF_MINIMAL_NET) && !defined(PUF_CRAFTAX_NET)
    float* obs_f = calloc(n_obs, sizeof(float));
#endif
    float* actions = calloc(n_atn, sizeof(float));
    float* rewards = calloc(n_agt, sizeof(float));
    float* terminals = calloc(n_agt, sizeof(float));
    int act_n = 0;
    for (int i = 0; i < num_actions; i++) {
        act_n += act_sizes[i];
    }
    unsigned char* masks = calloc(
        (size_t)env.num_agents * (size_t)act_n, 1);
    memset(masks, 1, (size_t)env.num_agents * (size_t)act_n);
    for (int i = 0; i < env.num_agents; i++) {
        env.agents[i].observations = observations + i * OBS_SIZE;
        env.agents[i].actions = actions + i * NUM_ATNS;
        env.agents[i].rewards = rewards + i;
        env.agents[i].terminals = terminals + i;
        env.agents[i].action_mask = masks + i * act_n;
        env.agents[i].policy = 0;
    }
    puf_reset(&env);
#ifdef PUFFER_DRIVE
    if (!anchor_path && env.log_spawn) {
        DictItem* maps = dict_find(env.cfg, "num_maps");
        int nmaps = maps ? (int)maps->value : 1;
        float span = 0.0f;
        vis_obs = observations;
        vis_act = actions;
        vis_rew = rewards;
        vis_term = terminals;
        vis_mask = masks;
        vis_mask_n = act_n;
        if (env.map_corners) {
            float span_x = env.map_corners[2] - env.map_corners[0];
            float span_y = env.map_corners[3] - env.map_corners[1];
            span = span_x > span_y ? span_x : span_y;
        }
        if (span > 700.0f) {
            env.sim_follow = 1;
        }
        if (nmaps > 1) {
            env.sim_scene = vis_next_map;
            env.hud_extra = vis_hud;
            env.ui_hot = vis_hot;
        }
        printf("map %d  horizon %d  span %.0f m  %s\n",
            env.map_id, env.episode_length, span, env.map_name);
        fflush(stdout);
    }
#endif



#ifdef PUF_NMMO3_NET
    MMONet* net = NULL;
    if (have_net) {
        net = init_mmonet_arch(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_ASTEROIDS_NET)
    AsteroidsNet* net = NULL;
    if (have_net) {
        net = init_asteroids_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_MINIMAL_NET)
    MinimalNet* net = NULL;
    if (have_net) {
        net = init_minimal_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#elif defined(PUF_CRAFTAX_NET)
    CraftaxNet* net = NULL;
    if (have_net) {
        net = init_craftax_net(weights, env.num_agents,
            hidden_size, num_layers);
    }
#else
    PufferNet* net = NULL;
    if (have_net) {
        net = make_puffernet(weights, env.num_agents, OBS_SIZE,
            hidden_size, num_layers, act_sizes, num_actions);
    }
#endif

#ifndef PLATFORM_WEB
    SetConfigFlags(FLAG_MSAA_4X_HINT);
#endif

#ifndef PUF_STEPS_PER_SEC
#define PUF_STEPS_PER_SEC 60
#endif
    // Interactive: one displayed frame is one step, paced by SetTargetFPS.
    // A catch-up burst draws several steps in one frame, so the view jumps.
#ifndef PUF_HAS_SIM_CONTROL
    const double sim_dt = 1.0 / PUF_STEPS_PER_SEC;
    double sim_accum = 0.0;
    double sim_prev = -1.0;
    int sim_tick_cap = 5;
#endif
    int hold = 0;
    int steps = 0;
    int recording = puf_record_enabled();
    if (recording) {
        puf_forward_hard = 1;
    }
    if (recording && path && !have_net) {
        fprintf(stderr, "record: checkpoint did not load (%s)\n", path);
        exit(1);
    }
    if (recording && !have_net) {
        // Coast at the logged speed. Action 0 is full brake and full steer.
        for (int i = 0; i < env.num_agents; i++) {
            actions[i * NUM_ATNS + 0] = 3;
            actions[i * NUM_ATNS + 1] = 6;
        }
    }
#ifndef PLATFORM_WEB
    if (!headless && !recording) {
        SetTargetFPS(60);
    }
#endif
    if (!headless && !recording) {
#ifdef PUFFER_DRIVE
        drive_note_value(net, &env);
#endif
        puf_render(&env);
    }
    // The sheet includes the spawn frame. Later frames are one step each,
    // and a reset is the episode after this scene, so it is not captured.
    if (recording) {
        puf_render(&env);
    }
    // Web: Raylib 5.5 WindowShouldClose() always emscripten_sleep(16).
    // Pace frames with puf_web_vsync. Native checks WindowShouldClose after render.
    while (recording
            ? !puf_record_done()
            : (headless
            ? (eval_episodes > 0 ? (env.log.n < eval_episodes)
                                 : (steps < 1024))
            : IsWindowReady())) {
        int ticks = 1;
        if (!headless && !recording) {
            puf_sim_poll(&env);
#ifdef PUFFER_DRIVE
            if (env.sim_scene) {
                vis_poll_maps(&env);
            }
#endif
#ifdef PUF_HAS_SIM_CONTROL
            ticks = 0;
            if (!puf_sim_paused(&env)) {
                ticks = 1;
            }
#else
            double now = GetTime();
            ticks = 0;
            if (puf_sim_paused(&env)) {
                // A held accumulator would burst several steps on resume.
                sim_accum = 0.0;
            } else if (sim_prev >= 0.0) {
                double dt = now - sim_prev;
                if (dt < 0.0) dt = 0.0;
                if (dt > 0.25) dt = 0.25;
                sim_accum += dt;
                if (sim_accum > sim_dt * sim_tick_cap) {
                    sim_accum = sim_dt * sim_tick_cap;
                }
                while (sim_accum >= sim_dt && ticks < sim_tick_cap) {
                    sim_accum -= sim_dt;
                    ticks++;
                }
            } else {
                ticks = 1;
            }
            sim_prev = now;
#endif
        }
#ifdef PUFFER_DRIVE
        int prev_step = env.timestep;
#endif
        for (int t = 0; t < ticks; t++) {
#ifdef PUF_EVAL_SHOULD_FORWARD
            int eval_fwd = env.tick_frames_left <= 0;
#else
            int eval_fwd = 1;
#endif
            int eval_human = !headless && IsWindowReady() &&
                IsKeyDown(KEY_LEFT_SHIFT);
            // Bin 0 is full brake and full lock. With no weights, coast,
            // and let Shift overwrite the selected car inside puf_step.
            if (!have_net) {
                for (int i = 0; i < env.num_agents; i++) {
                    actions[i * NUM_ATNS + 0] = 3;
                    actions[i * NUM_ATNS + 1] = 6;
                }
            }
            if (have_net && eval_fwd && hold == 0 && !eval_human) {
#ifdef PUF_NMMO3_NET
                forward(net, observations, terminals, actions);
#elif defined(PUF_ASTEROIDS_NET)
                forward_asteroids(net, (float*)observations, terminals, actions);
#elif defined(PUF_MINIMAL_NET)
                forward_minimal(net, (float*)observations, terminals, actions);
#elif defined(PUF_CRAFTAX_NET)
                forward_craftax(net, (float*)observations, terminals, actions, masks);
                env.predicted_value = craftax_value(net, 0);
#else
                float* fwd = (float*)observations;
                if (sizeof(obs_t) != sizeof(float)) {
                    for (size_t i = 0; i < n_obs; i++) {
                        obs_f[i] = observations[i];
                    }
                    fwd = obs_f;
                }
                forward_puffernet(net, fwd, actions, masks, terminals);
#endif
            }
            puf_step(&env);
            if (headless) {
                steps++;
            }
            if (eval_fwd) {
                int reset_hold = 0;
                for (int a = 0; a < env.num_agents; a++) {
                    if (rewards[a] != 0.0f || terminals[a] > 0.5f) {
                        reset_hold = 1;
                    }
                }
                hold = reset_hold ? 0 : (hold + 1) % frameskip;
            }
        }
#ifdef PUFFER_DRIVE
        // A reset is the next episode. Each followed car is removed
        // when it reaches its goal. Draw the frame where the last
        // one disappears, then stop.
        int ego_done = 0;
        if (recording && env.timestep < prev_step) {
            break;
        }
        if (recording && env.client && env.client->record_n > 0) {
            int all = 1;
            for (int k = 0; k < env.client->record_n; k++) {
                int ego = env.client->record_slot[k];
                if (ego < 0 || ego >= env.active_agent_count) {
                    continue;
                }
                Entity* car = &env.entities[ego];
                int gone = car->reached_goal
                    || car->x == INVALID_POSITION
                    || car->y == INVALID_POSITION;
                if (!gone) {
                    all = 0;
                }
            }
            const char* full_episode = getenv("DRIVE_RECORD_FULL");
            int until_episode = full_episode && full_episode[0]
                && full_episode[0] != '0';
            if (all && !until_episode) {
                ego_done = 1;
                printf("record: followed cars reached their goals at step %d\n",
                    env.timestep);
                fflush(stdout);
            }
        }
#endif
        if (!headless || recording) {
#ifdef PUFFER_DRIVE
            if (!recording) {
                drive_note_value(net, &env);
            }
#endif
            puf_render(&env);
            if (recording && (puf_record_done() || ego_done)) {
                break;
            }
#ifndef PLATFORM_WEB
            if (!recording && WindowShouldClose()) {
                break;
            }
#endif
        }
    }
    if (recording) {
        puf_record_finish();
    }

    if (headless && eval_episodes > 0) {
        float n = env.log.n;
        float perf = 0.0f;
        float score = 0.0f;
        if (n > 0.0f) {
            Log avg = env.log;
            float* acc = (float*)&avg;
            int nf = sizeof(Log) / sizeof(float);
            for (int i = 0; i < nf; i++) {
                acc[i] /= n;
            }
            Dict out = {0};
            puf_log(&avg, &out);
            dict_set(&out, "n", n);
            DictItem* pi = dict_find(&out, "perf");
            DictItem* si = dict_find(&out, "score");
            if (pi) perf = pi->value;
            if (si) score = si->value;
            dict_clear(&out);
        }
        printf("CPU_EVAL env=%s file_floats=%d need=%d match=%d untrained=%d n=%.0f perf=%.6f score=%.6f steps=%d agents=%d\n",
            env_name, shown_floats, need,
            (need - file_floats <= 7) ? 1 : 0,
            !have_net, n, perf, score, steps, env.num_agents);
        fflush(stdout);
    }

    puf_close(&env);
    puf_ini_free(&ini);
    return 0;
}

#endif
