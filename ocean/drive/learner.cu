// Use the native trainer's FP32 kernels with the Drive encoder and LibTorch LSTM.
#define PUFFER_ALGO_ONLY
#define PRECISION_FLOAT
#define ENV_HEADER "ocean/drive/drive.h"
#include "pufferl.cu"
#include "learner.h"
#include <vector>

struct DriveLearner {
    std::vector<Prec> shapes;
    Allocator params{}, workspace{};
    Muon muon{};
    int *heads{};
    PPOBufs ppo{};
    TrainGraph graph{};
    Allocator batch{};
    int rows{}, horizon{};
};

DriveLearner *drive_learner_create(const long *rows, const long *cols, int count, float momentum) {
    auto *l = new DriveLearner;
    l->shapes.resize(count);
    for (int i=0; i<count; i++) {
        l->shapes[i] = {.shape={rows[i],cols[i]}};
        alloc_register(&l->params,&l->shapes[i]);
    }
    cublas_init_stream(0);
    muon_init(&l->muon,&l->params,momentum,&l->workspace);
    alloc_create(&l->workspace);
    const int heads[] = ACT_SIZES;
    cudaMalloc(&l->heads,sizeof(heads));
    cudaMemcpy(l->heads,heads,sizeof(heads),cudaMemcpyHostToDevice);
    return l;
}

static void release_batch(DriveLearner *l) {
    cudaFree(l->batch.mem);
    cudaFree(l->ppo.ent_coef);
    free(l->batch.regs);
    l->batch = {};
}

void drive_learner_destroy(DriveLearner *l) {
    release_batch(l);
    cudaFree(l->heads);
    cudaFree(l->muon.lr);
    cudaFree(l->muon.grad_norm);
    cudaFree(l->muon.ns_norm);
    cudaFree(l->muon.norm_partials);
    cudaFree(l->workspace.mem);
    free(l->params.regs);
    free(l->workspace.regs);
    auto &blas = g_cublas_streams[--g_num_cublas_streams];
    cublasDestroy(blas.handle);
    cudaFree(blas.workspace);
    delete l;
}

void drive_muon_step(DriveLearner *l, float *weights, float *grads, float lr, float max_norm) {
    long n = l->params.total_elems;
    cudaMemcpy(l->muon.lr,&lr,sizeof(lr),cudaMemcpyHostToDevice);
    muon_step(&l->muon,Float{weights,{n}},Prec{grads,{n}},max_norm);
}

void drive_loss(DriveLearner *l, const DriveLoss &v) {
    const int width = NUM_ACCEL_BINS + NUM_STEER_BINS;
    const int n = v.rows*v.horizon;
    if (l->rows!=v.rows || l->horizon!=v.horizon) {
        release_batch(l);
        register_train_buffers(l->graph,&l->batch,v.rows,v.horizon);
        register_ppo_buffers(l->ppo,&l->batch,v.rows,v.horizon,width,false);
        l->graph.mb_action_mask = {.shape={v.rows,v.horizon,width}};
        alloc_register(&l->batch,&l->graph.mb_action_mask);
        alloc_create(&l->batch);
        std::vector<float> ones(n*width,1);
        cudaMemcpy(l->graph.mb_action_mask.data,ones.data(),ones.size()*sizeof(float),cudaMemcpyHostToDevice);
        l->rows=v.rows;
        l->horizon=v.horizon;
    }
    auto &g = l->graph;
    g.mb_actions.data=v.actions;
    g.mb_logprobs.data=v.old_logp;
    g.mb_values.data=v.old_value;
    Prec dec{v.decoder,{v.rows,v.horizon,width+1}}, logstd{};
    cache_imp_and_v<<<grid_size(n),BLOCK_SIZE>>>(dec,v.actions,v.old_logp,g.mb_action_mask.data,
        logstd,l->heads,g.mb_imp.data,g.mb_gae_v.data,v.grad_logits,v.grad_value);
    puff_advantage<<<(v.rows+63)/64,64>>>(g.mb_gae_v.data,v.reward,v.done,
        v.vtrace ? g.mb_imp.data : nullptr,v.advantages,v.returns,
        v.gamma,v.lambda,v.rho_clip,v.c_clip,v.rows,v.horizon);
    auto graph=g;
    graph.mb_advantages.data=v.advantages;
    graph.mb_returns.data=v.returns;
    cudaMemcpy(l->ppo.ent_coef,&v.entropy,sizeof(float),cudaMemcpyHostToDevice);
    auto ppo=l->ppo;
    ppo.grad_logits.data=v.grad_logits;
    ppo.grad_values.data=v.grad_value;
    ppo_loss_fwd_bwd(dec,logstd,graph,l->heads,v.losses,v.clip,v.vf_clip,v.vf_coef,
        ppo.ent_coef,ppo,false,0);
}
