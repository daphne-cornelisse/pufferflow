#pragma once
#include "../drive.h"
#include <torch/script.h>

struct FrozenAnchor {
    torch::jit::Module model;
    torch::Tensor training_mean;
    double coef;

    FrozenAnchor(const char *path,double coef,torch::Device device)
        : model(torch::jit::load(path,torch::kCPU)),coef(coef) {
        auto grid=torch::empty({2,NUM_ACCEL_BINS},torch::kFloat32);
        static_assert(NUM_ACCEL_BINS==NUM_STEER_BINS);
        drive_action_values(grid[0].data_ptr<float>(),grid[1].data_ptr<float>());
        TORCH_CHECK(model.hasattr("action_grid") && torch::equal(grid,model.attr("action_grid").toTensor()),
                    "Anchor action grid differs from Drive");
        model.eval();
        for (auto param:model.parameters()) param.set_requires_grad(false);
        model.to(device);
        training_mean=model.attr("mean").toTensor();
        TORCH_CHECK(training_mean.numel()==OBS_SIZE,"Anchor observation size differs from Drive");
    }

    torch::Tensor kl(const torch::Tensor &observations,const torch::Tensor &logits,const torch::Tensor &mask) {
        auto targets=[&]() {
            torch::NoGradGuard guard;
            auto x=observations.reshape({-1,OBS_SIZE}).clone();
            // BC saw fixed conditioning. Keep the RL policy's input untouched.
            x.narrow(1,0,4).copy_(training_mean.narrow(0,0,4));
            x.select(1,12).copy_(training_mean[12]);
            x.select(1,13).copy_(x.select(1,12)-x.select(1,6));
            return model.forward({x}).toTuple();
        }();
        auto current=logits.flatten(0,1).split_with_sizes({NUM_ACCEL_BINS,NUM_STEER_BINS},1);
        torch::Tensor per_state=torch::zeros_like(mask).flatten();
        for (size_t head=0;head<current.size();head++) {
            auto target_logp=targets->elements().at(head).toTensor().log_softmax(-1);
            auto policy_logp=current[head].log_softmax(-1);
            per_state=per_state+(target_logp.exp()*(target_logp-policy_logp)).sum(-1);
        }
        return (per_state*mask.flatten()).sum()/mask.sum().clamp_min(1);
    }
};
