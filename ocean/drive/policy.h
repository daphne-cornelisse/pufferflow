#pragma once
#include <torch/torch.h>
#include "dimensions.h"

using torch::Tensor;
namespace nn = torch::nn;
using State = std::tuple<Tensor, Tensor>;

#ifdef DRIVE_FUSED_CUDA
std::vector<Tensor> drive_encoder_forward(at::TensorList);
std::vector<Tensor> drive_encoder_backward(Tensor, at::TensorList);

class FusedDriveEncoder : public torch::autograd::Function<FusedDriveEncoder> {
public:
    static Tensor forward(torch::autograd::AutogradContext *ctx, at::TensorList inputs) {
        ctx->save_for_backward(inputs.vec());
        return drive_encoder_forward(inputs).front();
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
            torch::autograd::variable_list grads) {
        auto weights = drive_encoder_backward(grads.front(), ctx->get_saved_variables());
        weights.insert(weights.begin(), Tensor{}); // Observations have no gradient.
        return weights;
    }
};
#endif

struct DrivePolicy : nn::Module {
    nn::ModuleList towers{nullptr};
    nn::Linear projection{nullptr}, actor{nullptr}, critic{nullptr};
    nn::LSTM lstm{nullptr};

    explicit DrivePolicy(int64_t layers) {
        TORCH_CHECK(layers >= 1, "policy.num_layers must be positive");
        towers = register_module("towers", nn::ModuleList());
        for (int width : {EGO_FEATURES, ROAD_FEATURES_ONEHOT, PARTNER_FEATURES,
                          PARTNER_FEATURES, PARTNER_FEATURES, PARTNER_FEATURES, PARTNER_FEATURES}) {
            towers->push_back(nn::Sequential(nn::Linear(width, 64),
                nn::LayerNorm(nn::LayerNormOptions({64})), nn::Linear(64, 64)));
        }
        projection = register_module("projection", nn::Linear(448, 256));
        actor = register_module("actor", nn::Linear(256, NUM_ACCEL_BINS + NUM_STEER_BINS));
        critic = register_module("critic", nn::Linear(256, 1));
        for (auto &p : named_parameters()) {
            if (p.value().dim() == 2) nn::init::orthogonal_(p.value());
            else if (p.key().find("bias") != std::string::npos) nn::init::zeros_(p.value());
        }
        lstm = register_module("lstm", nn::LSTM(nn::LSTMOptions(256, 256).num_layers(layers).batch_first(true)));
    }

    Tensor encode(Tensor obs) {
#ifdef DRIVE_FUSED_CUDA
        if (obs.is_cuda()) {
            std::vector<Tensor> args{obs};
            for (int i : {0, 2, 1}) {
                auto params = towers[i]->parameters();
                args.insert(args.end(), params.begin(), params.end());
            }
            for (int j = 0; j < 6; j++) {
                std::vector<Tensor> corners;
                for (int i = 3; i < 7; i++) corners.push_back(towers[i]->parameters()[j]);
                args.push_back(torch::stack(corners));
            }
            args.push_back(projection->weight);
            args.push_back(projection->bias);
            return FusedDriveEncoder::apply(at::TensorList(args));
        }
#endif
        int offset = EGO_FEATURES;
        std::vector<Tensor> pools(3 + CORNER_VIEWS);
        auto tower = [&](int i, Tensor x) {
            return towers[i]->as<nn::Sequential>()->forward(x);
        };
        pools[0] = tower(0, obs.narrow(1, 0, offset));
        auto partners = [&](int tower_index, int slots) {
            auto x = obs.narrow(1, offset, slots * PARTNER_FEATURES);
            offset += slots * PARTNER_FEATURES;
            return std::get<0>(tower(tower_index, x.reshape({-1, slots, PARTNER_FEATURES})).max(1));
        };
        pools[2] = partners(2, MAX_AGENTS - 1);
        for (int i = 0; i < CORNER_VIEWS; i++) pools[3+i] = partners(3+i, CORNER_PARTNERS);
        auto road = obs.slice(1, offset).reshape({-1, MAX_ROAD_SEGMENT_OBSERVATIONS, ROAD_FEATURES});
        auto category = torch::one_hot(road.select(2, ROAD_FEATURES-1).to(torch::kLong), 7);
        pools[1] = std::get<0>(tower(1, torch::cat({road.slice(2, 0, ROAD_FEATURES-1), category}, 2)).max(1));
        return torch::relu(projection(torch::gelu(torch::cat(pools, 1))));
    }

    std::tuple<Tensor, Tensor, State> forward(Tensor obs, std::optional<State> state = {}, Tensor done = {}) {
        auto x = encode(obs.flatten(0, 1)).reshape({obs.size(0), obs.size(1), 256});
        if (done.defined()) {
            std::vector<Tensor> outputs;
            for (int t=0;t<x.size(1);t++) {
                auto keep=(1-done.select(1,t)).view({1,-1,1});
                State initial{std::get<0>(*state)*keep,std::get<1>(*state)*keep};
                auto [out,next]=lstm->forward(x.narrow(1,t,1),initial);
                outputs.push_back(out);
                state=next;
            }
            auto hidden=torch::cat(outputs,1);
            return {actor(hidden),critic(hidden).squeeze(-1),*state};
        }
        auto [hidden, next] = lstm->forward(x, state);
        return {actor(hidden), critic(hidden).squeeze(-1), next};
    }
};
