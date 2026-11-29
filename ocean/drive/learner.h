#pragma once
struct DriveLearner;
struct DriveLoss {
    float *decoder, *actions, *old_logp, *old_value, *reward, *done;
    float *advantages, *returns, *grad_logits, *grad_value, *losses;
    float clip, vf_clip, vf_coef, entropy, gamma, lambda, rho_clip, c_clip;
    bool vtrace;
    int rows, horizon;
};
DriveLearner *drive_learner_create(const long *rows, const long *cols, int count, float momentum);
void drive_learner_destroy(DriveLearner *);
void drive_muon_step(DriveLearner *, float *weights, float *grads, float lr, float max_norm);
void drive_loss(DriveLearner *, const DriveLoss &);
