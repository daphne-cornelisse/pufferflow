#pragma once
typedef float obs_t;
#ifdef __cplusplus
extern "C" {
#endif
#include "pufferenv.h"
#include "dimensions.h"

#define OBS_SIZE DRIVE_MAX_OBS(EGO_FEATURES)
#define NUM_ATNS 2
#define ACT_SIZES {NUM_ACCEL_BINS, NUM_STEER_BINS}
#define MY_VEC_INIT

struct Log {
    float episode_return;
    float episode_length;
    float score;
    float goals_reached_this_episode;
    float goals_sampled_this_episode;
    float offroad_rate;
    float collision_rate;
    float completion_rate;
    float offroad_per_agent;
    float collisions_per_agent;
    float dnf_rate;
    float speed_at_goal;
    float active_agent_count;
    float expert_static_agent_count;
    float static_agent_count;
    float perc_other;
    float route_progress; // Longitudinal continuous route completion
    float displacement_error_avg; // ADE
    float displacement_samples;
    float n;
    float failures_per_mile;
    // Cruise metrics. Steps are summed over the episode, then pooled.
    float speeding_steps;
    float cruise_steps;
    float ff_steps;
    float ff_gauss;
    float safe_cruising_score;
    // Sums of per-agent rates. vec_log divides by n; my_log divides by cruise_agents.
    float speeding_rate;
    float free_flow_efficiency;
    float cruise_agents;
};

struct Env {
    struct Drive *sim;
    Agent *agents;
    Log log;
    int num_agents, tag, boundary_reached;
    unsigned int rng;
    int external_observations;
};

Env *my_vec_init(int *count, int *starts, int *counts, Dict *vec, Dict *kwargs);
void drive_action_values(float *accel, float *steer);
void drive_bind_observations(Env *env, float *observations);
void drive_record_frame(Env *env, const char *path);
void drive_set_length(Env *env, int length);
int drive_truncated(Env *env, int i);
#ifdef __cplusplus
}
#endif
