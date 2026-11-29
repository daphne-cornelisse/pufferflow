#pragma once
// Observation constants
#define MAX_ROAD_SEGMENT_OBSERVATIONS 128

// Maximum number of agents per scene
#ifndef MAX_AGENTS
#define MAX_AGENTS 32
#endif
// Active cars in a spawned fleet. Observation width stays MAX_AGENTS.
#define ACTOR_CAP 256
#define STOP_AGENT 1
#define REMOVE_AGENT 2

#define ROAD_FEATURES 7
#define ROAD_FEATURES_ONEHOT 13
#define PARTNER_FEATURES 7
// Four corners of the ego box, closest agents only. Center view stays 31 slots.
#define CORNER_VIEWS 4
#define CORNER_PARTNERS 16
#define DRIVE_CORNER_OBS (CORNER_VIEWS * CORNER_PARTNERS * PARTNER_FEATURES)
#define DRIVE_MAX_OBS(ego_dim)                                                                                         \
    ((ego_dim) + PARTNER_FEATURES * (MAX_AGENTS - 1) + DRIVE_CORNER_OBS +                                              \
     ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS)

#define EGO_FEATURES 14

#define NUM_ACCEL_BINS 257
#define ACCEL_MIN -16.0f
#define ACCEL_MAX 16.0f

#define NUM_STEER_BINS 257
#define STEER_MIN -0.70f
#define STEER_MAX 0.70f
