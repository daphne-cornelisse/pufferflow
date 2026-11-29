#pragma once
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int tracks;
    long transitions, examples;
    double continuous_ade, discrete_ade, log_ade;
} OfflineStats;

// Input is a validated PufferDrive trajectory binary. Each output row is
// OBS_SIZE float32 features followed by two float32 categorical labels.
int drive_offline_scene(const char *path, FILE *tracks, FILE *examples,
                        int focal_only, float target_speed, float collision, float offroad, float goal,
                        OfflineStats *stats);
#ifdef __cplusplus
}
#endif
