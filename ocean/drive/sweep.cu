// Drive uses the same Protein coordinator as the generic native trainer.
#include <spawn.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include "ini.h"
#define BLOCK_SIZE 256
#include "block_reduce.cuh"
#include "protein.cu"

static double wall_clock() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#include "run_sweep.h"

int main(int argc, char **argv) {
    if (argc<3) return 2;
    Ini ini{};
    puf_ini_load_file(&ini,argv[2]);
    setenv("DRIVE_SWEEP_CONFIG",argv[2],1);
    for (int i=3; i<argc; i++) {
        if (strcmp(argv[i],"--wandb")==0) setenv("DRIVE_SWEEP_WANDB","1",1);
        else puf_ini_apply_arg(&ini,"base",argv[i],i);
    }
    run_sweep(&ini,argv[1]);
    puf_ini_free(&ini);
}
