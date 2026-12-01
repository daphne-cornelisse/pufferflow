// Closed-loop focal vehicle evaluation with time-aligned human-replay neighbors.
#include "../simulation.h"
#include "offline.h"
#define EXPORT __attribute__((visibility("default")))

EXPORT Drive *eval_open(const char *path,float speed,float collision,float offroad,float goal) {
    Drive *env=calloc(1,sizeof(Drive));
    env->dt=.1f;
    env->entities=load_map_binary(path,env);
    if (!env->entities) {free(env); return NULL;}
    init_action_space();
    set_means(env);
    offline_init_observations(env,speed,collision,offroad,goal);
    return env;
}

static void place_pose(Entity *agent,ReplayPose p) {
    agent->x=p.x; agent->y=p.y; agent->vx=p.vx; agent->vy=p.vy;
    agent->heading=p.heading;agent->heading_x=cosf(p.heading);agent->heading_y=sinf(p.heading);
}

// Return 1 when t -> t+1 is a scored transition. Preserve the policy's
// predicted pose between steps, resetting only at valid segment starts.
EXPORT int eval_observe(Drive *env,int t,float *observation) {
    int focal=env->sdc_track_index;
    Entity *ego=env->entities+focal;
    if (t+1>=ego->array_size || !ego->traj_valid[t] || !ego->traj_valid[t+1]) return 0;
    env->timestep=t;
    for(int i=0;i<env->num_objects;i++) {
        Entity *e=env->entities+i;
        e->removed=t>=e->array_size || !e->traj_valid[t];
        if (!e->removed && (i!=focal || t==0 || !ego->traj_valid[t-1]))
            place_pose(e,logged_pose(e,t));
    }
    compute_observations(env);
    memcpy(observation,env->observations+(size_t)focal*OBS_SIZE,OBS_SIZE*sizeof(float));
    return 1;
}

EXPORT double eval_step(Drive *env,int a,int s) {
    Entity *ego=env->entities+env->sdc_track_index;
    ReplayPose p={ego->x,ego->y,ego->heading,ego->vx,ego->vy};
    offline_advance(&p,ego->length,ACCELERATION_VALUES[a],STEERING_VALUES[s],env->dt);
    place_pose(ego,p);
    ReplayPose target=logged_pose(ego,env->timestep+1);
    return hypot(p.x-target.x,p.y-target.y);
}

EXPORT void eval_close(Drive *env) {
    free_allocated(env);
    free(env);
}

EXPORT void eval_grid(float *out) {
    init_action_space();
    memcpy(out,ACCELERATION_VALUES,sizeof(ACCELERATION_VALUES));
    memcpy(out+NUM_ACCEL_BINS,STEERING_VALUES,sizeof(STEERING_VALUES));
}

EXPORT void eval_pose(Drive *env,float *out) {
    const Entity *ego=env->entities+env->sdc_track_index;
    out[0]=ego->x+env->world_mean_x;
    out[1]=ego->y+env->world_mean_y;
    out[2]=ego->heading;
}

// BC observes the focal state at t and logs all other actors at the same tick.
// Optional repaired states use original map coordinates, before set_means().
EXPORT int teacher_observe(Drive *env,int t,const float *state,float *observation) {
    Entity *ego=env->entities+env->sdc_track_index;
    ReplayPose p=logged_pose(ego,t);
    if (state) p=(ReplayPose){state[0]-env->world_mean_x,state[1]-env->world_mean_y,
                               state[2],state[3],state[4]};
    place_pose(ego,p);
    return eval_observe(env,t,observation);
}
