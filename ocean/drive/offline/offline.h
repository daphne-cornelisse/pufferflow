// Included after simulation.h. Use the same motion model, observation layout,
// conditioning and action lookup tables as online Drive.
#include "offline_api.h"

typedef struct { float x, y, heading, vx, vy; } ReplayPose;
typedef struct { float accel, steer; int a, s; } InverseAction;

static ReplayPose logged_pose(const Entity *e, int t) {
    return (ReplayPose){e->traj_x[t], e->traj_y[t], e->traj_heading[t],
                        e->traj_vx[t], e->traj_vy[t]};
}

static InverseAction offline_action(const Entity *e, int t, float dt) {
    ReplayPose p = logged_pose(e,t), q = logged_pose(e,t+1);
    float v0 = p.vx*cosf(p.heading) + p.vy*sinf(p.heading);
    float v1 = q.vx*cosf(q.heading) + q.vy*sinf(q.heading);
    float yaw = normalize_heading(q.heading-p.heading);
    float steer = fabsf(v1)<1e-3f ? 0 : atan2f(yaw*bicycle_wheelbase(e->length),v1*dt);
    InverseAction out = {.accel=clip((v1-v0)/dt,ACCEL_MIN,ACCEL_MAX),
                         .steer=clip(steer,STEER_MIN,STEER_MAX)};
    out.a = (int)floorf((out.accel-ACCEL_MIN)*(NUM_ACCEL_BINS-1)/(ACCEL_MAX-ACCEL_MIN)+0.5f);
    out.s = (int)floorf((out.steer-STEER_MIN)*(NUM_STEER_BINS-1)/(STEER_MAX-STEER_MIN)+0.5f);
    return out;
}

static void offline_advance(ReplayPose *p, float length, float accel, float steer, float dt) {
    bicycle_integrate(&p->x,&p->y,&p->heading,&p->vx,&p->vy,length,accel,steer,dt);
}

static int track_ade(Drive *env, int index, double *continuous, double *discrete, double *log_error) {
    Entity *e=env->entities+index;
    float dt=env->dt;
    int count=0, valid=0, first=-1;
    float reach=0;
    ReplayPose c={0}, d={0};
    for (int t=0; t<e->array_size; t++) {
        if (!e->traj_valid[t]) continue;
        valid++;
        if (first<0) first=t;
        reach=fmaxf(reach,hypotf(e->traj_x[t]-e->traj_x[first],e->traj_y[t]-e->traj_y[first]));
        if (t==0 || !e->traj_valid[t-1]) c=d=logged_pose(e,t);
        if (t+1>=e->array_size || !e->traj_valid[t+1]) continue;
        InverseAction cmd=offline_action(e,t,dt);
        offline_advance(&c,e->length,cmd.accel,cmd.steer,dt);
        offline_advance(&d,e->length,ACCELERATION_VALUES[cmd.a],STEERING_VALUES[cmd.s],dt);
        *continuous+=hypotf(c.x-e->traj_x[t+1],c.y-e->traj_y[t+1]);
        *discrete+=hypotf(d.x-e->traj_x[t+1],d.y-e->traj_y[t+1]);
        env->timestep=t+1;
        move_expert(env,NULL,index);
        *log_error+=hypotf(e->x-e->traj_x[t+1],e->y-e->traj_y[t+1]);
        count++;
    }
    if (valid<10 || reach<1 || count==0) return 0;
    *log_error/=count;
    *continuous/=count;
    *discrete/=count;
    return count;
}

static void offline_init_observations(Drive *env,float target_speed,float collision,float offroad,float goal) {
    init_grid_map(env);
    env->grid_map->vision_range=21;
    init_neighbor_offsets(env);
    cache_neighbor_offsets(env);
    // The online fleet observation uses the nearest 31 when a scene has
    // more than 32 actors. No spawned cars or synthetic motion are used.
    env->spawn_agents=1;
    env->active_agent_count=env->num_objects;
    env->active_agent_indices=calloc(env->num_objects,sizeof(int));
    env->observations=calloc((size_t)env->num_objects*OBS_SIZE,sizeof(float));
    for (int i=0;i<env->num_objects;i++) {
        Entity *e=env->entities+i;
        env->active_agent_indices[i]=i;
        e->cruise_target=target_speed;
        e->reward_goal_cond=goal;
        e->reward_collision_cond=collision;
        e->reward_offroad_cond=offroad;
    }
}

int drive_offline_scene(const char *path, FILE *tracks, FILE *examples,
                        int focal_only, float target_speed, float collision, float offroad, float goal,
                        OfflineStats *stats) {
    Drive env={.dt=0.1f};
    init_action_space();
    env.entities=load_map_binary(path,&env);
    if (!env.entities) return -1;
    set_means(&env);
    int frames=0;
    unsigned char *eligible=calloc(env.num_objects,1);
    for (int i=0; i<env.num_objects; i++) {
        Entity *e=env.entities+i;
        if (e->type!=VEHICLE || (focal_only && i!=env.sdc_track_index)) continue;
        double c=0,d=0,log_error=0;
        int count=track_ade(&env,i,&c,&d,&log_error);
        if (!count) continue;
        fprintf(tracks,"%.16s,%d,%d,%.9g,%.9g,%.9g\n",env.scenario_id,e->id,count,c,d,log_error);
        stats->tracks++;
        stats->transitions+=count;
        stats->log_ade+=log_error;
        stats->continuous_ade+=c;
        stats->discrete_ade+=d;
        eligible[i]=1;
        if (frames<e->array_size) frames=e->array_size;
    }
    if (examples && frames) {
        offline_init_observations(&env,target_speed,collision,offroad,goal);
        for (int t=0;t+1<frames;t++) {
            for (int i=0;i<env.num_objects;i++) {
                Entity *e=env.entities+i;
                e->removed=t>=e->array_size || !e->traj_valid[t];
                if (e->removed) continue;
                ReplayPose p=logged_pose(e,t);
                e->x=p.x; e->y=p.y; e->heading=p.heading;
                e->heading_x=cosf(p.heading); e->heading_y=sinf(p.heading);
                e->vx=p.vx; e->vy=p.vy;
            }
            compute_observations(&env);
            for (int i=0;i<env.num_objects;i++) {
                Entity *e=env.entities+i;
                if (!eligible[i] || e->removed || t+1>=e->array_size || !e->traj_valid[t+1]) continue;
                InverseAction cmd=offline_action(e,t,env.dt);
                float label[2]={(float)cmd.a,(float)cmd.s};
                fwrite(env.observations+(size_t)i*OBS_SIZE,sizeof(float),OBS_SIZE,examples);
                fwrite(label,sizeof(float),2,examples);
                stats->examples++;
            }
        }
        free_allocated(&env);
    } else {
        for (int i=0;i<env.num_entities;i++) free_entity(env.entities+i);
        free(env.entities);
        free(env.tracks_to_predict_indices);
    }
    free(eligible);
    return ferror(tracks) || (examples && ferror(examples)) ? -1 : 0;
}
