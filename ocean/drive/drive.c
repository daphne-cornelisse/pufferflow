#include "simulation.h"

void drive_action_values(float *accel,float *steer) {
    init_action_space();
    memcpy(accel, ACCELERATION_VALUES, sizeof(ACCELERATION_VALUES));
    memcpy(steer, STEERING_VALUES, sizeof(STEERING_VALUES));
}

static void init_scene(Env *env, Dict *kwargs, int cars, int map) {
    Drive *s = calloc(1, sizeof(*s));
    env->sim = s;
    env->num_agents = cars;
    env->agents = calloc(cars, sizeof(Agent));
    s->spawn_agents = s->num_agents = cars;
    s->map_name = malloc(512);
    snprintf(s->map_name, 512, "%s/map_%03d.bin", dict_get_str(kwargs, "map_dir"), map);
    s->control_mode = CONTROL_AGENTS;
    s->sdc_controller = s->non_sdc_controller = s->non_vehicle_controller = CONTROLLER_POLICY;
    s->fix_rewards = s->fix_lambdas = 1;
    s->async_resets = dict_get(kwargs,"async_resets");
    s->dt = 0.1f;
    s->goal_behavior = 1;
    s->terminate_on_failure = 1;
    s->episode_length = dict_get(kwargs, "episode_length");
    s->goal_radius = dict_get(kwargs, "goal_radius");
    s->goal_distance_min = dict_get(kwargs, "goal_distance_min");
    s->goal_distance_max = dict_get(kwargs, "goal_distance_max");
    s->reward_goal = dict_get(kwargs, "reward_goal");
    s->reward_vehicle_collision = dict_get(kwargs, "reward_vehicle_collision");
    s->reward_offroad_collision = dict_get(kwargs, "reward_offroad_collision");
    s->target_speed = dict_get(kwargs, "target_speed");
    s->target_speed_min = dict_get(kwargs, "target_speed_min");
    s->target_speed_max = dict_get(kwargs, "target_speed_max");
    s->randomize_target_speed = dict_get(kwargs, "randomize_target_speed");
    s->speed_reward_weight = dict_get(kwargs, "speed_reward_weight");
    s->speed_reward_sigma = dict_get(kwargs, "speed_reward_sigma");
    s->accel_penalty = dict_get(kwargs, "accel_penalty");
    allocate(s);
    assert(s->active_agent_count == cars);
}

void puf_init(Env *env, Dict *kwargs) {
    init_scene(env, kwargs, dict_get(kwargs, "spawn_agents"), dict_get(kwargs, "map_id"));
}

Env *my_vec_init(int *count, int *starts, int *counts, Dict *vec, Dict *kwargs) {
    int buffers = dict_get(vec, "num_buffers");
    int slots = (int)dict_get(vec, "total_agents") / buffers;
    int cars = dict_get(kwargs, "spawn_agents");
    int maps = dict_get(kwargs, "num_maps");
    assert(cars > 0 && cars <= ACTOR_CAP && maps > 0);
    int scenes = (slots + cars - 1) / cars;
    *count = scenes * buffers;
    Env *envs = calloc(*count, sizeof(Env));
    for (int b = 0; b < buffers; b++) {
        starts[b] = b * scenes;
        counts[b] = scenes;
        for (int i = 0; i < scenes; i++) {
            int left = slots - i * cars;
            init_scene(envs + starts[b] + i, kwargs, left < cars ? left : cars, rand() % maps);
        }
    }
    return envs;
}

static void publish(Env *env) {
    Drive *s = env->sim;
    for (int i = 0; i < env->num_agents; i++) {
        Agent *a = env->agents + i;
        if (!env->external_observations) memcpy(a->observations, s->observations + i * OBS_SIZE, OBS_SIZE * sizeof(float));
        *a->rewards = s->rewards[i];
        *a->terminals = s->terminals[i];
    }
}

void puf_reset(Env *env) {
    c_reset(env->sim);
    publish(env);
}

void puf_step(Env *env) {
    Drive *s = env->sim;
    for (int i = 0; i < env->num_agents; i++) {
        for (int h = 0; h < NUM_ATNS; h++) {
            ((int *)s->actions)[i * NUM_ATNS + h] = (int)env->agents[i].actions[h];
        }
    }
    s->log = env->log;
    c_step(s);
    env->log = s->log;
    publish(env);
}

void puf_close(Env *env) {
    if (env->external_observations) env->sim->observations = NULL;
    free_allocated(env->sim);
    free(env->sim->map_name);
    free(env->sim);
    free(env->agents);
}

void puf_render(Env *env) {
    c_render(env->sim, VIEW_MODE_SIM_STATE, 0);
}

void puf_log(Log *log, Dict *out) {
    float safe = log->cruise_agents ? log->safe_cruising_score / log->cruise_agents : 0;
    dict_set(out, "safe_cruising_score", safe);
    dict_set(out, "perf", safe);
    dict_set(out, "score", log->score);
    dict_set(out, "collision_rate", log->collision_rate);
    dict_set(out, "offroad_rate", log->offroad_rate);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "n", log->n);
}

void drive_set_length(Env *env, int length) { env->sim->episode_length = length; }
int drive_truncated(Env *env, int i) { return env->sim->truncations[i]; }

void drive_record_frame(Env *env, const char *path) {
    env->sim->render_mode = RENDER_HEADLESS;
    env->sim->record_path = path;
    c_render(env->sim, VIEW_MODE_FOLLOW_AGENT, 1);
}


void drive_bind_observations(Env *env, float *observations) {
    if (!env->external_observations) free(env->sim->observations);
    env->sim->observations = observations;
    env->external_observations = 1;
}

#include "offline/offline.h"
