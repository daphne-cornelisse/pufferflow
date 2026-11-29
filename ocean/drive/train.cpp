#include "policy.h"
#include "drive.h"
#include "train_result.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <omp.h>
#ifdef DRIVE_FUSED_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

using Metrics = std::map<std::string,double>;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

struct Fleet {
    int count, cars;
    std::vector<Env> scenes;
    Tensor obs, actions, rewards, terminals, truncated, dead;
    std::optional<State> state;

    Fleet(Dict *cfg, int maps, int density, bool fixed = false, bool pinned = false)
        : count(maps), cars(maps*density), scenes(maps),
          obs(torch::zeros({cars, OBS_SIZE}, torch::TensorOptions().pinned_memory(pinned))), actions(torch::zeros({cars, 2})),
          rewards(torch::zeros(cars)), terminals(torch::zeros(cars)),
          truncated(torch::zeros(cars)), dead(torch::zeros(cars)) {
        Dict envcfg{};
        dict_copy(&envcfg,cfg);
        dict_set(&envcfg, "spawn_agents", density);
        if (fixed) dict_set(&envcfg, "randomize_target_speed", 0);
        for (int m = 0; m < maps; m++) {
            dict_set(&envcfg, "map_id", fixed ? m : rand() % (int)dict_get(cfg, "num_maps"));
            auto &e = scenes[m];
            puf_init(&e, &envcfg);
            for (int i = 0; i < density; i++) {
                int j = m*density+i;
                e.agents[i] = {obs.data_ptr<float>()+j*OBS_SIZE, actions.data_ptr<float>()+j*2,
                    rewards.data_ptr<float>()+j, terminals.data_ptr<float>()+j, nullptr, 0};
            }
            drive_bind_observations(&e,e.agents[0].observations);
            puf_reset(&e);
        }
        dict_clear(&envcfg);
    }
    ~Fleet() { for (auto &e : scenes) puf_close(&e); }
    void step(Tensor a) {
        actions.copy_(a);
        #pragma omp parallel for if(!omp_in_parallel())
        for (int m = 0; m < count; m++) {
            auto &e = scenes[m];
            puf_step(&e);
            for (int i = 0; i < e.num_agents; i++)
                truncated.data_ptr<float>()[m*e.num_agents+i] = drive_truncated(&e,i);
        }
    }
    void length(int n) { for (auto &e : scenes) drive_set_length(&e,n); }
    void collect(Log &sum) {
        for (auto &e : scenes) {
            sum.n += e.log.n;
            sum.cruise_agents += e.log.cruise_agents;
            sum.safe_cruising_score += e.log.safe_cruising_score;
            sum.speeding_rate += e.log.speeding_rate;
            sum.free_flow_efficiency += e.log.free_flow_efficiency;
            sum.score += e.log.score;
            sum.collision_rate += e.log.collision_rate;
            sum.offroad_rate += e.log.offroad_rate;
            sum.episode_length += e.log.episode_length;
            sum.episode_return += e.log.episode_return;
            sum.completion_rate += e.log.completion_rate;
            sum.offroad_per_agent += e.log.offroad_per_agent;
            sum.collisions_per_agent += e.log.collisions_per_agent;
            sum.route_progress += e.log.route_progress;
            sum.displacement_error_avg += e.log.displacement_error_avg;
            sum.failures_per_mile += e.log.failures_per_mile;
            e.log = {};
        }
    }
};

struct Decisions { Tensor action, logp, entropy; };
Decisions decide(Tensor logits, Tensor actions = {}) {
    std::vector<Tensor> chosen;
    Tensor logp, entropy;
    int h = 0;
    for (auto head : logits.split_with_sizes({NUM_ACCEL_BINS, NUM_STEER_BINS}, -1)) {
        auto lp = head.log_softmax(-1), prob = lp.exp();
        auto a = actions.defined() ? actions.select(-1,h).unsqueeze(-1)
            : prob.flatten(0,1).multinomial(1).reshape({head.size(0),head.size(1),1});
        chosen.push_back(a);
        auto l = lp.gather(-1,a).squeeze(-1), ent = -(lp*prob).sum(-1);
        logp = h ? logp+l : l;
        entropy = h ? entropy+ent : ent;
        h++;
    }
    return {torch::cat(chosen,-1), logp, entropy};
}

struct Batch { Tensor obs, act, logp, value, reward, done, mask; };
Batch rollout(DrivePolicy &p, Fleet &f, Batch b, int tmax, torch::Device device, double gamma, Metrics &stats) {
    auto start = Clock::now();
    torch::NoGradGuard guard;
    f.state.reset();
    f.dead.zero_();
    int n = f.cars;
    for (int seg = 0; seg < 2; seg++) {
        for (int t = 0; t < tmax; t++) {
            auto slot = [&](Tensor x) { return x.narrow(0,seg*n,n).select(1,t); };
            auto stage = Clock::now();
            auto x = f.obs.to(device,torch::kFloat32,true);
            slot(b.obs).copy_(x);
            stats["performance/eval_copy"] += elapsed(stage);
            stage = Clock::now();
            // Bound inference workspace on large fleets.
            std::vector<Tensor> h,c,a;
            int offset = 0;
            for (auto chunk : x.split(device.is_cuda() ? 4096 : 512)) {
                int rows = chunk.size(0);
                std::optional<State> initial;
                if (f.state) initial = State{std::get<0>(*f.state).narrow(1,offset,rows),
                                             std::get<1>(*f.state).narrow(1,offset,rows)};
                auto [logits,v,next] = p.forward(chunk.unsqueeze(1),initial);
                auto d = decide(logits);
                slot(b.value).narrow(0,offset,rows).copy_(v.squeeze(1));
                slot(b.logp).narrow(0,offset,rows).copy_(d.logp.squeeze(1));
                a.push_back(d.action.squeeze(1)); h.push_back(std::get<0>(next)); c.push_back(std::get<1>(next));
                offset += rows;
            }
            f.state = State{torch::cat(h,1),torch::cat(c,1)};
            auto actions = torch::cat(a);
            stats["performance/eval_forward"] += elapsed(stage);
            stage = Clock::now();
            slot(b.act).copy_(actions);
            slot(b.mask).copy_(1-f.dead);
            slot(b.done).copy_((f.truncated+f.terminals).clamp_max(1));
            slot(b.reward).copy_(f.rewards.clamp(-1,1));
            if (t) slot(b.reward).add_((f.truncated*(1-f.terminals)).to(device)*gamma*
                b.value.narrow(0,seg*n,n).select(1,t-1));
            f.dead = (f.dead+f.terminals).clamp_max(1)*(1-f.truncated);
            stats["performance/eval_misc"] += elapsed(stage);
            stage = Clock::now();
            f.step(actions);
            stats["performance/env"] += elapsed(stage);
        }
    }
    b.reward.mul_(b.mask);
    b.value.mul_(b.mask);
    b.done.masked_fill_(b.mask == 0, 1);
    stats["performance/eval"] = elapsed(start);
    return b;
}

using Buffers = std::vector<std::unique_ptr<Fleet>>;

static Batch collect_rollout(DrivePolicy &policy, Buffers &buffers, int tmax,
                             torch::Device device, double gamma, int threads, Metrics &stats) {
    auto start = Clock::now();
    int n = buffers.size()*buffers.front()->cars;
    auto zeros = [&] { return torch::zeros({2*n,tmax}, device); };
    Batch b{torch::empty({2*n,tmax,OBS_SIZE}, device),
        torch::empty({2*n,tmax,2}, torch::TensorOptions().dtype(torch::kLong).device(device)),
        zeros(),zeros(),zeros(),zeros(),zeros()};
    std::vector<Metrics> timings(buffers.size());
    std::vector<std::exception_ptr> errors(buffers.size());
#ifdef DRIVE_FUSED_CUDA
    if (device.is_cuda()) c10::cuda::getCurrentCUDAStream().synchronize();
#endif
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (size_t i=0; i<buffers.size(); i++) {
        try {
#ifdef DRIVE_FUSED_CUDA
            std::optional<c10::cuda::CUDAStreamGuard> guard;
            if (device.is_cuda()) guard.emplace(c10::cuda::getStreamFromPool());
#endif
            int rows = 2*buffers[i]->cars;
            auto part = [&](Tensor x) { return x.narrow(0,i*rows,rows); };
            Batch slice{part(b.obs),part(b.act),part(b.logp),part(b.value),
                        part(b.reward),part(b.done),part(b.mask)};
            rollout(policy,*buffers[i],slice,tmax,device,gamma,timings[i]);
            timings[i]["vec/active_threads"] = omp_get_num_threads();
#ifdef DRIVE_FUSED_CUDA
            if (guard) guard->current_stream().synchronize();
#endif
        } catch (...) {
            errors[i] = std::current_exception();
        }
    }
    for (auto &err : errors) if (err) std::rethrow_exception(err);
    for (auto &timing : timings)
        for (auto &[key,value] : timing) stats[key] += value/timings.size();
    stats["performance/eval"] = elapsed(start);
    return b;
}

Tensor advantages(const Batch &b, Tensor ratio, double gamma, double lambda) {
    auto adv = torch::zeros_like(b.value);
    for (int t = b.value.size(1)-2; t >= 0; t--) {
        auto next = 1-b.done.select(1,t+1);
        auto delta = b.reward.select(1,t+1)+gamma*next*b.value.select(1,t+1)-b.value.select(1,t);
        adv.select(1,t).copy_(ratio.select(1,t).clamp_max(1)*(delta+gamma*lambda*next*adv.select(1,t+1)));
    }
    return adv;
}

double update(DrivePolicy &p, torch::optim::Adam &adam, Batch &b, Dict *cfg, double entropy_weight, Metrics &stats, std::ostream &row, int epoch) {
    auto start = Clock::now();
    Tensor last_adv;
    auto ratio = torch::ones_like(b.value);
    int rows = b.value.size(0), horizon = b.value.size(1);
    int mb = std::min(rows,(int)dict_get(cfg,"minibatch_size")/horizon);
    TORCH_CHECK(mb > 0,"minibatch_size must cover a full horizon");
    double abs_mean = 0;
    double clip = dict_get(cfg,"clip_coef"), vf_clip = dict_get(cfg,"vf_clip_coef");
    for (int it = 0; it < rows/mb; it++) {
        auto stage = Clock::now();
        auto adv = advantages(b,ratio,dict_get(cfg,"gamma"),dict_get(cfg,"gae_lambda"));
        if (!it) abs_mean = adv.masked_select(b.mask.to(torch::kBool)).abs().mean().item<double>();
        last_adv = adv;
        if (!it && epoch%50 == 0) {
            auto vals = adv.masked_select(b.mask.to(torch::kBool)).detach().flatten();
            if (vals.numel()>20000) vals = vals.slice(0,0,vals.numel(),(vals.numel()+19999)/20000);
            if (vals.numel()) {
                auto [counts,edges] = torch::histogram(vals.cpu(),64);
                row << ",\"losses/adv_distribution\":{\"_type\":\"histogram\",\"bins\":[";
                for (int j=0;j<65;j++) row << (j?",":"") << edges[j].item<float>();
                row << "],\"values\":[";
                for (int j=0;j<64;j++) row << (j?",":"") << counts[j].item<int>();
                row << "]}";
            }
        }
        stats["performance/train_misc"] += elapsed(stage);
        stage = Clock::now();
        auto weights = adv.abs().sum(1).pow(dict_get(cfg,"prio_alpha"))+1e-6;
        auto idx = weights.multinomial(mb,false);
        auto mask = b.mask.index_select(0,idx);
        auto selected = adv.index_select(0,idx);
        auto valid = selected.masked_select(mask.to(torch::kBool));
        if (!valid.numel()) continue;
        auto normalized = (selected-valid.mean())/(valid.numel()>1 ? valid.std()+1e-8 : torch::ones_like(valid));
        double count = mask.sum().item<double>();
        stats["performance/train_copy"] += elapsed(stage);
        adam.zero_grad();
        int offset = 0;
        // Accumulate one optimizer minibatch while bounding encoder activation memory.
        for (auto ids : idx.split(b.obs.is_cuda() ? mb : std::max(1,512/horizon))) {
            stage = Clock::now();
            auto [logits,v,state] = p.forward(b.obs.index_select(0,ids));
            auto d = decide(logits,b.act.index_select(0,ids));
            stats["performance/train_forward"] += elapsed(stage);
            stage = Clock::now();
            auto logratio = d.logp-b.logp.index_select(0,ids);
            auto r = logratio.exp();
            auto a = normalized.narrow(0,offset,ids.size(0));
            auto m = mask.narrow(0,offset,ids.size(0));
            auto old = b.value.index_select(0,ids);
            auto target = old+selected.narrow(0,offset,ids.size(0));
            auto pg = torch::maximum(-a*r,-a*r.clamp(1-clip,1+clip));
            auto clipped = old+(v-old).clamp(-vf_clip,vf_clip);
            auto vf = torch::maximum((v-target).square(),(clipped-target).square());
            auto loss = pg+0.5*dict_get(cfg,"vf_coef")*vf-entropy_weight*d.entropy;
            {
                torch::NoGradGuard guard;
                auto diagnostics = torch::stack({pg, vf*0.5, d.entropy, -logratio,
                    r-1-logratio, ((r-1).abs()>clip).to(r.dtype()), r});
                auto sums = (diagnostics*m).flatten(1).sum(1).cpu().contiguous();
                const char *keys[] = {"policy_loss","value_loss","entropy","old_approx_kl",
                    "approx_kl","clipfrac","importance"};
                for (int k=0;k<7;k++) stats[std::string("losses/")+keys[k]] +=
                    sums.data_ptr<float>()[k]/(count*(rows/mb));
            }
            stats["performance/train_misc"] += elapsed(stage);
            stage = Clock::now();
            ((loss*m).sum()/count).backward();
            stats["performance/learn"] += elapsed(stage);
            ratio.index_copy_(0,ids,(r*m).detach());
            b.value.index_copy_(0,ids,v.detach());
            offset += ids.size(0);
        }
        stage = Clock::now();
        nn::utils::clip_grad_norm_(p.parameters(),dict_get(cfg,"max_grad_norm"));
        adam.step();
        stats["performance/learn"] += elapsed(stage);
    }
    double var = (last_adv+b.value).var().item<double>();
    if (var>0) stats["losses/explained_variance"] = 1-last_adv.var().item<double>()/var;
    stats["losses/reg_loss"] = 0;
    stats["performance/train"] = elapsed(start);
    return abs_mean;
}

Log evaluate(DrivePolicy &p, Dict *cfg, torch::Device device, const std::string &video = {}) {
    torch::NoGradGuard guard;
    Dict eval{};
    dict_copy(&eval,cfg);
    int frames = video.empty() ? 300 : 500;
    dict_set(&eval,"episode_length",frames);
    dict_set(&eval,"async_resets",0);
    dict_set(&eval,"goal_radius",5);
    dict_set(&eval,"goal_distance_min",20);
    dict_set(&eval,"goal_distance_max",50);
    Fleet f(&eval,4,128,true);
    int scene = video.empty() ? 0 : rand()%f.count;
    for (int i=0; i<frames; i++) {
        if (!video.empty() && !f.terminals.narrow(0,scene*128,128).all().item<bool>())
            drive_record_frame(&f.scenes[scene],video.c_str());
        auto [logits,value,state] = p.forward(f.obs.to(device).unsqueeze(1),f.state);
        f.state = state;
        f.step(decide(logits).action.squeeze(1));
        if (f.truncated.all().item<bool>()) break;
    }
    Log log{};
    f.collect(log);
    dict_clear(&eval);
    return log;
}

int main(int argc, char **argv) {
    if (argc>=3 && std::string(argv[1])=="sweep") {
        argv[1] = argv[0];
        argv[0] = (char *)"build/drive_sweep";
        execv(argv[0],argv);
        perror("starting native Protein sweep");
        return 1;
    }
    if (argc==4 && std::string(argv[1])=="render") {
        Ini ini{};
        puf_ini_load_env(&ini,"drive",0,nullptr);
        torch::Device device = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;
        torch::serialize::InputArchive archive;
        archive.load_from(argv[2],device);
        torch::Tensor layers;
        DrivePolicy policy(archive.try_read("num_layers",layers,true) ? layers.item<int64_t>() : 1);
        policy.to(device);
        policy.load(archive);
        policy.eval();
        evaluate(policy,puf_ini_section(&ini,"env",0),device,argv[3]);
        puf_ini_free(&ini);
        return std::filesystem::file_size(argv[3]) ? 0 : 1;
    }
    if (argc<2 || std::string(argv[1])!="train") {
        std::cerr << "Usage: puffer train [--section.key=value ...] | puffer render CHECKPOINT OUTPUT.mp4\n";
        return 2;
    }
    if (getenv("DRIVE_SWEEP_WANDB")) {
        unsetenv("DRIVE_SWEEP_WANDB");
        std::vector<char *> cmd{(char *)"bash",(char *)"scripts/drive_wandb.sh"};
        cmd.insert(cmd.end(),argv,argv+argc);
        cmd.push_back((char *)"--wandb-group");
        cmd.push_back((char *)"drive_port_curriculum");
        cmd.push_back((char *)"--wandb-run-name");
        std::string name = "curriculum";
        for (int i=2;i<argc;i++) {
            std::string arg(argv[i]);
            if (arg.rfind("--base.run_id=",0)==0) name = arg.substr(14);
        }
        cmd.push_back(name.data());
        cmd.push_back(nullptr);
        execvp(cmd.front(),cmd.data());
        perror("starting sweep trial logger");
        return 1;
    }
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--wandb") {
            std::vector<char *> cmd{(char *)"bash", (char *)"scripts/drive_wandb.sh"};
            cmd.insert(cmd.end(), argv, argv+argc);
            cmd.push_back(nullptr);
            execvp(cmd.front(), cmd.data());
            perror("starting W&B logger");
            return 1;
        }
    }
    // Accept the reference CLI as well as native --section.key=value options.
    std::vector<std::string> overrides;
    for (int i = 2; i < argc; i++) {
        std::string key(argv[i]);
        if (key == "puffer_drive_curriculum") continue;
        if (key.find('=') == std::string::npos && i+1 < argc && argv[i+1][0] != '-')
            key += std::string("=") + argv[++i];
        overrides.push_back(key);
    }
    std::vector<char *> args;
    for (auto &arg : overrides) args.push_back(arg.data());
    Ini ini{};
    puf_ini_load_env(&ini,"drive",0,nullptr);
    if (const char *overlay = getenv("DRIVE_SWEEP_CONFIG")) puf_ini_load_file(&ini,overlay);
    for (size_t i=0;i<args.size();i++) puf_ini_apply_arg(&ini,"base",args[i],i);
    auto *cfg = puf_ini_section(&ini,"train",0);
    auto *env = puf_ini_section(&ini,"env",0);
    torch::Device device(dict_get_str(cfg,"device"));
    int seed = puf_ini_get(&ini,"base","seed");
    int threads = puf_ini_get(&ini,"vec","num_threads");
    TORCH_CHECK(threads>0);
    torch::set_num_threads(1);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    torch::manual_seed(seed);
    srand(seed);
    DrivePolicy policy(puf_ini_get(&ini,"policy","num_layers"));
    policy.to(device);
    double lr = dict_get(cfg,"learning_rate");
    torch::optim::Adam adam(policy.parameters(),torch::optim::AdamOptions(lr));
    long budget = dict_get(cfg,"total_timesteps"), steps = 0;
    int horizon = dict_get(cfg,"horizon"), density = dict_get(env,"spawn_agents");
    int slots = puf_ini_get(&ini,"vec","total_agents");
    int buffers = puf_ini_get(&ini,"vec","num_buffers");
    TORCH_CHECK(buffers>0 && slots%buffers==0 && density>0);
    int per_worker = slots/buffers;
    TORCH_CHECK(horizon>=2 && per_worker>=density && budget>0);
    auto fleet = [&] {
        Buffers result;
        for (int i=0;i<buffers;i++)
            result.emplace_back(std::make_unique<Fleet>(env,per_worker/density,density,false,device.is_cuda()));
        return result;
    };
    auto f = fleet();
    long schedule_epochs = std::max(1L,budget/(2*buffers*f.front()->cars*horizon));
    std::cerr << "Rollout: " << threads << " threads, " << buffers << " buffers" << std::endl;
    std::filesystem::path dir = puf_ini_get_str(&ini,"base","log_dir");
    dir /= std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    std::filesystem::create_directories(dir);
    std::ofstream history(dir/"history.jsonl");
    std::cerr << "Run directory " << dir << std::endl;
    int interval = puf_ini_get(&ini,"base","eval_interval");
    auto start = Clock::now();
    TrainResult result{};
    int bins = puf_ini_get(&ini,"sweep","downsample");
    int result_fd = puf_ini_get(&ini,"base","result_fd");
    TORCH_CHECK(bins>0 && bins<=TRAIN_RESULT_MAX_POINTS);
    int samples[TRAIN_RESULT_MAX_POINTS]{};
    Metrics cumulative_times;
    for (int epoch=0; steps<budget; epoch++) {
        int length = 128+int(128.*steps/budget);
        for (auto &buffer : f) buffer->length(length);
        Metrics stats;
        auto epoch_start = Clock::now();
        auto b = collect_rollout(policy,f,horizon,device,dict_get(cfg,"gamma"),threads,stats);
        steps += b.value.numel();
        double cosine = (1+std::cos(M_PI*epoch/schedule_epochs))/2;
        adam.param_groups()[0].options().set_lr(lr*cosine);

        Log log{};
        for (auto &buffer : f) buffer->collect(log);
        std::ostringstream row;
        row << "{\"agent_steps\":" << steps << ",\"epoch\":" << epoch+1;
        double adv = update(policy,adam,b,cfg,dict_get(cfg,"ent_coef"),stats,row,epoch);
        row
            << ",\"losses/adv_abs_mean\":" << adv << ",\"curriculum/episode_length\":" << length
            << ",\"curriculum/agents_per_map\":" << density;
        stats["environment/perc_transitions_used"] = b.mask.mean().item<double>();
        stats["learning_rate"] = lr*cosine;
        stats["ent_coef"] = dict_get(cfg,"ent_coef");
        stats["uptime"] = elapsed(start);
        stats["vec/num_threads"] = threads;
        stats["vec/num_buffers"] = buffers;
        stats["SPS"] = b.value.numel()/elapsed(epoch_start);
        if (log.n) {
            stats["environment/n"] = log.n;
            stats["environment/score"] = log.score/log.n;
            stats["environment/collision_rate"] = log.collision_rate/log.n;
            stats["environment/offroad_rate"] = log.offroad_rate/log.n;
            stats["environment/episode_length"] = log.episode_length/log.n;
            stats["environment/episode_return"] = log.episode_return/log.n;
            stats["environment/completion_rate"] = log.completion_rate/log.n;
            stats["environment/offroad_per_agent"] = log.offroad_per_agent/log.n;
            stats["environment/collisions_per_agent"] = log.collisions_per_agent/log.n;
            stats["environment/route_progress"] = log.route_progress/log.n;
            stats["environment/displacement_error_avg"] = log.displacement_error_avg/log.n;
            stats["environment/failures_per_mile"] = log.failures_per_mile/log.n;
            stats["metrics/safe_cruising_score"] = log.safe_cruising_score/std::max(1.f,log.cruise_agents);
            stats["metrics/speeding_rate"] = log.speeding_rate/std::max(1.f,log.cruise_agents);
            stats["metrics/free_flow_efficiency"] = log.cruise_agents ? log.free_flow_efficiency/log.cruise_agents : 1;
        }
        if (result_fd && log.n) {
            auto score = stats.at(puf_ini_get_str(&ini,"sweep","metric"));
            int bin = std::min<long>(bins-1,(steps-1)*bins/budget);
            samples[bin]++;
            result.scores[bin] += score;
            result.costs[bin] += stats.at("uptime");
            result.step_points[bin] += steps;
            result.score = score;
        }
        for (auto &[k,v] : stats) {
            if (k.rfind("performance/",0)==0) v = (cumulative_times[k] += v);
            if (std::isfinite(v)) row << ",\"" << k << "\":" << v;
        }
        if (interval>0 && (epoch==0 || (epoch+1)%interval==0 || steps>=budget)) {
            auto video = dir/"media"/"videos"/("self_play_"+std::to_string(steps)+".mp4");
            std::filesystem::create_directories(video.parent_path());
            auto sp = evaluate(policy,env,device,video.string());
            row << ",\"eval/sp_mean_collisions_per_agent\":" << sp.collisions_per_agent/std::max(1.f,sp.n)
                << ",\"eval/sp_mean_did_collide\":" << sp.collision_rate/std::max(1.f,sp.n)
                << ",\"eval/sp_score\":" << sp.score/std::max(1.f,sp.n)
                << ",\"eval/sp_num_agents\":" << sp.n/4;
            if (std::filesystem::exists(video) && std::filesystem::file_size(video)) {
                row << ",\"render/self_play\":{\"_type\":\"video-file\",\"path\":\"media/videos/"
                    << video.filename().string() << "\",\"caption\":\"Self-play epoch " << epoch+1
                    << "\",\"size\":" << std::filesystem::file_size(video) << "}";
            }
            auto e = evaluate(policy,env,device);
            row << ",\"eval/carla_collision_rate\":" << e.collision_rate/std::max(1.f,e.n)
                << ",\"eval/carla_offroad_rate\":" << e.offroad_rate/std::max(1.f,e.n)
                << ",\"eval/carla_safe_cruising_rate\":" << e.safe_cruising_score/std::max(1.f,e.cruise_agents);
        }
        row << "}";
        history << row.str() << std::endl;
        if (getenv("DRIVE_WANDB_STREAM")) std::cout << dir.string() << '\t';
        std::cout << row.str() << std::endl;
        if ((epoch+1)%500==0 || steps>=budget) {
            torch::serialize::OutputArchive archive;
            policy.save(archive);
            archive.write("num_layers",torch::tensor(policy.lstm->options.num_layers()),true);
            archive.save_to((dir/("policy-"+std::to_string(steps)+".pt")).string());
        }
        if (steps<budget && density<176 && density+8<=per_worker && adv<0.05) {
            density += 8;
            f.clear();
            f = fleet();
        }
    }
    if (result_fd) {
        for (int i=0;i<bins;i++) {
            if (!samples[i]) continue;
            int j = result.points++;
            result.scores[j] = result.scores[i]/samples[i];
            result.costs[j] = result.costs[i]/samples[i];
            result.step_points[j] = result.step_points[i]/samples[i];
        }
        TORCH_CHECK(result.points>0,"sweep trial produced no completed training episodes");
        int last = result.points-1;
        result.scores[last] = result.score;
        result.costs[last] = result.cost = elapsed(start);
        result.step_points[last] = result.steps = steps;
        TORCH_CHECK(write(result_fd,&result,sizeof(result))==sizeof(result),"failed to send sweep result");
        close(result_fd);
    }
}
