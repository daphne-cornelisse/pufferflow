#include "policy.h"
#include "learner.h"
#include "offline/frozen_anchor.h"
#include "drive.h"
#include "train_result.h"
#include "run_log.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <omp.h>
#ifdef DRIVE_FUSED_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

struct Fleet {
    int count, cars, scene_capacity;
    std::vector<Env> scenes;
    Tensor obs, actions, rewards, terminals, truncated, dead;
    std::optional<State> state;

    Fleet(Dict *cfg, int slots, int density, bool fixed = false, bool pinned = false)
        : count((slots+density-1)/density), cars(slots), scene_capacity(density), scenes(count),
          obs(torch::zeros({cars, OBS_SIZE}, torch::TensorOptions().pinned_memory(pinned))), actions(torch::zeros({cars, 2})),
          rewards(torch::zeros(cars)), terminals(torch::zeros(cars)),
          truncated(torch::zeros(cars)), dead(torch::zeros(cars)) {
        Dict envcfg{};
        dict_copy(&envcfg,cfg);
        if (fixed) dict_set(&envcfg, "randomize_target_speed", 0);
        for (int m = 0; m < count; m++) {
            dict_set(&envcfg,"spawn_agents",std::min(density,cars-m*density));
            dict_set(&envcfg, "map_id", fixed ? m : rand() % (int)dict_get(cfg, "num_maps"));
            auto &e = scenes[m];
            puf_init(&e, &envcfg);
            for (int i = 0; i < e.num_agents; i++) {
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
                truncated.data_ptr<float>()[m*scene_capacity+i] = drive_truncated(&e,i);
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

struct Batch { Tensor obs, act, logp, value, reward, done, mask, h, c; };
Batch rollout(DrivePolicy &p, Fleet &f, Batch b, int tmax, torch::Device device, bool reset_state, Metrics &stats) {
    auto start = Clock::now();
    torch::NoGradGuard guard;
    if (!f.state || reset_state)
        f.state = State{torch::zeros_like(b.h),torch::zeros_like(b.c)};
    b.h.copy_(std::get<0>(*f.state));
    b.c.copy_(std::get<1>(*f.state));
    for (int t = 0; t < tmax; t++) {
        auto slot = [&](Tensor x) { return x.select(1,t); };
        auto done = (f.truncated+f.terminals).clamp_max(1).to(device);
        slot(b.done).copy_(done);
        auto keep = (1-done).view({1,-1,1});
        f.state = State{std::get<0>(*f.state)*keep,std::get<1>(*f.state)*keep};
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
        slot(b.reward).copy_(f.rewards.clamp(-1,1));
        f.dead = (f.dead+f.terminals).clamp_max(1)*(1-f.truncated);
        stats["performance/eval_misc"] += elapsed(stage);
        stage = Clock::now();
        f.step(actions);
        stats["performance/env"] += elapsed(stage);
    }
    stats["performance/eval"] = elapsed(start);
    return b;
}

using Buffers = std::vector<std::unique_ptr<Fleet>>;

static Batch collect_rollout(DrivePolicy &policy, Buffers &buffers, int tmax,
                             torch::Device device, bool reset_state, int threads, Metrics &stats) {
    auto start = Clock::now();
    int n = buffers.size()*buffers.front()->cars;
    auto zeros = [&] { return torch::zeros({n,tmax}, device); };
    Batch b{torch::empty({n,tmax,OBS_SIZE}, device),
        torch::empty({n,tmax,2}, torch::TensorOptions().dtype(torch::kFloat32).device(device)),
        zeros(),zeros(),zeros(),zeros(),zeros(),
        torch::empty({policy.lstm->options.num_layers(),n,256},device),
        torch::empty({policy.lstm->options.num_layers(),n,256},device)};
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
            int rows = buffers[i]->cars;
            auto part = [&](Tensor x) { return x.narrow(0,i*rows,rows); };
            Batch slice{part(b.obs),part(b.act),part(b.logp),part(b.value),
                        part(b.reward),part(b.done),part(b.mask),
                        b.h.narrow(1,i*rows,rows),b.c.narrow(1,i*rows,rows)};
            rollout(policy,*buffers[i],slice,tmax,device,reset_state,timings[i]);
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

#ifdef DRIVE_FUSED_CUDA
struct NativeLearner {
    std::vector<Tensor> parameters, views;
    Tensor weights;
    std::unique_ptr<DriveLearner,decltype(&drive_learner_destroy)> native{nullptr,drive_learner_destroy};

    NativeLearner(DrivePolicy &policy, float momentum) : parameters(policy.parameters()) {
        torch::NoGradGuard guard;
        std::vector<long> rows, cols;
        std::vector<Tensor> flat;
        for (auto &p : parameters) {
            rows.push_back(p.size(0));
            cols.push_back(p.dim()>1 ? p.numel()/p.size(0) : 0);
            flat.push_back(p.flatten());
        }
        weights = torch::cat(flat);
        long offset=0;
        for (auto &p : parameters) {
            views.push_back(weights.narrow(0,offset,p.numel()).view_as(p));
            offset+=p.numel();
        }
        native.reset(drive_learner_create(rows.data(),cols.data(),rows.size(),momentum));
    }

    void step(float lr,float max_norm) {
        torch::NoGradGuard guard;
        std::vector<Tensor> grads;
        for (auto &p : parameters) grads.push_back(p.grad().reshape(-1));
        auto flat = torch::cat(grads);
        drive_muon_step(native.get(),weights.data_ptr<float>(),flat.data_ptr<float>(),lr,max_norm);
        torch::_foreach_copy_(parameters,views);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
};

double update(DrivePolicy &p, NativeLearner &learner, Batch &b, Dict *cfg,
              float lr, float entropy, FrozenAnchor *anchor, Metrics &stats, std::ostream &row, int epoch) {
    auto start = Clock::now();
    int rows = b.value.size(0), horizon = b.value.size(1);
    int mb = dict_get(cfg,"minibatch_size")/horizon;
    TORCH_CHECK(horizon%4==0 && mb>0 && rows%mb==0 && (int)dict_get(cfg,"minibatch_size")==mb*horizon);
    int batches = dict_get(cfg,"replay_ratio")*rows/mb;
    TORCH_CHECK(batches>0);
    auto losses = torch::zeros({9},b.value.options());
    std::vector<Tensor> diagnostics, targets, residuals, anchor_kls;
    for (int i=0; i<batches; i++) {
        int offset = i*mb%rows;
        auto slice = [&](Tensor x,int dim=0) {
            return x.narrow(dim,offset,mb);
        };
        p.zero_grad();
        auto stage = Clock::now();
        auto done = slice(b.done);
        State initial{slice(b.h,1),slice(b.c,1)};
        stats["performance/train_copy"] += elapsed(stage);
        stage=Clock::now();
        auto [logits,value,next] = p.forward(slice(b.obs),initial,done);
        stats["performance/train_forward"] += elapsed(stage);
        stage=Clock::now();
        auto decoder = torch::cat({logits.detach(),value.detach().unsqueeze(-1)},-1);
        auto old = slice(b.value), reward = slice(b.reward), actions = slice(b.act), old_lp = slice(b.logp);
        auto adv = torch::empty_like(old), ret = torch::empty_like(old);
        auto dl = torch::empty_like(logits), dv = torch::empty_like(old);
        auto ptr = [](Tensor x) { return x.data_ptr<float>(); };
        drive_loss(learner.native.get(),{ptr(decoder),ptr(actions),ptr(old_lp),ptr(old),ptr(reward),
            ptr(done),ptr(adv),ptr(ret),ptr(dl),ptr(dv),ptr(losses),
            (float)dict_get(cfg,"clip_coef"),(float)dict_get(cfg,"vf_clip_coef"),(float)dict_get(cfg,"vf_coef"),
            entropy,(float)dict_get(cfg,"gamma"),(float)dict_get(cfg,"gae_lambda"),
            (float)dict_get(cfg,"vtrace_rho_clip"),(float)dict_get(cfg,"vtrace_c_clip"),
            dict_get(cfg,"vtrace")!=0,mb,horizon});
        diagnostics.push_back(adv.flatten());
        targets.push_back(ret.flatten());
        residuals.push_back((ret-value.detach()).flatten());
        stats["performance/train_misc"] += elapsed(stage);
        stage=Clock::now();
        if (anchor) {
            auto kl=anchor->kl(slice(b.obs),logits,slice(b.mask));
            anchor_kls.push_back(kl.detach());
            torch::autograd::backward({logits,value,kl*anchor->coef},{dl,dv,Tensor()});
        } else {
            torch::autograd::backward({logits,value},{dl,dv});
        }
        learner.step(lr,dict_get(cfg,"max_grad_norm"));
        stats["performance/learn"] += elapsed(stage);
    }
    auto totals = losses.cpu();
    const char *names[] = {"policy_loss","value_loss","entropy","total","old_approx_kl","approx_kl","clipfrac","importance"};
    for (int i=0;i<8;i++) stats[std::string("losses/")+names[i]] = totals[i].item<float>()/batches;
    double variance=torch::cat(targets).var().item<double>();
    if (variance>0) stats["losses/explained_variance"]=1-torch::cat(residuals).var().item<double>()/variance;
    auto vals = torch::cat(diagnostics);
    double abs_mean=vals.abs().mean().item<double>();
    if (epoch%50==0) {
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
    stats["losses/reg_loss"]=0;
    if (anchor) {
        double kl=torch::stack(anchor_kls).mean().item<double>();
        TORCH_CHECK(std::isfinite(kl),"Nonfinite anchor KL");
        stats["losses/anchor_kl"]=kl;
        stats["anchor_coef"]=anchor->coef;
        stats["losses/reg_loss"]=anchor->coef*kl;
        stats["losses/total"]+=stats["losses/reg_loss"];
    }
    stats["performance/train"]=elapsed(start);
    return abs_mean;
}
#endif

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
    Fleet f(&eval,512,128,true);
    int scene = video.empty() ? 0 : rand()%f.count;
    for (int i=0; i<frames; i++) {
        if (!video.empty() && !f.terminals.narrow(0,scene*128,128).all().item<bool>())
            drive_record_frame(&f.scenes[scene],video.c_str());
        if (f.state) {
            auto keep=(1-(f.terminals+f.truncated).clamp_max(1)).to(device).view({1,-1,1});
            f.state=State{std::get<0>(*f.state)*keep,std::get<1>(*f.state)*keep};
        }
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

int drive_bc_command(int argc,char **argv);

int main(int argc, char **argv) {
    if (argc>1 && (std::string(argv[1])=="ade" || std::string(argv[1])=="bc-prepare" ||
                   std::string(argv[1])=="bc-train" || std::string(argv[1])=="bc-continue")) return drive_bc_command(argc,argv);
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
    int bins = puf_ini_get(&ini,"sweep","downsample");
    int result_fd = puf_ini_get(&ini,"base","result_fd");
    TORCH_CHECK(bins>0 && bins<=TRAIN_RESULT_MAX_POINTS);
    DriveRunLog run_log(ini,bins);
    const auto& dir = run_log.dir;
    std::ofstream history(dir/"history.jsonl");
    history.exceptions(std::ios::badbit | std::ios::failbit);
    std::cerr << "Run log " << run_log.ini_path << std::endl;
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
#ifndef DRIVE_FUSED_CUDA
    throw std::runtime_error("The PufferLib 5 learner requires a CUDA build");
#else
    TORCH_CHECK(device.is_cuda(),"The PufferLib 5 learner requires CUDA");
    TORCH_CHECK(std::string(dict_get_str(cfg,"optimizer"))=="muon","Drive uses the native Muon optimizer");
    double anchor_coef=dict_get(cfg,"anchor_coef");
    TORCH_CHECK(std::isfinite(anchor_coef) && anchor_coef>=0,"Invalid anchor coefficient");
    std::optional<FrozenAnchor> anchor;
    if (anchor_coef>0) {
        auto path=dict_get_str(cfg,"anchor_path");
        anchor.emplace(path,anchor_coef,device);
        std::cerr<<"Frozen anchor "<<path<<" coef="<<anchor_coef<<std::endl;
    }
    NativeLearner learner(policy,dict_get(cfg,"momentum"));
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
            result.emplace_back(std::make_unique<Fleet>(env,per_worker,density,false,device.is_cuda()));
        return result;
    };
    auto f = fleet();
    auto *curriculum=puf_ini_section(&ini,"curriculum",0);
    int initial_density=density, max_density=dict_get(curriculum,"agents_per_map_end");
    int increment=dict_get(curriculum,"agents_per_map_step");
    int length_start=dict_get(curriculum,"episode_length_start"), length_end=dict_get(curriculum,"episode_length_end");
    TORCH_CHECK(max_density>=density && increment>0 && length_end>=length_start);
    std::cerr << "Learner: PufferLib 5 Muon, consecutive minibatches" << std::endl;
    std::cerr << "Rollout: " << threads << " threads, " << buffers << " buffers" << std::endl;
    int interval = puf_ini_get(&ini,"base","eval_interval");
    auto start = Clock::now();
    TrainResult result{};
    int samples[TRAIN_RESULT_MAX_POINTS]{};
    Metrics cumulative_times;
    for (int epoch=0; steps<budget; epoch++) {
        int length = length_start+int((length_end-length_start)*double(steps)/budget);
        for (auto &buffer : f) buffer->length(length);
        Metrics stats;
        auto epoch_start = Clock::now();
        auto b = collect_rollout(policy,f,horizon,device,puf_ini_get(&ini,"base","reset_every_horizon"),threads,stats);
        long total_epochs=std::max(1L,budget/(slots*horizon));
        double cosine = (1+std::cos(M_PI*double(epoch)/total_epochs))/2;
        auto schedule = [&](double base,const char *enabled,const char *floor) {
            double minimum=base*dict_get(cfg,floor);
            return dict_get(cfg,enabled) ? minimum+(base-minimum)*cosine : base;
        };
        float current_lr=schedule(lr,"anneal_lr","min_lr_ratio");
        float entropy=schedule(dict_get(cfg,"ent_coef"),"anneal_ent_coef","min_ent_coef_ratio");
        steps += b.value.numel();
        Log log{};
        for (auto &buffer : f) buffer->collect(log);
        std::ostringstream row;
        row << std::setprecision(17) << "{\"agent_steps\":" << steps;
        stats["agent_steps"] = steps;
        stats["epoch"] = epoch+1;
        double adv = update(policy,learner,b,cfg,current_lr,entropy,anchor ? &*anchor : nullptr,stats,row,epoch);
        stats["losses/adv_abs_mean"] = adv;
        stats["curriculum/episode_length"] = length;
        stats["curriculum/agents_per_map"] = density;
        stats["environment/perc_transitions_used"] = 1.0;
        stats["environment/active_agent_fraction"] = b.mask.mean().item<double>();
        stats["learning_rate"] = current_lr;
        stats["ent_coef"] = entropy;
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
        if (interval>0 && (epoch==0 || (epoch+1)%interval==0 || steps>=budget)) {
            auto video = dir/"media"/"videos"/("self_play_"+std::to_string(steps)+".mp4");
            std::filesystem::create_directories(video.parent_path());
            auto sp = evaluate(policy,env,device,video.string());
            stats["eval/sp_mean_collisions_per_agent"] = sp.collisions_per_agent/std::max(1.f,sp.n);
            stats["eval/sp_mean_did_collide"] = sp.collision_rate/std::max(1.f,sp.n);
            stats["eval/sp_score"] = sp.score/std::max(1.f,sp.n);
            stats["eval/sp_num_agents"] = sp.n/4;
            if (std::filesystem::exists(video) && std::filesystem::file_size(video)) {
                row << ",\"render/self_play\":{\"_type\":\"video-file\",\"path\":\"media/videos/"
                    << video.filename().string() << "\",\"caption\":\"Self-play epoch " << epoch+1
                    << "\",\"size\":" << std::filesystem::file_size(video) << "}";
            }
            auto e = evaluate(policy,env,device);
            stats["eval/carla_collision_rate"] = e.collision_rate/std::max(1.f,e.n);
            stats["eval/carla_offroad_rate"] = e.offroad_rate/std::max(1.f,e.n);
            stats["eval/carla_safe_cruising_rate"] = e.safe_cruising_score/std::max(1.f,e.cruise_agents);
        }
        for (auto &[k,v] : stats) {
            if (k.rfind("performance/",0)==0) v = (cumulative_times[k] += v);
            if (k != "agent_steps" && std::isfinite(v)) row << ",\"" << k << "\":" << v;
        }
        row << "}";
        history << row.str() << std::endl;
        run_log.record(stats,epoch+1,1+(budget-1)/b.value.numel());
        if (getenv("DRIVE_WANDB_STREAM")) std::cout << dir.string() << '\t';
        std::cout << row.str() << std::endl;
        if ((epoch+1)%500==0 || steps>=budget) {
            torch::serialize::OutputArchive archive;
            policy.save(archive);
            archive.write("num_layers",torch::tensor(policy.lstm->options.num_layers()),true);
            archive.save_to((run_log.checkpoints/("policy-"+std::to_string(steps)+".pt")).string());
        }
        int stages=(max_density-initial_density+increment-1)/increment+1;
        int desired=std::min(max_density,initial_density+increment*int(steps*stages/budget));
        if (steps<budget && desired>density && desired<=per_worker) {
            density=desired;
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
#endif
}
