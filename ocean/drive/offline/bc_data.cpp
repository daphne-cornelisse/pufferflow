#include "../drive.h"
#include "offline_api.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <map>
#include <set>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace fs=std::filesystem;
using File=std::unique_ptr<FILE,decltype(&fclose)>;
static File output_file(const fs::path &path) {
    File file(fopen(path.c_str(),"wb"),fclose);
    if (!file) throw std::runtime_error("Cannot open "+path.string());
    return file;
}
static void finish(File &file) {
    if (file && fclose(file.release())!=0) throw std::runtime_error("Failed to flush dataset");
}

// Older PufferFlow geometry-only maps also end in .bin. Check the complete
// PufferDrive record layout before handing anything to the simulator loader.
static std::string scene_id(const fs::path &path) {
    std::ifstream in(path,std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    auto integer=[&]() { int32_t n; in.read(reinterpret_cast<char*>(&n),4); return n; };
    auto require=[&](bool ok) { if (!ok) throw std::runtime_error("Invalid trajectory binary: "+path.string()); };
    std::string id(16,' ');
    in.read(id.data(),16);
    while (!id.empty() && id.back()==0) id.pop_back();
    require(!id.empty());
    require(std::all_of(id.begin(),id.end(),[](unsigned char c){return std::isalnum(c) || c=='_' || c=='-';}));
    integer(); // SDC index
    int predicted=integer();
    require(predicted>=0 && predicted<=100000);
    in.seekg(4LL*predicted,std::ios::cur);
    int actors=integer(), roads=integer();
    require(actors>0 && actors<=100000 && roads>0 && roads<=1000000);
    bool geometry=false;
    for (int i=0;i<actors+roads;i++) {
        integer();
        int type=integer();
        integer();
        int count=integer();
        bool actor=i<actors;
        require(count>0 && count<=1000000 && (actor ? type>=1 && type<=3 : type>=4));
        geometry|=!actor && type<=6 && count>=2;
        in.seekg(4LL*count*(actor?13:3)+28,std::ios::cur);
    }
    require(geometry && static_cast<uintmax_t>(in.tellg())==fs::file_size(path));
    return id;
}

static bool validation_scene(const std::string &id) {
    if (std::all_of(id.begin(),id.end(),[](unsigned char c){return std::isxdigit(c);}))
        return std::stoull(id,nullptr,16)%10==0;
    uint64_t hash=14695981039346656037ULL;
    for (unsigned char c:id) hash=(hash^c)*1099511628211ULL;
    return hash%10==0;
}

int prepare_drive_data(const fs::path &maps,const fs::path &out,bool prepare) {
    if (fs::exists(out)) throw std::runtime_error("Output already exists: "+out.string());
    std::vector<fs::path> paths;
    for (auto &entry:fs::directory_iterator(maps)) {
        auto name=entry.path().filename().string();
        if (entry.is_regular_file() && name.rfind("map_",0)==0 && entry.path().extension()==".bin")
            paths.push_back(entry.path());
    }
    std::sort(paths.begin(),paths.end());
    if (paths.empty()) throw std::runtime_error("No map_*.bin trajectory files in "+maps.string());
    auto tmp=fs::path(out.string()+".partial."+std::to_string(getpid()));
    fs::create_directories(out.parent_path().empty()?fs::path("."):out.parent_path());
    if (!fs::create_directory(tmp)) throw std::runtime_error("Temporary output exists");
    try {
        Ini ini{};
        puf_ini_load_env(&ini,"drive",0,nullptr);
        auto env=puf_ini_section(&ini,"env",0);
        float target=dict_get(env,"target_speed"), collision=dict_get(env,"reward_vehicle_collision");
        float offroad=dict_get(env,"reward_offroad_collision"), goal=dict_get(env,"reward_goal");
        puf_ini_free(&ini);
        std::map<std::string,int> recording;
        std::map<int,OfflineStats> per_scene;
        if (fs::exists(maps/"i24.tsv")) {
            std::ifstream index(maps/"i24.tsv");
            std::string id;
            int scene,vehicle;
            std::set<std::pair<int,int>> vehicles;
            while (index>>id>>scene>>vehicle) {
                if (scene<1 || scene>3 || !recording.emplace(id,scene).second ||
                    !vehicles.emplace(scene,vehicle).second) throw std::runtime_error("Invalid I24 index");
            }
            if (!index.eof() || recording.size()!=paths.size()) throw std::runtime_error("Incomplete I24 index");
        }
        auto csv=output_file(tmp/"ade.csv");
        fprintf(csv.get(),"scenario_id,agent_id,steps,continuous_ade_m,discrete_ade_m,log_ade_m\n");
        File train(nullptr,fclose), validation(nullptr,fclose);
        if (prepare) { train=output_file(tmp/"train.f32"); validation=output_file(tmp/"validation.f32"); }
        auto scenes=output_file(tmp/"scenes.csv");
        fprintf(scenes.get(),"scenario_id,map,split,tracks,transitions,examples\n");
        OfflineStats total{};
        long rows[2]={};
        std::set<std::string> seen;
        for (auto &path:paths) {
            auto id=scene_id(path);
            if (!seen.insert(id).second) throw std::runtime_error("Duplicate scenario "+id);
            // Stable across directory order and dataset size.
            int scene=recording.empty()?0:recording.at(id);
            if (!scene && id.rfind("i24",0)==0)
                throw std::runtime_error("Use ocean/drive/offline/drive_i24_maps.py for full tracks and source recording IDs");
            bool held_out=scene ? scene==3 : validation_scene(id);
            OfflineStats stats{};
            if (drive_offline_scene(path.c_str(),csv.get(),held_out?validation.get():train.get(),
                                    scene!=0,target,collision,offroad,goal,&stats)!=0)
                throw std::runtime_error("Failed processing "+path.string());
            if (scene) {
                auto &r=per_scene[scene];
                r.tracks+=stats.tracks;
                r.transitions+=stats.transitions;
                r.log_ade+=stats.log_ade;
                r.continuous_ade+=stats.continuous_ade;
                r.discrete_ade+=stats.discrete_ade;
            }
            rows[held_out]+=stats.examples;
            total.tracks+=stats.tracks;
            total.transitions+=stats.transitions;
            total.continuous_ade+=stats.continuous_ade;
            total.discrete_ade+=stats.discrete_ade;
            fprintf(scenes.get(),"%s,%s,%s,%d,%ld,%ld\n",id.c_str(),path.filename().c_str(),
                    held_out?"validation":"train",stats.tracks,stats.transitions,stats.examples);
        }
        if (!per_scene.empty()) {
            auto table=output_file(tmp/"recordings.csv");
            fprintf(table.get(),"recording,vehicles,steps,log_ade_m,continuous_ade_m,discrete_ade_m\n");
            for (auto &[scene,r]:per_scene) {
                if (!r.tracks) throw std::runtime_error("No eligible vehicles in recording");
                fprintf(table.get(),"%d,%d,%ld,%.9g,%.9g,%.9g\n",scene,r.tracks,r.transitions,
                        r.log_ade/r.tracks,r.continuous_ade/r.tracks,r.discrete_ade/r.tracks);
            }
            finish(table);
        }
        if (!total.tracks) throw std::runtime_error("No eligible vehicle tracks");
        finish(csv); finish(scenes); finish(train); finish(validation);
        std::ofstream summary(tmp/"summary.txt");
        summary.exceptions(std::ios::badbit|std::ios::failbit);
        summary << "scenes " << paths.size() << "\ntracks " << total.tracks
            << "\ntransitions " << total.transitions << "\ncontinuous_ade_m "
            << std::setprecision(9) << total.continuous_ade/total.tracks
            << "\ndiscrete_ade_m " << total.discrete_ade/total.tracks << '\n';
        summary.close();
        if (prepare) {
            if (!rows[0] || !rows[1]) throw std::runtime_error("Need eligible train and validation scenes");
            std::ofstream schema(tmp/"schema.txt");
            schema.exceptions(std::ios::badbit|std::ios::failbit);
            schema<<"drive_bc_v1 "<<OBS_SIZE<<' '<<NUM_ACCEL_BINS<<' '<<NUM_STEER_BINS<<' '<<rows[0]<<' '<<rows[1]<<'\n';
            schema.close();
        }
        fs::rename(tmp,out);
        std::cout<<std::ifstream(out/"summary.txt").rdbuf();
    } catch (...) { fs::remove_all(tmp); throw; }
    return 0;
}
