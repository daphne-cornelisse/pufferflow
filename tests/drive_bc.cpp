// Compile and run from the repository root. Link bc_data.cpp and the Drive
// simulator object, as in the native Drive build.
#include <array>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>
#include "../ocean/drive/dimensions.h"

namespace fs=std::filesystem;
int prepare_drive_data(const fs::path&,const fs::path&,bool);

template<class T> static void put(std::ostream &s,T value) {
    s.write(reinterpret_cast<const char*>(&value),sizeof(value));
}

static void scene(fs::path path,const char *id) {
    std::ofstream out(path,std::ios::binary);
    out.write(id,16);
    for (int x:{0,0,2,1}) put(out,x);  // SDC, predictions, objects, roads
    for (int actor=0;actor<2;actor++) {
        constexpr int frames=16;
        for (int x:{0,1,actor,frames}) put(out,x);
        float pos=0;
        for (int t=0;t<frames;t++) {
            put(out,actor ? 2.f : pos);
            pos+=(5.f+0.005f*(t+1))*0.1f;
        }
        for (int field=1;field<13;field++) for (int t=0;t<frames;t++) {
            if (field==7) put(out,int(t!=7));
            else if (field==3 && !actor) put(out,5.f+0.005f*t);
            else put(out,0.f);
        }
        for (float v:{2.f,4.f,1.f,20.f,0.f,0.f}) put(out,v);
        put(out,0);
    }
    for (int x:{0,4,2,2}) put(out,x);
    for (float v:{-10.f,40.f,-10.f,10.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}) put(out,v);
    put(out,0);
}

int main() {
    char pattern[]="/tmp/drive-bc-test-XXXXXX";
    fs::path root=mkdtemp(pattern), maps=root/"maps", output=root/"dataset";
    fs::create_directory(maps);
    scene(maps/"map_0.bin","0000000000000000");
    scene(maps/"map_1.bin","0000000000000001");
    prepare_drive_data(maps,output,true);
    // One held-out and one training scene. A parked actor and both transitions
    // adjacent to the missing frame must contribute no labels or ADE.
    constexpr int width=DRIVE_MAX_OBS(EGO_FEATURES);
    for (auto split:{"train.f32","validation.f32"}) {
        assert(fs::file_size(output/split)==13*(width+2)*sizeof(float));
        std::ifstream in(output/split,std::ios::binary);
        std::vector<float> row(width+2);
        for (int t=0;t<15;t++) {
            if (t==6 || t==7) continue;
            in.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(float));
            assert(std::abs(row[6]-(5.f+0.005f*t)/100)<1e-6);
            assert(row[width]==128 && row[width+1]==128);
        }
    }
    std::ifstream csv(output/"ade.csv");
    std::string line;
    std::getline(csv,line);
    for (int scene=0;scene<2;scene++) {
        std::getline(csv,line);
        auto first=line.find(",0,13,");
        assert(first!=std::string::npos);
        auto comma=line.find(',',first+6);
        assert(std::stod(line.substr(line.rfind(',')+1))==0);
        double continuous=std::stod(line.substr(first+6));
        double discrete=std::stod(line.substr(comma+1));
        // True acceleration 0.05 rounds to coast. Error at step k is
        // 0.05 * dt^2 * k*(k+1)/2 in both independent replay intervals.
        double expected=0.0005*(56+84)/13;
        assert(continuous<1e-5 && std::abs(discrete-expected)<1e-5);
    }
    assert(!std::getline(csv,line));
    fs::remove_all(root);
}
