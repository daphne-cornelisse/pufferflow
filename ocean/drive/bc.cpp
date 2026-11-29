#include "drive.h"
#include <torch/torch.h>
#include <torch/script.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace fs=std::filesystem;
namespace nn=torch::nn;
using torch::Tensor;
int prepare_drive_data(const fs::path&,const fs::path&,bool);

struct Anchor : nn::Module {
    nn::Linear l1{nullptr},l2{nullptr},l3{nullptr},accel{nullptr},steer{nullptr};
    Tensor mean,scale;
    Anchor(Tensor mu,Tensor sigma) {
        mean=register_buffer("mean",mu);
        scale=register_buffer("scale",sigma);
        l1=register_module("l1",nn::Linear(OBS_SIZE,704));
        l2=register_module("l2",nn::Linear(704,704));
        l3=register_module("l3",nn::Linear(704,704));
        accel=register_module("accel",nn::Linear(704,NUM_ACCEL_BINS));
        steer=register_module("steer",nn::Linear(704,NUM_STEER_BINS));
    }
    std::pair<Tensor,Tensor> forward(Tensor x) {
        x=l1((x-mean)/scale).relu();
        x=l2(x).relu();
        x=l3(x).relu();
        return {accel(x),steer(x)};
    }
};

static Tensor map_rows(const fs::path &file,long rows) {
    TORCH_CHECK(rows>0 && fs::file_size(file)==uintmax_t(rows)*(OBS_SIZE+2)*sizeof(float),
                "Invalid dataset size: ",file.string());
    return at::from_file(file.string(),false,rows*(OBS_SIZE+2),torch::kFloat32).view({rows,OBS_SIZE+2});
}

static std::pair<Tensor,Tensor> normalization(Tensor rows) {
    auto sum=torch::zeros({OBS_SIZE},torch::kFloat64), squares=torch::zeros_like(sum);
    for (auto chunk:rows.split(2048)) {
        auto x=chunk.narrow(1,0,OBS_SIZE).to(torch::kFloat64);
        sum+=x.sum(0);
        squares+=(x*x).sum(0);
    }
    auto mu=sum/rows.size(0);
    auto sigma=(squares/rows.size(0)-mu.square()).clamp_min(0).sqrt();
    sigma.masked_fill_(sigma<1e-6,1);
    TORCH_CHECK(mu.isfinite().all().item<bool>() && sigma.isfinite().all().item<bool>(),
                "Nonfinite training observations");
    return {mu.to(torch::kFloat32),sigma.to(torch::kFloat32)};
}

static void export_anchor(Anchor &model,Tensor sample,const fs::path &out) {
    torch::NoGradGuard guard;
    torch::jit::Module module("DriveAnchor");
    for (auto &param:model.named_parameters()) {
        auto name=param.key();
        std::replace(name.begin(),name.end(),'.','_');
        module.register_parameter(name,param.value().detach().cpu(),false);
    }
    module.register_buffer("mean",model.mean.cpu());
    module.register_buffer("scale",model.scale.cpu());
    module.define(R"JIT(
        def forward(self, obs: Tensor) -> Tuple[Tensor, Tensor]:
            x = (obs - self.mean) / self.scale
            x = torch.relu(torch.linear(x, self.l1_weight, self.l1_bias))
            x = torch.relu(torch.linear(x, self.l2_weight, self.l2_bias))
            x = torch.relu(torch.linear(x, self.l3_weight, self.l3_bias))
            return (torch.linear(x, self.accel_weight, self.accel_bias), torch.linear(x, self.steer_weight, self.steer_bias))
    )JIT");
    auto tmp=out.string()+".partial."+std::to_string(getpid());
    try {
        module.eval();
        module.save(tmp);
        auto restored=torch::jit::load(tmp,torch::kCPU);
        auto result=restored.forward({sample}).toTuple();
        auto [a,s]=model.forward(sample.to(model.mean.device()));
        TORCH_CHECK(torch::allclose(result->elements()[0].toTensor(),a.cpu(),1e-4,1e-4) &&
                    torch::allclose(result->elements()[1].toTensor(),s.cpu(),1e-4,1e-4),
                    "Reloaded anchor logits differ");
        fs::rename(tmp,out);
    } catch (...) { fs::remove(tmp); throw; }
}

static int train_anchor(const fs::path &data,const fs::path &out,int epochs,torch::Device device) {
    TORCH_CHECK(epochs>0 && !fs::exists(out),"Specify positive epochs and a new checkpoint path");
    std::ifstream schema(data/"schema.txt");
    std::string version;
    long train_rows,val_rows;
    int features,accel_bins,steer_bins;
    TORCH_CHECK((schema>>version>>features>>accel_bins>>steer_bins>>train_rows>>val_rows)
                && version=="drive_bc_v1" && features==OBS_SIZE && accel_bins==NUM_ACCEL_BINS &&
                steer_bins==NUM_STEER_BINS,"Incompatible BC dataset");
    auto train=map_rows(data/"train.f32",train_rows);
    auto val=map_rows(data/"validation.f32",val_rows);
    if (!out.parent_path().empty()) fs::create_directories(out.parent_path());
    torch::manual_seed(42);
    torch::set_num_threads(4);
    auto [mu,sigma]=normalization(train);
    Anchor model(mu,sigma);
    model.to(device);
    torch::optim::Adam optim(model.parameters(),torch::optim::AdamOptions(0.001));
    double best=std::numeric_limits<double>::infinity();
    for (int epoch=1;epoch<=epochs;epoch++) {
        auto pass=[&](Tensor rows,bool training) {
            torch::AutoGradMode grad(training);
            model.train(training);
            double total=0;
            int64_t count=rows.size(0), correct_a=0, correct_s=0;
            Tensor order;
            if (training) order=torch::randperm(count,torch::kInt64);
            for (int64_t i=0;i<count;i+=1024) {
                int64_t n=std::min<int64_t>(1024,count-i);
                auto batch=(training ? rows.index_select(0,order.narrow(0,i,n)) : rows.narrow(0,i,n)).to(device);
                auto [a,s]=model.forward(batch.narrow(1,0,OBS_SIZE));
                auto labels=batch.narrow(1,OBS_SIZE,2).to(torch::kLong);
                auto y_a=labels.select(1,0),y_s=labels.select(1,1);
                auto loss=nn::functional::cross_entropy(a,y_a)+nn::functional::cross_entropy(s,y_s);
                total+=loss.item<double>()*n;
                if (training) {
                    optim.zero_grad();
                    loss.backward();
                    optim.step();
                } else {
                    correct_a+=(a.argmax(1)==y_a).sum().item<int64_t>();
                    correct_s+=(s.argmax(1)==y_s).sum().item<int64_t>();
                }
            }
            TORCH_CHECK(std::isfinite(total),"Nonfinite BC loss");
            if (!training) std::cout<<" val_accel_accuracy="<<double(correct_a)/count
                                    <<" val_steer_accuracy="<<double(correct_s)/count;
            return total/count;
        };
        double tr=pass(train,true);
        std::cout<<"epoch="<<epoch<<" train_nll="<<tr;
        double va=pass(val,false);
        std::cout<<" val_nll="<<va<<std::endl;
        if (va<best) {
            export_anchor(model,val.narrow(0,0,std::min<int64_t>(16,val_rows)).narrow(1,0,OBS_SIZE),out);
            best=va;
        }
    }
    return 0;
}

int drive_bc_command(int argc,char **argv) {
    try {
        std::string command=argv[1];
        if (command=="bc-train" && argc>=4 && argc<=6) {
            int epochs=argc>=5 ? std::stoi(argv[4]) : 10;
            torch::Device device(argc==6 ? argv[5] : (torch::cuda::is_available()?"cuda":"cpu"));
            return train_anchor(argv[2],argv[3],epochs,device);
        }
        if (argc==4 && (command=="ade" || command=="bc-prepare"))
            return prepare_drive_data(argv[2],argv[3],command=="bc-prepare");
        std::cerr<<"Usage: puffer ade|bc-prepare MAP_DIRECTORY NEW_OUTPUT_DIRECTORY\n"
                 <<"       puffer bc-train DATASET NEW_ANCHOR.pt [EPOCHS] [cpu|cuda]\n";
    } catch (const std::exception &e) { std::cerr<<e.what()<<'\n'; }
    return 1;
}
