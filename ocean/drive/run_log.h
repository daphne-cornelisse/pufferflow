#pragma once

#include "ini.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using Metrics = std::map<std::string, double>;

// Keep only the bin totals and most recent observation of each scalar.
// Sparse episode and evaluation metrics contribute only when observed.
struct DriveRunLog {
    struct Series {
        std::vector<double> sums;
        std::vector<int> counts;
        double latest;
    };

    Ini& config;
    int points;
    std::filesystem::path dir, ini_path, checkpoints;
    std::map<std::string, Series> series;

    DriveRunLog(Ini& ini, int bins) : config(ini), points(bins) {
        std::string id = puf_ini_get_str(&ini, "base", "run_id");
        const char* wandb_id = getenv("DRIVE_WANDB_RUN_ID");
        if (wandb_id)
            dict_set_str(puf_ini_section(&ini, "base", 0), "wandb_run_id", wandb_id);
        if (id.empty() || id == "None") {
            id = wandb_id ? wandb_id : std::to_string(std::chrono::system_clock::now()
                    .time_since_epoch().count()) + "_" + std::to_string(getpid());
            puf_ini_put(&ini, "base.run_id", id.c_str());
        }
        if (id == "." || id == ".." || std::filesystem::path(id).filename() != id)
            throw std::runtime_error("base.run_id must be a single filename");
        auto env = puf_ini_get_str(&ini, "base", "env_name");
        auto root = std::filesystem::path(puf_ini_get_str(&ini, "base", "log_dir")) / env;
        dir = root / id;
        ini_path = root / (id + ".ini");
        checkpoints = std::filesystem::path(puf_ini_get_str(&ini, "base", "checkpoint_dir")) / env / id;
        std::filesystem::create_directories(root);
        if (std::filesystem::exists(ini_path) || !std::filesystem::create_directory(dir))
            throw std::runtime_error("Run ID already exists: " + dir.string());
        std::filesystem::create_directories(checkpoints);
        save(0);
    }

    void record(const Metrics& metrics, long epoch, long epochs) {
        int bin = (epoch - 1) * (points - 1) / epochs;
        for (const auto& [key, value] : metrics) {
            if (!std::isfinite(value)) continue;
            auto& curve = series[key];
            curve.sums.resize(points);
            curve.counts.resize(points);
            curve.sums[bin] += value;
            curve.counts[bin]++;
            curve.latest = value;
        }
        save(epoch * (points - 1) / epochs);
    }

    void save(int completed) const {
        auto tmp = dir / "run.ini.tmp";
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(tmp.c_str(), "w"), fclose);
        if (!file) throw std::runtime_error("Cannot open " + tmp.string());
        auto fp = file.get();
        fprintf(fp, "# PufferLib log v1\n");
        puf_ini_write(fp, &config);
        if (!series.empty()) {
            fprintf(fp, "\n[metrics]\n");
            for (const auto& [key, curve] : series) {
                fprintf(fp, "%s = ", key.c_str());
                double value = std::numeric_limits<double>::quiet_NaN();
                for (int b = 0; b < completed; ++b) {
                    if (curve.counts[b]) value = curve.sums[b] / curve.counts[b];
                    fprintf(fp, "%.17g,", value);
                }
                fprintf(fp, "%.17g\n", curve.latest);
            }
        }
        if (ferror(fp) || fclose(file.release()) != 0)
            throw std::runtime_error("Could not write " + tmp.string());
        std::filesystem::rename(tmp, ini_path);
    }
};
