#pragma once
// Optional run instrumentation for k230_loop_closer (enabled with --viz-dump DIR).
//
// Cost model: everything is buffered in memory and written once at the very end, after all timed stages are over, so
// the measured stages do no file I/O. Counters are clock_gettime() (wall, process CPU) and a few small /proc reads at
// stage boundaries and once per verified candidate. Disabled (Dump::on == false) every hook is a single branch.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

namespace k230viz {

inline double now_ms() {  // wall clock since the first call
    static timespec t0 = [] { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t; }();
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (t.tv_sec - t0.tv_sec) * 1e3 + (t.tv_nsec - t0.tv_nsec) * 1e-6;
}

inline double epoch_ms() {  // CLOCK_REALTIME in ms: shared with k230_sysmon, so both traces can be aligned exactly
    timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

inline double cpu_ms() {  // CPU time of this process (user + system, all threads)
    timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

struct Mem {
    long rss_kb = -1;
    long hwm_kb = -1;
};

inline Mem read_mem() {
    Mem m;
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return m;
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
        if (!std::strncmp(line, "VmRSS:", 6)) std::sscanf(line + 6, "%ld", &m.rss_kb);
        else if (!std::strncmp(line, "VmHWM:", 6)) std::sscanf(line + 6, "%ld", &m.hwm_kb);
    }
    std::fclose(f);
    return m;
}

// Total interrupts of one IRQ line (sum over CPU columns); -1 when the line does not exist.
inline long read_irq_count(int irq) {
    FILE* f = std::fopen("/proc/interrupts", "r");
    if (!f) return -1;
    char line[512];
    long total = -1;
    while (std::fgets(line, sizeof line, f)) {
        int n = -1;
        if (std::sscanf(line, " %d:", &n) != 1 || n != irq) continue;
        const char* p = std::strchr(line, ':') + 1;
        total = 0;
        for (;;) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            total += v;
            p = end;
        }
        break;
    }
    std::fclose(f);
    return total;
}

struct StageSample {
    std::string name;
    double t_start_ms, wall_ms, cpu_ms;
    long rss_kb, hwm_kb, irq_delta;
};

struct ProcSample {
    double t_ms, cpu_ms;
    long rss_kb, hwm_kb;
    const char* tag;
};

enum Outcome {
    kFewOrb = 1, kFewMatches, kFew3D, kPnpFailed, kCheirality, kFewInliers, kGateRejected, kAccepted
};

struct CandTiming {
    int q = 0, t = 0, outcome = 0;
    int n_good = 0, n_corr = 0, n_inl = 0;
    double t_start_ms = 0, orb_ms = 0, match_ms = 0, assoc_ms = 0, pnp_ms = 0, total_ms = 0;
};

struct Corr {  // one ratio-test match of a candidate; has3d == 0 means no 3D point could be attached
    int q, t;
    float qx, qy, tx, ty, X, Y, Z;
    signed char src, inlier, has3d;
};

struct KeyPt {
    int kf;
    float x, y, size, angle, response;
    int octave;
};

struct TriPt {
    int kf, kp;
    float X, Y, Z, u, v;
};

struct FinalLoop {
    int q, t, inliers;
    double d2, similarity, info_trace;
};

struct Dump {
    bool on = false;
    std::string dir;
    int kpu_irq = 85;   // K230: Linux IRQ (the "85:" row of /proc/interrupts, PLIC hwirq 189, name "t0") that counts KPU activity: 54 per ShuffleNetV2 inference

    std::vector<StageSample> stages;
    std::vector<ProcSample> proc;
    std::vector<CandTiming> cands;
    std::vector<Corr> corrs;
    std::vector<KeyPt> keypts;
    std::vector<TriPt> tri_pts;
    std::vector<FinalLoop> final_loops;
    std::vector<std::array<double, 5>> pgo_iters;  // iteration, error, lambda, step norm, accepted
    std::vector<std::array<double, 9>> solve_poses; // live mode, per accepted solve: query kf, kf, tx,ty,tz, qx,qy,qz,qw
    std::vector<float> kpu_times;                  // per keyframe: preprocessing ms, KPU ms, CPU ms
    std::vector<float> similarity, embeddings;
    int sim_n = 0;

    struct Stage {
        std::string name;
        double w0 = 0, c0 = 0;
        long irq0 = -1;
    };

    Stage begin(const std::string& name, bool with_irq = false) const {
        Stage s;
        if (!on) return s;
        s.name = name;
        s.w0 = now_ms();
        s.c0 = cpu_ms();
        s.irq0 = with_irq ? read_irq_count(kpu_irq) : -1;
        return s;
    }

    void end(const Stage& s) {
        if (!on) return;
        Mem m = read_mem();
        long irq = s.irq0 >= 0 ? read_irq_count(kpu_irq) - s.irq0 : -1;
        stages.push_back({s.name, s.w0, now_ms() - s.w0, cpu_ms() - s.c0, m.rss_kb, m.hwm_kb, irq});
        proc.push_back({now_ms(), cpu_ms(), m.rss_kb, m.hwm_kb, "stage_end"});
    }

    // Writes every buffer to dir/viz_*.{csv,f32}. Returns the wall time spent writing (ms).
    double write_all() const;
};

inline double Dump::write_all() const {
    if (!on) return 0.0;
    const double w0 = now_ms();
    auto open = [&](const char* name) { return std::fopen((dir + "/" + name).c_str(), "w"); };

    if (FILE* f = open("viz_stage_timing.csv")) {
        std::fprintf(f, "name,t_start_ms,wall_ms,cpu_ms,rss_kb,hwm_kb,irq_delta\n");
        for (const auto& s : stages)
            std::fprintf(f, "%s,%.3f,%.3f,%.3f,%ld,%ld,%ld\n", s.name.c_str(), s.t_start_ms, s.wall_ms, s.cpu_ms, s.rss_kb, s.hwm_kb, s.irq_delta);
        std::fclose(f);
    }
    if (FILE* f = open("viz_proc_trace.csv")) {
        std::fprintf(f, "t_ms,cpu_ms,rss_kb,hwm_kb,tag\n");
        for (const auto& p : proc) std::fprintf(f, "%.3f,%.3f,%ld,%ld,%s\n", p.t_ms, p.cpu_ms, p.rss_kb, p.hwm_kb, p.tag);
        std::fclose(f);
    }
    if (FILE* f = open("viz_kpu_timing.csv")) {
        std::fprintf(f, "kf_idx,preprocess_ms,kpu_ms,cpu_ms\n");
        for (size_t i = 0; i + 2 < kpu_times.size(); i += 3)
            std::fprintf(f, "%zu,%.3f,%.3f,%.3f\n", i / 3, kpu_times[i], kpu_times[i + 1], kpu_times[i + 2]);
        std::fclose(f);
    }
    if (FILE* f = open("viz_cand_timing.csv")) {
        std::fprintf(f, "query_idx,train_idx,outcome,t_start_ms,orb_ms,match_ms,assoc_ms,pnp_ms,total_ms,n_good,n_corr,n_inl\n");
        for (const auto& c : cands)
            std::fprintf(f, "%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d\n", c.q, c.t, c.outcome, c.t_start_ms, c.orb_ms, c.match_ms,
                         c.assoc_ms, c.pnp_ms, c.total_ms, c.n_good, c.n_corr, c.n_inl);
        std::fclose(f);
    }
    if (FILE* f = open("viz_matches.csv")) {
        std::fprintf(f, "query_idx,train_idx,qx,qy,tx,ty,X,Y,Z,src,inlier,has3d\n");
        for (const auto& m : corrs)
            std::fprintf(f, "%d,%d,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f,%d,%d,%d\n", m.q, m.t, m.qx, m.qy, m.tx, m.ty, m.X, m.Y, m.Z, m.src, m.inlier, m.has3d);
        std::fclose(f);
    }
    if (FILE* f = open("viz_orb_keypoints.csv")) {
        std::fprintf(f, "kf_idx,x,y,size,angle,response,octave\n");
        for (const auto& k : keypts) std::fprintf(f, "%d,%.2f,%.2f,%.2f,%.1f,%.5f,%d\n", k.kf, k.x, k.y, k.size, k.angle, k.response, k.octave);
        std::fclose(f);
    }
    if (FILE* f = open("viz_tri_points.csv")) {
        std::fprintf(f, "kf_idx,kp_idx,X,Y,Z,u,v\n");
        for (const auto& p : tri_pts) std::fprintf(f, "%d,%d,%.4f,%.4f,%.4f,%.2f,%.2f\n", p.kf, p.kp, p.X, p.Y, p.Z, p.u, p.v);
        std::fclose(f);
    }
    if (FILE* f = open("viz_loops_final.csv")) {
        std::fprintf(f, "query_idx,train_idx,inliers,d2,similarity,info_trace\n");
        for (const auto& l : final_loops) std::fprintf(f, "%d,%d,%d,%.4f,%.4f,%.2f\n", l.q, l.t, l.inliers, l.d2, l.similarity, l.info_trace);
        std::fclose(f);
    }
    if (FILE* f = open("viz_solve_poses.csv")) {
        std::fprintf(f, "solve_kf,kf,tx,ty,tz,qx,qy,qz,qw\n");
        for (const auto& p : solve_poses)
            std::fprintf(f, "%.0f,%.0f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f\n", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
        std::fclose(f);
    }
    if (FILE* f = open("viz_pgo_iters.csv")) {
        std::fprintf(f, "iter,error,lambda,step_norm,accepted\n");
        for (const auto& it : pgo_iters) std::fprintf(f, "%.0f,%.6f,%.3e,%.6f,%.0f\n", it[0], it[1], it[2], it[3], it[4]);
        std::fclose(f);
    }
    if (sim_n > 0) {
        if (FILE* f = open("viz_similarity.f32")) {  // int32 N, then N*N float32 (row = query, col = train)
            std::fwrite(&sim_n, sizeof sim_n, 1, f);
            std::fwrite(similarity.data(), sizeof(float), similarity.size(), f);
            std::fclose(f);
        }
        if (FILE* f = open("viz_embeddings.f32")) {  // int32 N, int32 D, then N*D float32
            const int d = static_cast<int>(embeddings.size() / sim_n);
            std::fwrite(&sim_n, sizeof sim_n, 1, f);
            std::fwrite(&d, sizeof d, 1, f);
            std::fwrite(embeddings.data(), sizeof(float), embeddings.size(), f);
            std::fclose(f);
        }
    }
    return now_ms() - w0;
}

}  // namespace k230viz
