#include "kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t kCaseMagic = 0x4A564331u;

struct CaseHeader {
    uint32_t magic;
    uint32_t positions;
    uint32_t logits;
    uint32_t param_count;
    uint32_t mem_count;
    uint32_t has_outputs;
    jaide_config config;
    double lr;
    double weight_decay;
    uint64_t seed;
};

bool read_exact(FILE *file, void *data, size_t bytes) { return fread(data, 1, bytes, file) == bytes; }
bool write_exact(FILE *file, const void *data, size_t bytes) { return fwrite(data, 1, bytes, file) == bytes; }

void fill_random(float *values, size_t count, uint64_t seed, float scale) {
    uint64_t state = seed | 1u;
    for (size_t i = 0; i < count; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const float unit = (float)((state >> 11) & ((1u << 24) - 1u)) / (float)(1u << 24);
        values[i] = (unit * 2.0f - 1.0f) * scale;
    }
}

void fill_index(uint32_t *values, size_t count, uint64_t seed) {
    uint64_t state = seed | 1u;
    for (size_t i = 0; i < count; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        values[i] = (uint32_t)(state >> 32);
    }
}

void build_derived(uint32_t *perm, uint32_t *perm_inv, uint32_t *src_s, uint32_t *src_t, const jaide_config &c) {
    const uint32_t d = c.dim;
    const uint32_t h = d / 2;
    for (uint32_t layer = 0; layer < c.layers; ++layer) {
        uint64_t state = ((uint64_t)layer * 2654435761u) | 1u;
        uint32_t *p = perm + (size_t)layer * d;
        for (uint32_t i = 0; i < d; ++i) p[i] = i;
        for (uint32_t i = d; i > 1; --i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            const uint32_t j = (uint32_t)(state % i);
            const uint32_t tmp = p[i - 1];
            p[i - 1] = p[j];
            p[j] = tmp;
        }
        for (uint32_t i = 0; i < d; ++i) perm_inv[(size_t)layer * d + p[i]] = i;
        uint32_t *s = src_s + (size_t)layer * h;
        uint32_t *t = src_t + (size_t)layer * h;
        for (uint32_t i = 0; i < h; ++i) {
            s[i] = i;
            t[i] = i;
        }
        state = ((uint64_t)layer * 40503u) | 1u;
        for (uint32_t i = h; i > 1; --i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            const uint32_t j = (uint32_t)(state % i);
            const uint32_t tmp = s[i - 1];
            s[i - 1] = s[j];
            s[j] = tmp;
        }
        for (uint32_t i = h; i > 1; --i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            const uint32_t j = (uint32_t)(state % i);
            const uint32_t tmp = t[i - 1];
            t[i - 1] = t[j];
            t[j] = tmp;
        }
    }
}

int run_bench(uint32_t positions, uint32_t steps) {
    jaide_config c;
    std::memset(&c, 0, sizeof(c));
    c.vocab = 32768;
    c.dim = 8192;
    c.layers = 22;
    c.banks = 448;
    c.knots = 8;
    c.latent = 256;
    c.slots = 8;
    c.dist_buckets = 16;
    c.roles = 8;
    c.window = 512;
    c.s_lo = -4.0f;
    c.s_hi = 4.0f;
    c.t_lo = -16.0f;
    c.t_hi = 16.0f;
    c.mid_weight = 0.05f;
    c.vol_weight = 0.01f;
    c.assistant_weight = 1.0f;
    c.context_weight = 0.35f;
    void *engine = nullptr;
    if (jaide_cuda_create(&c, 1234, 1, positions, &engine) != 0) {
        std::printf("create failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    const uint64_t params = jaide_cuda_param_count(&c);
    std::vector<float> host_params(params);
    fill_random(host_params.data(), params, 99, 0.02f);
    if (jaide_cuda_set_params(engine, host_params.data(), params) != 0) {
        std::printf("upload failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    const uint32_t d = c.dim;
    const uint32_t h = d / 2;
    std::vector<uint32_t> perm((size_t)c.layers * d);
    std::vector<uint32_t> perm_inv((size_t)c.layers * d);
    std::vector<uint32_t> src_s((size_t)c.layers * h);
    std::vector<uint32_t> src_t((size_t)c.layers * h);
    build_derived(perm.data(), perm_inv.data(), src_s.data(), src_t.data(), c);
    if (jaide_cuda_set_index(engine, perm.data(), perm_inv.data(), src_s.data(), src_t.data()) != 0) {
        std::printf("index failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    if (jaide_cuda_set_optimizer(engine, 0.98f, 0.9f, 1e-4f, 0.05f, 1.0f) != 0) return 1;
    std::vector<jaide_meta> meta(positions);
    std::vector<uint32_t> mem_index((size_t)positions * c.slots);
    std::vector<float> mem_value((size_t)positions * c.slots, 0.0f);
    fill_random(mem_value.data(), mem_value.size(), 7, 1.0f);
    fill_index(mem_index.data(), mem_index.size(), 11);
    for (uint32_t i = 0; i < mem_index.size(); ++i) mem_index[i] %= c.latent;
    for (uint32_t p = 0; p < positions; ++p) {
        meta[p].token = (uint32_t)((p * 2654435761u) % c.vocab);
        meta[p].target = (meta[p].token + 1) % c.vocab;
        meta[p].role = p % c.roles;
        meta[p].bank = p % c.banks;
        meta[p].dist = p % c.dist_buckets;
        meta[p].weight = 1.0f;
    }
    if (jaide_cuda_set_batch(engine, meta.data(), mem_index.data(), mem_value.data(), c.slots, positions) != 0) {
        std::printf("batch failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    jaide_step_stats stats;
    std::memset(&stats, 0, sizeof(stats));
    if (jaide_cuda_step(engine, 1e-4f, 0.01f, &stats) != 0) {
        std::printf("warmup step failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    cudaDeviceSynchronize();
    const float nll_before = stats.nll;
    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (uint32_t step = 0; step < steps; ++step) {
        if (jaide_cuda_step(engine, 1e-4f, 0.01f, &stats) != 0) {
            std::printf("step failed: %s\n", jaide_cuda_last_error());
            return 1;
        }
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    const double seconds = (double)milliseconds / 1000.0;
    const double tokens = (double)positions * (double)steps;
    const double rate = tokens / seconds;
    const double flops_per_token = 1.173e8;
    const double achieved = rate * flops_per_token;
    std::printf("positions %u steps %u params %llu\n", positions, steps, (unsigned long long)params);
    std::printf("step time %.3f ms tokens per second %.0f achieved TFLOP %.1f\n", seconds * 1000.0 / (double)steps,
                rate, achieved / 1e12);
    float phases[JAIDE_PHASE_COUNT];
    for (int i = 0; i < JAIDE_PHASE_COUNT; ++i) phases[i] = 0.0f;
    if (jaide_cuda_phase_times(engine, phases, JAIDE_PHASE_COUNT) == 0) {
        const double step_ms = seconds * 1000.0 / (double)steps;
        std::printf("phase ms per step assemble %.2f stack %.2f gemm %.2f head %.2f backward %.2f reduce %.2f sfd %.2f\n",
                    phases[JAIDE_PHASE_ASSEMBLE] / (double)steps, phases[JAIDE_PHASE_STACK] / (double)steps,
                    phases[JAIDE_PHASE_GEMM] / (double)steps, phases[JAIDE_PHASE_HEAD] / (double)steps,
                    phases[JAIDE_PHASE_BACKWARD] / (double)steps, phases[JAIDE_PHASE_REDUCE] / (double)steps,
                    phases[JAIDE_PHASE_SFD] / (double)steps);
        std::printf("phase share assemble %.1f%% stack %.1f%% gemm %.1f%% head %.1f%% backward %.1f%% reduce %.1f%% sfd %.1f%%\n",
                    100.0 * phases[JAIDE_PHASE_ASSEMBLE] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_STACK] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_GEMM] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_HEAD] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_BACKWARD] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_REDUCE] / (double)steps / step_ms,
                    100.0 * phases[JAIDE_PHASE_SFD] / (double)steps / step_ms);
    }
    const float nll_after = stats.nll;
    float bad = 0.0f;
    if (jaide_cuda_check_finite(engine, &bad) != 0) {
        std::printf("finite check failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    std::printf("nll %.4f grad_norm %.4f nonfinite %g\n", stats.nll, stats.grad_norm, bad);
    std::printf("learning %s nll_before %.4f nll_after %.4f\n", nll_after < nll_before ? "down" : "flat", nll_before,
                nll_after);
    jaide_cuda_destroy(engine);
    return 0;
}

int run_verify(const char *case_path, const char *out_path) {
    FILE *file = fopen(case_path, "rb");
    if (file == nullptr) {
        std::printf("cannot open %s\n", case_path);
        return 1;
    }
    CaseHeader header;
    std::memset(&header, 0, sizeof(header));
    if (!read_exact(file, &header, sizeof(header)) || header.magic != kCaseMagic) {
        std::printf("bad case header\n");
        fclose(file);
        return 1;
    }
    const jaide_config &c = header.config;
    std::vector<float> params(header.param_count);
    std::vector<jaide_meta> meta(header.positions);
    std::vector<uint32_t> mem_index((size_t)header.positions * header.mem_count);
    std::vector<float> mem_value((size_t)header.positions * header.mem_count);
    const uint32_t d = c.dim;
    const uint32_t h = d / 2;
    std::vector<uint32_t> perm((size_t)c.layers * d);
    std::vector<uint32_t> perm_inv((size_t)c.layers * d);
    std::vector<uint32_t> src_s((size_t)c.layers * h);
    std::vector<uint32_t> src_t((size_t)c.layers * h);
    bool ok = read_exact(file, params.data(), params.size() * sizeof(float)) &&
              read_exact(file, meta.data(), meta.size() * sizeof(jaide_meta)) &&
              read_exact(file, mem_index.data(), mem_index.size() * sizeof(uint32_t)) &&
              read_exact(file, mem_value.data(), mem_value.size() * sizeof(float)) &&
              read_exact(file, perm.data(), perm.size() * sizeof(uint32_t)) &&
              read_exact(file, perm_inv.data(), perm_inv.size() * sizeof(uint32_t)) &&
              read_exact(file, src_s.data(), src_s.size() * sizeof(uint32_t)) &&
              read_exact(file, src_t.data(), src_t.size() * sizeof(uint32_t));
    fclose(file);
    if (!ok) {
        std::printf("truncated case file\n");
        return 1;
    }
    void *engine = nullptr;
    if (jaide_cuda_create(&c, header.seed, 0, header.positions, &engine) != 0) {
        std::printf("create failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    if (jaide_cuda_set_params(engine, params.data(), params.size()) != 0 ||
        jaide_cuda_set_index(engine, perm.data(), perm_inv.data(), src_s.data(), src_t.data()) != 0 ||
        jaide_cuda_set_optimizer(engine, 0.98f, 0.9f, 1e-4f, 0.05f, 1.0f) != 0 ||
        jaide_cuda_set_batch(engine, meta.data(), mem_index.data(), mem_value.data(), header.mem_count, header.positions) != 0) {
        std::printf("setup failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    std::vector<float> gpu_logits((size_t)header.positions * header.logits);
    if (jaide_cuda_forward(engine, gpu_logits.data(), header.logits, header.logits, nullptr, 0) != 0) {
        std::printf("forward failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    jaide_step_stats stats;
    std::memset(&stats, 0, sizeof(stats));
    if (jaide_cuda_step(engine, (float)header.lr, (float)header.weight_decay, &stats) != 0) {
        std::printf("step failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    if (jaide_cuda_get_params(engine, params.data(), params.size()) != 0) {
        std::printf("download failed: %s\n", jaide_cuda_last_error());
        return 1;
    }
    FILE *out = fopen(out_path, "wb");
    if (out == nullptr) {
        std::printf("cannot open %s\n", out_path);
        return 1;
    }
    header.has_outputs = 1;
    const bool wrote = write_exact(out, &header, sizeof(header)) &&
                       write_exact(out, gpu_logits.data(), gpu_logits.size() * sizeof(float)) &&
                       write_exact(out, &stats.grad_norm, sizeof(float)) &&
                       write_exact(out, &stats.nll, sizeof(float)) &&
                       write_exact(out, params.data(), params.size() * sizeof(float));
    fclose(out);
    if (!wrote) {
        std::printf("write failed\n");
        return 1;
    }
    std::printf("gpu verify written %s positions %u logits %u grad_norm %.6f\n", out_path, header.positions,
                header.logits, stats.grad_norm);
    jaide_cuda_destroy(engine);
    return 0;
}

}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::printf("usage: jaide-unified-cuda bench [positions] [steps]\n");
        std::printf("       jaide-unified-cuda verify <case> <out>\n");
        return 1;
    }
    if (std::strcmp(argv[1], "bench") == 0) {
        const uint32_t positions = argc > 2 ? (uint32_t)std::atoi(argv[2]) : 2048;
        const uint32_t steps = argc > 3 ? (uint32_t)std::atoi(argv[3]) : 20;
        return run_bench(positions, steps);
    }
    if (std::strcmp(argv[1], "verify") == 0) {
        if (argc < 4) {
            std::printf("verify needs <case> <out>\n");
            return 1;
        }
        return run_verify(argv[2], argv[3]);
    }
    std::printf("unknown mode %s\n", argv[1]);
    return 1;
}
