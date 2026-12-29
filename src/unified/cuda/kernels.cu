#include "kernels.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

std::string g_error;

void fail(const char *format, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    g_error.assign(buffer);
}

bool check_cuda(cudaError_t status, const char *what) {
    if (status == cudaSuccess) return true;
    fail("%s: %s", what, cudaGetErrorString(status));
    return false;
}

bool check_blas(cublasStatus_t status, const char *what) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    fail("%s: cublas status %d", what, (int)status);
    return false;
}

struct Knot {
    float value;
    float deriv;
    int lo_index;
    float lo_weight;
    bool active;
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

__device__ __forceinline__ float sign_zero(float x) {
    return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
}

__device__ __forceinline__ float huber_delta(float delta, float d) {
    float a = fabsf(d);
    if (a <= delta) return 0.5f * d * d;
    return delta * (a - 0.5f * delta);
}

__device__ __forceinline__ float huber_grad(float delta, float d) {
    if (d > delta) return delta;
    if (d < -delta) return -delta;
    return d;
}

__device__ __forceinline__ Knot knot_eval(const float *tab, int n, float x, float lo, float hi) {
    Knot k;
    k.value = 0.0f;
    k.deriv = 0.0f;
    k.lo_index = 0;
    k.lo_weight = 1.0f;
    k.active = false;
    if (n <= 1) {
        k.value = tab[0];
        return k;
    }
    if (x <= lo) {
        k.value = tab[0];
        return k;
    }
    if (x >= hi) {
        k.value = tab[n - 1];
        k.lo_index = n - 2;
        k.lo_weight = 0.0f;
        return k;
    }
    const float span = hi - lo;
    const float scaled = (x - lo) / span * (float)(n - 1);
    int index = (int)scaled;
    if (index >= n - 1) index = n - 2;
    if (index < 0) index = 0;
    const float fraction = scaled - (float)index;
    const float a = tab[index];
    const float b = tab[index + 1];
    k.value = a + (b - a) * fraction;
    k.deriv = (b - a) * (float)(n - 1) / span;
    k.lo_index = index;
    k.lo_weight = 1.0f - fraction;
    k.active = true;
    return k;
}

__device__ __forceinline__ void tab_add(float *table, int base, Knot k, float value) {
    if (!k.active) return;
    atomicAdd(table + base + k.lo_index, value * k.lo_weight);
    atomicAdd(table + base + k.lo_index + 1, value * (1.0f - k.lo_weight));
}

__device__ void hadamard_block(float *x, int n, int tid, int threads) {
    __syncthreads();
    for (int len = 1; len < n; len <<= 1) {
        for (int i = tid; i < n / 2; i += threads) {
            const int lo = (i / len) * 2 * len + (i % len);
            const float u = x[lo];
            const float v = x[lo + len];
            x[lo] = u + v;
            x[lo + len] = u - v;
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float)n);
    for (int i = tid; i < n; i += threads) x[i] *= scale;
    __syncthreads();
}

struct Engine {
    jaide_config cfg;
    int precision;
    uint32_t positions;
    uint32_t capacity;
    cublasHandle_t blas;
    uint64_t span_off[JAIDE_PARAM_COUNT];
    uint64_t span_len[JAIDE_PARAM_COUNT];
    float *param[JAIDE_PARAM_COUNT];
    float *grad[JAIDE_PARAM_COUNT];
    float *mom[JAIDE_PARAM_COUNT];
    float *fish[JAIDE_PARAM_COUNT];
    uint32_t fish_block[JAIDE_PARAM_COUNT];
    uint32_t fish_count[JAIDE_PARAM_COUNT];
    float *x0;
    float *hbuf;
    float *inv;
    float *xstack;
    float *yfinal;
    float *zvec;
    float *dzvec;
    float *lse;
    float *nll;
    float *gmat;
    float *front0;
    float *endf;
    float *gf;
    float *dx0;
    float *dyvec;
    float *lat;
    float *memdense;
    uint32_t *d_token;
    uint32_t *d_target;
    uint32_t *d_role;
    uint32_t *d_bank;
    uint32_t *d_dist;
    uint32_t *d_perm;
    uint32_t *d_perm_inv;
    uint32_t *d_src_s;
    uint32_t *d_src_t;
    float *logdet;
    uint32_t *d_memidx;
    float *d_memval;
    uint32_t mem_stride;
    float *d_weight;
    float *host_nll;
    float *opt_scratch;
    uint64_t opt_scratch_len;
    uint64_t opt_steps;
    float opt_decay;
    float opt_mom;
    float opt_damp;
    float opt_trust;
    float opt_clip;
    float host_grad_norm;
    float host_logdet;
    cudaEvent_t phase_start[JAIDE_PHASE_COUNT];
    cudaEvent_t phase_end[JAIDE_PHASE_COUNT];
    float phase_ms[JAIDE_PHASE_COUNT];
    int phase_live[JAIDE_PHASE_COUNT];
};

void phase_begin(Engine *e, int id) {
    if (e->phase_start[id] != nullptr) cudaEventRecord(e->phase_start[id]);
    e->phase_live[id] = 1;
}

void phase_end(Engine *e, int id) {
    if (e->phase_end[id] != nullptr) cudaEventRecord(e->phase_end[id]);
}

void phase_flush(Engine *e) {
    for (int i = 0; i < JAIDE_PHASE_COUNT; ++i) {
        if (!e->phase_live[i]) continue;
        if (e->phase_start[i] == nullptr || e->phase_end[i] == nullptr) continue;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e->phase_start[i], e->phase_end[i]) == cudaSuccess) e->phase_ms[i] += ms;
    }
}

__device__ int g_vocab;
__device__ int g_dim;
__device__ int g_half;
__device__ int g_latent;
__device__ int g_layers;
__device__ int g_banks;
__device__ int g_knots;
__device__ int g_dist_buckets;
__device__ int g_roles;
__device__ float g_s_lo;
__device__ float g_s_hi;
__device__ float g_t_lo;
__device__ float g_t_hi;
__device__ float g_mid_weight;
__device__ float g_vol_weight;

void set_symbols(const jaide_config &c) {
    const int vocab = (int)c.vocab;
    const int dim = (int)c.dim;
    const int half = (int)(c.dim / 2);
    const int latent = (int)c.latent;
    const int layers = (int)c.layers;
    const int banks = (int)c.banks;
    const int knots = (int)c.knots;
    const int buckets = (int)c.dist_buckets;
    const int roles = (int)c.roles;
    cudaMemcpyToSymbol(g_vocab, &vocab, sizeof(int));
    cudaMemcpyToSymbol(g_dim, &dim, sizeof(int));
    cudaMemcpyToSymbol(g_half, &half, sizeof(int));
    cudaMemcpyToSymbol(g_latent, &latent, sizeof(int));
    cudaMemcpyToSymbol(g_layers, &layers, sizeof(int));
    cudaMemcpyToSymbol(g_banks, &banks, sizeof(int));
    cudaMemcpyToSymbol(g_knots, &knots, sizeof(int));
    cudaMemcpyToSymbol(g_dist_buckets, &buckets, sizeof(int));
    cudaMemcpyToSymbol(g_roles, &roles, sizeof(int));
    cudaMemcpyToSymbol(g_s_lo, &c.s_lo, sizeof(float));
    cudaMemcpyToSymbol(g_s_hi, &c.s_hi, sizeof(float));
    cudaMemcpyToSymbol(g_t_lo, &c.t_lo, sizeof(float));
    cudaMemcpyToSymbol(g_t_hi, &c.t_hi, sizeof(float));
    cudaMemcpyToSymbol(g_mid_weight, &c.mid_weight, sizeof(float));
    cudaMemcpyToSymbol(g_vol_weight, &c.vol_weight, sizeof(float));
}

__global__ void k_assemble(const uint32_t *token, const uint32_t *role, const uint32_t *dist,
                           const uint32_t *mem_index, const float *mem_value, uint32_t mem_stride,
                           const float *emb, const float *edist, const float *erole, const float *wmem,
                           float *hbuf, float *x0, float *inv, float *memdense) {
    const int d = g_dim;
    const int m = g_latent;
    const int p = blockIdx.x;
    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    const uint32_t tok = token[p];
    const uint32_t dst = dist[p];
    const uint32_t rl = role[p];
    float sumsq = 0.0f;
    for (int i = tid; i < d; i += threads) {
        float value = emb[(size_t)tok * d + i] + edist[(size_t)(dst % (uint32_t)g_dist_buckets) * d + i] + erole[(size_t)(rl % (uint32_t)g_roles) * d + i];
        for (uint32_t k = 0; k < mem_stride; ++k) {
            const float mv = mem_value[(size_t)p * mem_stride + k];
            if (mv == 0.0f) continue;
            value += wmem[(size_t)mem_index[(size_t)p * mem_stride + k] * d + i] * mv;
        }
        hbuf[(size_t)p * d + i] = value;
        sumsq += value * value;
    }
    red[tid] = sumsq;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)d + 1e-6f);
    for (int i = tid; i < d; i += threads) x0[(size_t)p * d + i] = hbuf[(size_t)p * d + i] * scale;
    if (tid == 0) inv[p] = scale;
    for (int l = tid; l < m; l += threads) memdense[(size_t)p * m + l] = 0.0f;
    __syncthreads();
    if (mem_value != nullptr) {
        for (uint32_t k = (uint32_t)tid; k < mem_stride; k += (uint32_t)threads) {
            const float mv = mem_value[(size_t)p * mem_stride + k];
            if (mv == 0.0f) continue;
            const uint32_t slot = mem_index[(size_t)p * mem_stride + k];
            if (slot < (uint32_t)m) atomicAdd(&memdense[(size_t)p * m + slot], mv);
        }
    }
}

__global__ void k_stack_forward(const uint32_t *bank, const uint32_t *perm, const uint32_t *src_s,
                                const uint32_t *src_t, const float *stab, const float *ttab,
                                const float *x0, float *xstack, float *yfinal, float *logdet) {
    const int d = g_dim;
    const int h = g_half;
    const int k = g_knots;
    const int layers = g_layers;
    const int banks = g_banks;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    extern __shared__ float sh[];
    float *cur = sh;
    float *nxt = sh + d;
    float *scr = sh + 2 * d;
    float *ld = sh + 3 * d;
    ld[tid] = 0.0f;
    for (int i = tid; i < d; i += threads) cur[i] = x0[(size_t)p * d + i];
    __syncthreads();
    for (int layer = 0; layer < layers; ++layer) {
        float *slot = xstack + ((size_t)layer * gridDim.x + p) * d;
        for (int i = tid; i < d; i += threads) slot[i] = cur[i];
        const uint32_t b = bank[p] % (uint32_t)banks;
        const size_t base = ((size_t)layer * banks + b) * h * k;
        float local = 0.0f;
        for (int i = tid; i < h; i += threads) {
            const float bi = cur[h + src_s[(size_t)layer * h + i]];
            const Knot kn = knot_eval(stab + base + (size_t)i * k, k, bi, g_s_lo, g_s_hi);
            const float q = clampf(kn.value, g_s_lo, g_s_hi);
            scr[i] = cur[i] * __expf(q);
            scr[h + i] = bi;
            local += q;
        }
        ld[tid] += local;
        __syncthreads();
        for (int i = tid; i < h; i += threads) {
            const Knot kn = knot_eval(ttab + base + (size_t)i * k, k, scr[src_t[(size_t)layer * h + i]], g_t_lo, g_t_hi);
            scr[i + h] = cur[h + i] + clampf(kn.value, g_t_lo, g_t_hi);
        }
        __syncthreads();
        for (int idx = tid; idx < d; idx += threads) {
            const uint32_t src = perm[(size_t)layer * d + idx];
            nxt[idx] = scr[src];
        }
        hadamard_block(nxt, d, tid, threads);
        for (int i = tid; i < d; i += threads) cur[i] = nxt[i];
        __syncthreads();
    }
    float total = 0.0f;
    for (int i = 0; i < threads; ++i) total += ld[i];
    for (int i = tid; i < d; i += threads) yfinal[(size_t)p * d + i] = cur[i];
    if (tid == 0) logdet[p] = total;
}

__device__ __forceinline__ void online_combine(float &run_max, float &run_sum, float other_max, float other_sum) {
    if (other_sum <= 0.0f) return;
    if (run_sum <= 0.0f) {
        run_max = other_max;
        run_sum = other_sum;
        return;
    }
    if (other_max > run_max) {
        run_sum = run_sum * __expf(run_max - other_max) + other_sum;
        run_max = other_max;
    } else {
        run_sum += other_sum * __expf(other_max - run_max);
    }
}

__global__ void k_head_lse(const float *zvec, const float *codebook, const float *cbias,
                           const uint32_t *target, uint32_t positions, float *lse, float *nll) {
    const int vocab = g_vocab;
    const int m = g_latent;
    const int tile = blockDim.x / 32;
    const int chunk = 32;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int slot = tid / 32;
    extern __shared__ float sh[];
    float *zs = sh;
    float *cb = sh + tile * m;
    float *rmax = cb + chunk * m;
    float *rsum = rmax + tile * 32;
    const int p0 = blockIdx.x * tile;
    const int p = p0 + slot;
    const bool live = p < (int)positions;
    for (int i = tid; i < tile * m; i += blockDim.x) {
        const int row = i / m;
        const int col = i % m;
        const int pos = p0 + row;
        zs[i] = pos < (int)positions ? zvec[(size_t)pos * m + col] : 0.0f;
    }
    __syncthreads();
    float run_max = -INFINITY;
    float run_sum = 0.0f;
    const float *zrow = zs + slot * m;
    for (int start = 0; start < vocab; start += chunk) {
        for (int i = tid; i < chunk * m; i += blockDim.x) {
            const int row = i / m;
            const int col = i % m;
            const int code = start + row;
            cb[i] = code < vocab ? codebook[(size_t)code * m + col] : 0.0f;
        }
        __syncthreads();
        const int code = start + lane;
        if (code < vocab && live) {
            const float *crow = cb + lane * m;
            float distance = 0.0f;
            for (int j = 0; j < m; ++j) distance += fabsf(zrow[j] - crow[j]);
            const float logit = -distance + cbias[code];
            if (logit > run_max) {
                run_sum = run_sum * __expf(run_max - logit) + 1.0f;
                run_max = logit;
            } else {
                run_sum += __expf(logit - run_max);
            }
        }
        __syncthreads();
    }
    rmax[slot * 32 + lane] = run_max;
    rsum[slot * 32 + lane] = run_sum;
    __syncthreads();
    if (lane == 0 && live) {
        float total_max = -INFINITY;
        float total_sum = 0.0f;
        for (int i = 0; i < 32; ++i) online_combine(total_max, total_sum, rmax[slot * 32 + i], rsum[slot * 32 + i]);
        const float value = total_max + __logf(total_sum);
        lse[p] = value;
        const int tgt = (int)target[p];
        float distance = 0.0f;
        for (int j = 0; j < m; ++j) distance += fabsf(zvec[(size_t)p * m + j] - codebook[(size_t)tgt * m + j]);
        nll[p] = value - (-distance + cbias[tgt]);
    }
}

__global__ void k_head_grad(const float *zvec, const float *codebook, const float *cbias, const float *lse,
                            const uint32_t *target, const float *weight, uint32_t positions,
                            float *gmat, float *dzvec) {
    const int vocab = g_vocab;
    const int m = g_latent;
    const int tile = blockDim.x / 32;
    const int chunk = 32;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int slot = tid / 32;
    extern __shared__ float sh[];
    float *zs = sh;
    float *cb = sh + tile * m;
    float *gs = cb + chunk * m;
    const int p0 = blockIdx.x * tile;
    const int p = p0 + slot;
    const bool live = p < (int)positions;
    float dzacc[8];
    for (int t = 0; t < 8; ++t) dzacc[t] = 0.0f;
    for (int i = tid; i < tile * m; i += blockDim.x) {
        const int row = i / m;
        const int col = i % m;
        const int pos = p0 + row;
        zs[i] = pos < (int)positions ? zvec[(size_t)pos * m + col] : 0.0f;
    }
    __syncthreads();
    const int jbase = (tid % 32) * 8;
    const float *zrow = zs + slot * m;
    for (int start = 0; start < vocab; start += chunk) {
        for (int i = tid; i < chunk * m; i += blockDim.x) {
            const int row = i / m;
            const int col = i % m;
            const int code = start + row;
            cb[i] = code < vocab ? codebook[(size_t)code * m + col] : 0.0f;
        }
        __syncthreads();
        const int code = start + lane;
        if (code < vocab && live) {
            const float *crow = cb + lane * m;
            float distance = 0.0f;
            for (int j = 0; j < m; ++j) distance += fabsf(zrow[j] - crow[j]);
            float g = __expf(-distance + cbias[code] - lse[p]);
            if (code == (int)target[p]) g -= 1.0f;
            g *= weight[p];
            gs[slot * chunk + lane] = g;
            gmat[(size_t)p * vocab + code] = g;
        } else {
            gs[slot * chunk + lane] = 0.0f;
        }
        __syncthreads();
        for (int t = 0; t < 8; ++t) {
            const int j = jbase + t;
            if (j >= m) break;
            const float zj = zrow[j];
            float acc = 0.0f;
            for (int q = 0; q < chunk; ++q) {
                const int code_q = start + q;
                if (code_q >= vocab) break;
                acc += gs[slot * chunk + q] * sign_zero(zj - cb[q * m + j]);
            }
            dzacc[t] -= acc;
        }
        __syncthreads();
    }
    if (live) {
        for (int t = 0; t < 8; ++t) {
            const int j = jbase + t;
            if (j >= m) break;
            dzvec[(size_t)p * m + j] = dzacc[t];
        }
    }
}

__global__ void k_head_codebook_grad(const float *gmat, const float *zvec, const float *codebook,
                                     uint32_t positions, float *codebook_g) {
    const int m = g_latent;
    const int vocab = g_vocab;
    const int i0 = blockIdx.x * 64;
    const int j0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    __shared__ float gt[32 * 64];
    __shared__ float zt[32 * 64];
    const int sub_i = tid / 16;
    const int sub_j = tid % 16;
    int codes[4];
    int cols[4];
    float centre[16];
    float acc[16];
    for (int a = 0; a < 4; ++a) {
        codes[a] = i0 + sub_i * 4 + a;
        cols[a] = j0 + sub_j * 4 + a;
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            const bool ok = codes[a] < vocab && cols[b] < m;
            centre[a * 4 + b] = ok ? codebook[(size_t)codes[a] * m + cols[b]] : 0.0f;
            acc[a * 4 + b] = 0.0f;
        }
    }
    for (uint32_t p0 = 0; p0 < positions; p0 += 32) {
        const int rows = (int)(positions - p0) < 32 ? (int)(positions - p0) : 32;
        for (int i = tid; i < 32 * 64; i += blockDim.x) {
            const int q = i / 64;
            const int off = i % 64;
            const int code = i0 + off;
            gt[i] = (q < rows && code < vocab) ? gmat[(size_t)(p0 + q) * vocab + code] : 0.0f;
            const int col = j0 + off;
            zt[i] = (q < rows && col < m) ? zvec[(size_t)(p0 + q) * m + col] : 0.0f;
        }
        __syncthreads();
        for (int q = 0; q < rows; ++q) {
            for (int a = 0; a < 4; ++a) {
                if (codes[a] >= vocab) continue;
                const float g = gt[q * 64 + (codes[a] - i0)];
                if (g == 0.0f) continue;
                for (int b = 0; b < 4; ++b) {
                    if (cols[b] >= m) continue;
                    const float z = zt[q * 64 + (cols[b] - j0)];
                    acc[a * 4 + b] += g * sign_zero(z - centre[a * 4 + b]);
                }
            }
        }
        __syncthreads();
    }
    for (int a = 0; a < 4; ++a) {
        if (codes[a] >= vocab) continue;
        for (int b = 0; b < 4; ++b) {
            if (cols[b] >= m) continue;
            codebook_g[(size_t)codes[a] * m + cols[b]] = acc[a * 4 + b];
        }
    }
}

__global__ void k_head_bias_grad(const float *gmat, uint32_t positions, float *bias_g) {
    const int vocab = g_vocab;
    const int code = blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (code >= vocab) return;
    float sum = 0.0f;
    for (uint32_t p = 0; p < positions; ++p) sum += gmat[(size_t)p * vocab + code];
    bias_g[code] = sum;
}

__global__ void k_mid_term(const float *front0, const float *endf, const float *logdet,
                           uint32_t positions, float *gf, float *mid_out, float *vol_out) {
    const int m = g_latent;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[256];
    const float scale = g_mid_weight / (float)m;
    float sum = 0.0f;
    for (int j = tid; j < m; j += blockDim.x) {
        const float diff = front0[(size_t)p * m + j] - endf[(size_t)p * m + j];
        gf[(size_t)p * m + j] = huber_grad(1.0f, diff) * scale;
        sum += huber_delta(1.0f, diff);
    }
    red[tid] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    if (tid == 0) {
        mid_out[p] = g_mid_weight * red[0] / (float)m;
        const float norm = logdet[p] / ((float)g_layers * (float)g_half);
        vol_out[p] = g_vol_weight * norm * norm;
    }
}

__global__ void k_layer_backward(int layer, const uint32_t *bank, const uint32_t *perm_inv,
                                 const uint32_t *src_s, const uint32_t *src_t, const float *stab,
                                 const float *ttab, float *stab_g, float *ttab_g, const float *xstack,
                                 const float *logdet, uint32_t positions, float *dyvec) {
    const int d = g_dim;
    const int h = g_half;
    const int k = g_knots;
    const int banks = g_banks;
    const int layers = g_layers;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    extern __shared__ float sh[];
    float *cur = sh;
    float *scr = sh + d;
    float *mix2 = sh + 2 * d;
    float *ga = sh + 3 * d;
    float *gv = ga + h;
    float *gb = gv + h;
    const size_t base = ((size_t)layer * banks + (bank[p] % (uint32_t)banks)) * h * k;
    const float norm = logdet[p] / ((float)layers * (float)h);
    const float vol_scale = g_vol_weight * 2.0f * norm / ((float)layers * (float)h);
    for (int i = tid; i < d; i += threads) cur[i] = xstack[((size_t)layer * positions + p) * d + i];
    __syncthreads();
    for (int i = tid; i < h; i += threads) {
        const float bi = cur[h + src_s[(size_t)layer * h + i]];
        const Knot kn = knot_eval(stab + base + (size_t)i * k, k, bi, g_s_lo, g_s_hi);
        scr[i] = cur[i] * __expf(clampf(kn.value, g_s_lo, g_s_hi));
        scr[h + i] = bi;
    }
    __syncthreads();
    for (int i = tid; i < d; i += threads) mix2[i] = dyvec[(size_t)p * d + i];
    hadamard_block(mix2, d, tid, threads);
    for (int idx = tid; idx < d; idx += threads) {
        const uint32_t src = perm_inv[(size_t)layer * d + idx];
        const float value = mix2[src];
        if (idx < h) {
            ga[idx] = value;
            gb[idx] = value;
        } else {
            gv[idx - h] = value;
        }
    }
    __syncthreads();
    for (int i = tid; i < h; i += threads) {
        const int j = (int)src_t[(size_t)layer * h + i];
        const Knot kn = knot_eval(ttab + base + (size_t)i * k, k, scr[j], g_t_lo, g_t_hi);
        const float clamped = clampf(kn.value, g_t_lo, g_t_hi);
        const float g = gv[i];
        if (kn.active && clamped == kn.value) {
            ga[j] += g * kn.deriv;
            tab_add(ttab_g, (int)(base + (size_t)i * k), kn, g);
        }
    }
    __syncthreads();
    for (int i = tid; i < h; i += threads) {
        const Knot kn = knot_eval(stab + base + (size_t)i * k, k, scr[h + i], g_s_lo, g_s_hi);
        const float q = clampf(kn.value, g_s_lo, g_s_hi);
        const float s = __expf(q);
        const float g = ga[i];
        mix2[i] = g * s;
        float contribution = 0.0f;
        if (kn.active && q == kn.value) {
            const float gq = g * cur[i] * s + vol_scale;
            contribution = gq * kn.deriv;
            tab_add(stab_g, (int)(base + (size_t)i * k), kn, gq);
        }
        scr[i] = contribution;
    }
    __syncthreads();
    for (int i = tid; i < h; i += threads) gb[src_s[(size_t)layer * h + i]] += scr[i];
    __syncthreads();
    for (int i = tid; i < h; i += threads) mix2[h + i] = gb[i];
    __syncthreads();
    for (int i = tid; i < h; i += threads) dyvec[(size_t)p * d + i] = mix2[i];
    for (int i = tid; i < h; i += threads) dyvec[(size_t)p * d + h + i] = mix2[h + i];
}

__global__ void k_input_backward(const uint32_t *token, const uint32_t *role, const uint32_t *dist,
                                 const float *x0, const float *inv, const float *dx0, float *emb_g,
                                 float *edist_g, float *erole_g, float *dh) {
    const int d = g_dim;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    __shared__ float red[256];
    float proj = 0.0f;
    for (int i = tid; i < d; i += threads) proj += x0[(size_t)p * d + i] * dx0[(size_t)p * d + i];
    red[tid] = proj;
    __syncthreads();
    for (int step = threads / 2; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    const float c = red[0] * inv[p] / (float)d;
    const uint32_t tok = token[p];
    const uint32_t dst = dist[p] % (uint32_t)g_dist_buckets;
    const uint32_t rl = role[p] % (uint32_t)g_roles;
    for (int i = tid; i < d; i += threads) {
        const float g = dx0[(size_t)p * d + i] * inv[p] - x0[(size_t)p * d + i] * c;
        dh[(size_t)p * d + i] = g;
        atomicAdd(&emb_g[(size_t)tok * d + i], g);
        atomicAdd(&edist_g[(size_t)dst * d + i], g);
        atomicAdd(&erole_g[(size_t)rl * d + i], g);
    }
}

__global__ void k_count_nonfinite(const float *v, size_t n, float *out) {
    float bad = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
        if (!isfinite(v[i])) bad += 1.0f;
    }
    atomicAdd(out, bad);
}

__global__ void k_sumsq(const float *v, size_t n, float *out) {
    float sum = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) sum += v[i] * v[i];
    atomicAdd(out, sum);
}

__global__ void k_scale_grads(float *v, size_t n, float scale) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) v[i] *= scale;
}

__global__ void k_zero(float *v, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) v[i] = 0.0f;
}

__global__ void k_sfd_step(float *w, float *g, float *mom, float *fish, float *scratch, int block,
                           int blocks, float decay, float mom_decay, float damp, float bias, float trust,
                           float lr, float weight_decay) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blocks) return;
    const int base = idx * block;
    float gv[8];
    float wv[8];
    for (int i = 0; i < block; ++i) {
        wv[i] = w[base + i];
        gv[i] = g[base + i] + weight_decay * wv[i];
        g[base + i] = gv[i];
    }
    float *fb = fish + (size_t)idx * block * block;
    for (int i = 0; i < block; ++i) {
        for (int j = i; j < block; ++j) {
            const float update = gv[i] * gv[j];
            const float value = decay * fb[i * block + j] + (1.0f - decay) * update;
            fb[i * block + j] = value;
            if (i != j) fb[j * block + i] = value;
        }
    }
    const float root = sqrtf(bias);
    float buf[8];
    float fac[64];
    bool ok = block <= 8;
    if (ok) {
        for (int i = 0; i < block; ++i) buf[i] = gv[i] * root;
        for (int i = 0; i < block; ++i) {
            for (int j = 0; j <= i; ++j) {
                float sum = fb[i * block + j];
                if (i == j) sum += damp * bias;
                for (int kk = 0; kk < j; ++kk) sum -= fac[i * block + kk] * fac[j * block + kk];
                if (i == j) {
                    if (sum <= 1e-12f) {
                        ok = false;
                        break;
                    }
                    fac[i * block + j] = sqrtf(sum);
                } else {
                    fac[i * block + j] = sum / fac[j * block + j];
                }
            }
            if (!ok) break;
        }
    }
    if (ok) {
        for (int i = 0; i < block; ++i) {
            float sum = buf[i];
            for (int kk = 0; kk < i; ++kk) sum -= fac[i * block + kk] * scratch[base + kk];
            scratch[base + i] = sum / fac[i * block + i];
        }
    } else {
        for (int i = 0; i < block; ++i) {
            const float diag = fb[i * block + i] + damp * bias;
            scratch[base + i] = gv[i] * root / sqrtf(diag > 1e-12f ? diag : 1e-12f);
        }
    }
    float update_sq = 0.0f;
    float param_sq = 0.0f;
    for (int i = 0; i < block; ++i) {
        const float m = mom_decay * mom[base + i] + (1.0f - mom_decay) * scratch[base + i];
        mom[base + i] = m;
        update_sq += m * m;
        param_sq += wv[i] * wv[i];
    }
    const float update_norm = sqrtf(update_sq) * lr;
    const float limit = trust * (sqrtf(param_sq) + damp);
    const float scale = (update_norm > limit && update_norm > 0.0f) ? limit / update_norm : 1.0f;
    for (int i = 0; i < block; ++i) w[base + i] = wv[i] - lr * scale * mom[base + i];
}

__global__ void k_add_in_place(float *dst, const float *src, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) dst[i] += src[i];
}

__global__ void k_sum2(const float *a, const float *b, uint32_t n, float *out) {
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    for (uint32_t i = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += blockDim.x * gridDim.x) {
        sum_a += a[i];
        sum_b += b[i];
    }
    atomicAdd(out, sum_a);
    atomicAdd(out + 1, sum_b);
}

__global__ void k_logits_sample(const float *zvec, const float *codebook, const float *cbias, uint32_t positions,
                                uint32_t count, float *out, uint32_t stride) {
    const int m = g_latent;
    const int p = blockIdx.x;
    const float *zrow = zvec + (size_t)p * m;
    for (uint32_t code = threadIdx.x; code < count; code += blockDim.x) {
        const float *crow = codebook + (size_t)code * m;
        float distance = 0.0f;
        for (int j = 0; j < m; ++j) distance += fabsf(zrow[j] - crow[j]);
        out[(size_t)p * stride + code] = -distance + cbias[code];
    }
}

uint64_t jaide_param_len(const jaide_config &c, int which) {
    const uint64_t v = c.vocab;
    const uint64_t d = c.dim;
    const uint64_t m = c.latent;
    const uint64_t h = c.dim / 2;
    const uint64_t l = c.layers;
    const uint64_t b = c.banks;
    const uint64_t k = c.knots;
    switch (which) {
        case JAIDE_PARAM_EMB: return v * d;
        case JAIDE_PARAM_CODEBOOK: return v * m;
        case JAIDE_PARAM_CODEBOOK_BIAS: return v;
        case JAIDE_PARAM_WOUT: return d * m;
        case JAIDE_PARAM_WMEM: return m * d;
        case JAIDE_PARAM_WMID0: return d * m;
        case JAIDE_PARAM_WMID1: return d * m;
        case JAIDE_PARAM_WLAT: return d * m;
        case JAIDE_PARAM_EDIST: return (uint64_t)c.dist_buckets * d;
        case JAIDE_PARAM_EROLE: return (uint64_t)c.roles * d;
        case JAIDE_PARAM_STAB: return l * b * h * k;
        case JAIDE_PARAM_TTAB: return l * b * h * k;
        default: return 0;
    }
}

int fish_block_of(const jaide_config &c, int which) {
    if (which == JAIDE_PARAM_CODEBOOK_BIAS) return 1;
    if (which == JAIDE_PARAM_STAB || which == JAIDE_PARAM_TTAB) return (int)c.knots;
    return 2;
}

bool alloc_f32(float **dst, uint64_t count, const char *what) {
    if (count == 0) {
        *dst = nullptr;
        return true;
    }
    if (!check_cuda(cudaMalloc((void **)dst, count * sizeof(float)), what)) return false;
    return check_cuda(cudaMemset(*dst, 0, count * sizeof(float)), what);
}

bool alloc_u32(uint32_t **dst, uint64_t count, const char *what) {
    if (count == 0) {
        *dst = nullptr;
        return true;
    }
    return check_cuda(cudaMalloc((void **)dst, count * sizeof(uint32_t)), what);
}

bool gemm_ab(cublasHandle_t blas, int M, int N, int K, const float *A, const float *B, float *C, float alpha, float beta) {
    return check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N), "gemm_ab");
}

bool gemm_abt(cublasHandle_t blas, int M, int N, int K, const float *A, const float *B, float *C, float alpha, float beta) {
    return check_blas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N), "gemm_abt");
}

bool gemm_atb(cublasHandle_t blas, int M, int N, int K, const float *A, const float *B, float *C, float alpha, float beta) {
    return check_blas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, N, M, K, &alpha, B, N, A, M, &beta, C, N), "gemm_atb");
}

Engine *engine_from(void *handle) { return reinterpret_cast<Engine *>(handle); }

}
extern "C" {

uint64_t jaide_cuda_param_count(const jaide_config *config) {
    if (config == nullptr) return 0;
    uint64_t total = 0;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) total += jaide_param_len(*config, i);
    return total;
}

uint64_t jaide_cuda_param_offset(const jaide_config *config, int which) {
    if (config == nullptr || which < 0 || which >= JAIDE_PARAM_COUNT) return 0;
    uint64_t offset = 0;
    for (int i = 0; i < which; ++i) offset += jaide_param_len(*config, i);
    return offset;
}

uint64_t jaide_cuda_activation_bytes(const jaide_config *config, uint32_t positions) {
    if (config == nullptr) return 0;
    const uint64_t p = positions;
    const uint64_t d = config->dim;
    const uint64_t m = config->latent;
    const uint64_t v = config->vocab;
    const uint64_t l = config->layers;
    return (6 * p * d + l * p * d + 6 * p * m + p * v + 8 * p) * sizeof(float);
}

static bool engine_alloc(Engine *e, uint32_t positions) {
    const jaide_config &c = e->cfg;
    const uint64_t P = positions;
    const uint64_t d = c.dim;
    const uint64_t m = c.latent;
    const uint64_t v = c.vocab;
    e->positions = positions;
    if (!alloc_f32(&e->x0, P * d, "x0")) return false;
    if (!alloc_f32(&e->hbuf, P * d, "hbuf")) return false;
    if (!alloc_f32(&e->inv, P, "inv")) return false;
    if (!alloc_f32(&e->xstack, P * d * c.layers, "xstack")) return false;
    if (!alloc_f32(&e->yfinal, P * d, "yfinal")) return false;
    if (!alloc_f32(&e->zvec, P * m, "zvec")) return false;
    if (!alloc_f32(&e->dzvec, P * m, "dzvec")) return false;
    if (!alloc_f32(&e->lse, P, "lse")) return false;
    if (!alloc_f32(&e->nll, 4 * P, "nll")) return false;
    if (!alloc_f32(&e->gmat, P * v, "gmat")) return false;
    if (!alloc_f32(&e->front0, P * m, "front0")) return false;
    if (!alloc_f32(&e->endf, P * m, "endf")) return false;
    if (!alloc_f32(&e->gf, P * m, "gf")) return false;
    if (!alloc_f32(&e->dx0, P * d, "dx0")) return false;
    if (!alloc_f32(&e->dyvec, P * d, "dyvec")) return false;
    if (!alloc_f32(&e->lat, P * m, "lat")) return false;
    if (!alloc_f32(&e->memdense, P * m, "memdense")) return false;
    if (!alloc_f32(&e->host_nll, 4 * P, "host_nll")) return false;
    if (!alloc_f32(&e->logdet, P, "logdet")) return false;
    if (!alloc_u32(&e->d_perm, (uint64_t)c.layers * d, "perm")) return false;
    if (!alloc_u32(&e->d_perm_inv, (uint64_t)c.layers * d, "perm_inv")) return false;
    if (!alloc_u32(&e->d_src_s, (uint64_t)c.layers * (d / 2), "src_s")) return false;
    if (!alloc_u32(&e->d_src_t, (uint64_t)c.layers * (d / 2), "src_t")) return false;
    if (!alloc_u32(&e->d_token, P, "token")) return false;
    if (!alloc_u32(&e->d_target, P, "target")) return false;
    if (!alloc_u32(&e->d_role, P, "role")) return false;
    if (!alloc_u32(&e->d_bank, P, "bank")) return false;
    if (!alloc_u32(&e->d_dist, P, "dist")) return false;
    if (!alloc_f32(&e->d_weight, P, "weight")) return false;
    return true;
}

static void engine_free_all(Engine *e) {
    float **floats[] = {&e->x0, &e->hbuf, &e->inv, &e->xstack, &e->yfinal, &e->zvec, &e->dzvec,
                        &e->lse, &e->nll, &e->gmat, &e->front0, &e->endf, &e->gf, &e->dx0,
                        &e->dyvec, &e->lat, &e->memdense, &e->host_nll, &e->d_weight, &e->logdet};
    for (float **slot : floats) {
        if (*slot != nullptr) cudaFree(*slot);
        *slot = nullptr;
    }
    uint32_t **ints[] = {&e->d_token, &e->d_target, &e->d_role, &e->d_bank, &e->d_dist, &e->d_memidx,
                         &e->d_perm, &e->d_perm_inv, &e->d_src_s, &e->d_src_t};
    if (e->d_memval != nullptr) cudaFree(e->d_memval);
    e->d_memval = nullptr;
    for (uint32_t **slot : ints) {
        if (*slot != nullptr) cudaFree(*slot);
        *slot = nullptr;
    }
}

int jaide_cuda_create(const jaide_config *config, uint64_t seed, int precision, uint32_t positions, void **engine) {
    if (config == nullptr || engine == nullptr) {
        fail("create: null argument");
        return 1;
    }
    const jaide_config &c = *config;
    if (c.dim == 0 || (c.dim & (c.dim - 1)) != 0 || c.latent == 0 || c.latent > 256 || c.vocab < 2) {
        fail("create: unsupported shape dim=%u latent=%u vocab=%u", c.dim, c.latent, c.vocab);
        return 1;
    }
    if (c.knots < 1 || c.knots > 8 || c.layers < 1 || c.banks < 1) {
        fail("create: unsupported knots=%u layers=%u banks=%u", c.knots, c.layers, c.banks);
        return 1;
    }
    Engine *e = new Engine();
    std::memset(e, 0, sizeof(Engine));
    e->cfg = c;
    e->precision = precision;
    e->capacity = 0;
    set_symbols(c);
    if (!check_blas(cublasCreate(&e->blas), "cublasCreate")) {
        delete e;
        return 1;
    }
    const cublasMath_t mode = precision == 0 ? CUBLAS_PEDANTIC_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
    if (!check_blas(cublasSetMathMode(e->blas, mode), "cublasSetMathMode")) {
        cublasDestroy(e->blas);
        delete e;
        return 1;
    }
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        e->span_len[i] = jaide_param_len(c, i);
        e->span_off[i] = jaide_cuda_param_offset(config, i);
        if (!alloc_f32(&e->param[i], e->span_len[i], "param")) return 1;
        if (!alloc_f32(&e->grad[i], e->span_len[i], "grad")) return 1;
        const bool trained = i != JAIDE_PARAM_WLAT;
        const uint64_t len = e->span_len[i];
        if (trained) {
            const int block = fish_block_of(c, i);
            const uint32_t blocks = (uint32_t)(len / (uint64_t)block);
            e->fish_block[i] = (uint32_t)block;
            e->fish_count[i] = blocks;
            if (!alloc_f32(&e->mom[i], len, "mom")) return 1;
            if (!alloc_f32(&e->fish[i], (uint64_t)blocks * block * block, "fish")) return 1;
        } else {
            e->fish_block[i] = 1;
            e->fish_count[i] = 0;
            e->mom[i] = nullptr;
            e->fish[i] = nullptr;
        }
    }
    e->opt_steps = 0;
    for (int phase = 0; phase < JAIDE_PHASE_COUNT; ++phase) {
        e->phase_ms[phase] = 0.0f;
        e->phase_live[phase] = 0;
        e->phase_start[phase] = nullptr;
        e->phase_end[phase] = nullptr;
        if (cudaEventCreate(&e->phase_start[phase]) != cudaSuccess) e->phase_start[phase] = nullptr;
        if (cudaEventCreate(&e->phase_end[phase]) != cudaSuccess) e->phase_end[phase] = nullptr;
    }
    e->opt_decay = 0.98f;
    e->opt_mom = 0.9f;
    e->opt_damp = 1e-4f;
    e->opt_trust = 0.05f;
    e->opt_clip = 1.0f;
    uint64_t max_len = 0;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] > max_len) max_len = e->span_len[i];
    }
    e->opt_scratch_len = max_len;
    if (!alloc_f32(&e->opt_scratch, max_len, "opt_scratch")) return 1;
    if (!engine_alloc(e, positions > 0 ? positions : 1)) return 1;
    e->capacity = positions > 0 ? positions : 1;
    const int threads = 256;
    const size_t stack_shared = (size_t)(3 * c.dim + threads) * sizeof(float);
    const size_t layer_shared = (size_t)(3 * c.dim + 3 * (c.dim / 2)) * sizeof(float);
    if (cudaFuncSetAttribute((const void *)k_stack_forward, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)stack_shared) != cudaSuccess) {
        fail("shared attribute stack_forward %zu", stack_shared);
        return 1;
    }
    if (cudaFuncSetAttribute((const void *)k_layer_backward, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)layer_shared) != cudaSuccess) {
        fail("shared attribute layer_backward %zu", layer_shared);
        return 1;
    }
    *engine = e;
    return 0;
}

void jaide_cuda_destroy(void *engine) {
    Engine *e = engine_from(engine);
    if (e == nullptr) return;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->param[i] != nullptr) cudaFree(e->param[i]);
        if (e->grad[i] != nullptr) cudaFree(e->grad[i]);
        if (e->mom[i] != nullptr) cudaFree(e->mom[i]);
        if (e->fish[i] != nullptr) cudaFree(e->fish[i]);
    }
    engine_free_all(e);
    if (e->opt_scratch != nullptr) cudaFree(e->opt_scratch);
    cublasDestroy(e->blas);
    delete e;
}

int jaide_cuda_check_finite(void *engine, float *bad) {
    Engine *e = engine_from(engine);
    if (e == nullptr || bad == nullptr) {
        fail("check_finite: bad argument");
        return 1;
    }
    if (!check_cuda(cudaMemset(e->host_nll, 0, sizeof(float)), "finite clear")) return 1;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] == 0) continue;
        k_count_nonfinite<<<64, 256>>>(e->param[i], e->span_len[i], e->host_nll);
        if (e->grad[i] != nullptr) k_count_nonfinite<<<64, 256>>>(e->grad[i], e->span_len[i], e->host_nll);
    }
    if (!check_cuda(cudaGetLastError(), "k_count_nonfinite")) return 1;
    if (!check_cuda(cudaMemcpy(bad, e->host_nll, sizeof(float), cudaMemcpyDeviceToHost), "finite read")) return 1;
    return 0;
}

int jaide_cuda_sync(void) {
    if (!check_cuda(cudaDeviceSynchronize(), "sync")) return 1;
    return 0;
}

int jaide_cuda_resize(void *engine, uint32_t positions) {
    Engine *e = engine_from(engine);
    if (e == nullptr || positions == 0) {
        fail("resize: bad argument");
        return 1;
    }
    if (positions <= e->capacity) {
        e->positions = positions;
        return 0;
    }
    engine_free_all(e);
    if (!engine_alloc(e, positions)) return 1;
    e->capacity = positions;
    return 0;
}

int jaide_cuda_set_optimizer(void *engine, float decay, float mom, float damp, float trust, float clip) {
    Engine *e = engine_from(engine);
    if (e == nullptr) {
        fail("set_optimizer: bad argument");
        return 1;
    }
    e->opt_decay = decay;
    e->opt_mom = mom;
    e->opt_damp = damp;
    e->opt_trust = trust;
    e->opt_clip = clip;
    return 0;
}

int jaide_cuda_set_index(void *engine, const uint32_t *perm, const uint32_t *perm_inv, const uint32_t *src_s,
                         const uint32_t *src_t) {
    Engine *e = engine_from(engine);
    if (e == nullptr || perm == nullptr || perm_inv == nullptr || src_s == nullptr || src_t == nullptr) {
        fail("set_index: bad argument");
        return 1;
    }
    const uint64_t layers = e->cfg.layers;
    const uint64_t d = e->cfg.dim;
    const uint64_t h = d / 2;
    if (!check_cuda(cudaMemcpy(e->d_perm, perm, sizeof(uint32_t) * layers * d, cudaMemcpyHostToDevice), "perm")) return 1;
    if (!check_cuda(cudaMemcpy(e->d_perm_inv, perm_inv, sizeof(uint32_t) * layers * d, cudaMemcpyHostToDevice), "perm_inv")) return 1;
    if (!check_cuda(cudaMemcpy(e->d_src_s, src_s, sizeof(uint32_t) * layers * h, cudaMemcpyHostToDevice), "src_s")) return 1;
    if (!check_cuda(cudaMemcpy(e->d_src_t, src_t, sizeof(uint32_t) * layers * h, cudaMemcpyHostToDevice), "src_t")) return 1;
    return 0;
}

int jaide_cuda_set_params(void *engine, const float *host, uint64_t count) {
    Engine *e = engine_from(engine);
    if (e == nullptr || host == nullptr) {
        fail("set_params: bad argument");
        return 1;
    }
    const uint64_t expected = jaide_cuda_param_count(&e->cfg);
    if (count != expected) {
        fail("set_params: count %llu expected %llu", (unsigned long long)count, (unsigned long long)expected);
        return 1;
    }
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] == 0) continue;
        if (!check_cuda(cudaMemcpy(e->param[i], host + e->span_off[i], e->span_len[i] * sizeof(float), cudaMemcpyHostToDevice), "set_params"))
            return 1;
    }
    return 0;
}

int jaide_cuda_get_params(void *engine, float *host, uint64_t count) {
    Engine *e = engine_from(engine);
    if (e == nullptr || host == nullptr) {
        fail("get_params: bad argument");
        return 1;
    }
    const uint64_t expected = jaide_cuda_param_count(&e->cfg);
    if (count != expected) {
        fail("get_params: count %llu expected %llu", (unsigned long long)count, (unsigned long long)expected);
        return 1;
    }
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] == 0) continue;
        if (!check_cuda(cudaMemcpy(host + e->span_off[i], e->param[i], e->span_len[i] * sizeof(float), cudaMemcpyDeviceToHost), "get_params"))
            return 1;
    }
    return 0;
}

int jaide_cuda_set_batch(void *engine, const jaide_meta *meta, const uint32_t *mem_index, const float *mem_value,
                         uint32_t mem_stride, uint32_t positions) {
    Engine *e = engine_from(engine);
    if (e == nullptr || meta == nullptr || positions == 0) {
        fail("set_batch: bad argument");
        return 1;
    }
    if (positions > e->capacity) {
        if (jaide_cuda_resize(engine, positions) != 0) return 1;
    }
    e->positions = positions;
    e->mem_stride = mem_stride;
    uint32_t *token = (uint32_t *)malloc(sizeof(uint32_t) * positions);
    uint32_t *target = (uint32_t *)malloc(sizeof(uint32_t) * positions);
    uint32_t *role = (uint32_t *)malloc(sizeof(uint32_t) * positions);
    uint32_t *bank = (uint32_t *)malloc(sizeof(uint32_t) * positions);
    uint32_t *dist = (uint32_t *)malloc(sizeof(uint32_t) * positions);
    float *weight = (float *)malloc(sizeof(float) * positions);
    if (token == nullptr || target == nullptr || role == nullptr || bank == nullptr || dist == nullptr || weight == nullptr) {
        fail("set_batch: host allocation failed");
        return 1;
    }
    for (uint32_t i = 0; i < positions; ++i) {
        token[i] = meta[i].token;
        target[i] = meta[i].target;
        role[i] = meta[i].role;
        bank[i] = meta[i].bank;
        dist[i] = meta[i].dist;
        weight[i] = meta[i].weight;
    }
    bool ok = check_cuda(cudaMemcpy(e->d_token, token, sizeof(uint32_t) * positions, cudaMemcpyHostToDevice), "batch token") &&
              check_cuda(cudaMemcpy(e->d_target, target, sizeof(uint32_t) * positions, cudaMemcpyHostToDevice), "batch target") &&
              check_cuda(cudaMemcpy(e->d_role, role, sizeof(uint32_t) * positions, cudaMemcpyHostToDevice), "batch role") &&
              check_cuda(cudaMemcpy(e->d_bank, bank, sizeof(uint32_t) * positions, cudaMemcpyHostToDevice), "batch bank") &&
              check_cuda(cudaMemcpy(e->d_dist, dist, sizeof(uint32_t) * positions, cudaMemcpyHostToDevice), "batch dist") &&
              check_cuda(cudaMemcpy(e->d_weight, weight, sizeof(float) * positions, cudaMemcpyHostToDevice), "batch weight");
    free(token);
    free(target);
    free(role);
    free(bank);
    free(dist);
    free(weight);
    if (!ok) return 1;
    if (e->d_memidx != nullptr) cudaFree(e->d_memidx);
    if (e->d_memval != nullptr) cudaFree(e->d_memval);
    e->d_memidx = nullptr;
    e->d_memval = nullptr;
    if (mem_stride > 0) {
        const uint64_t count = (uint64_t)mem_stride * positions;
        if (!alloc_u32(&e->d_memidx, count, "mem_index")) return 1;
        if (!alloc_f32(&e->d_memval, count, "mem_value")) return 1;
        if (!check_cuda(cudaMemcpy(e->d_memidx, mem_index, sizeof(uint32_t) * count, cudaMemcpyHostToDevice), "mem_index copy")) return 1;
        if (!check_cuda(cudaMemcpy(e->d_memval, mem_value, sizeof(float) * count, cudaMemcpyHostToDevice), "mem_value copy")) return 1;
    }
    return 0;
}

static bool run_forward_pass(Engine *e) {
    const jaide_config &c = e->cfg;
    const int d = (int)c.dim;
    const int m = (int)c.latent;
    const uint32_t P = e->positions;
    phase_begin(e, JAIDE_PHASE_ASSEMBLE);
    if (e->mem_stride > 0) {
        k_assemble<<<P, 256, 256 * sizeof(float)>>>(e->d_token, e->d_role, e->d_dist, e->d_memidx, e->d_memval,
                                                   e->mem_stride, e->param[JAIDE_PARAM_EMB], e->param[JAIDE_PARAM_EDIST],
                                                   e->param[JAIDE_PARAM_EROLE], e->param[JAIDE_PARAM_WMEM], e->hbuf,
                                                   e->x0, e->inv, e->memdense);
    } else {
        k_assemble<<<P, 256, 256 * sizeof(float)>>>(e->d_token, e->d_role, e->d_dist, e->d_memidx, e->d_memval,
                                                   0, e->param[JAIDE_PARAM_EMB], e->param[JAIDE_PARAM_EDIST],
                                                   e->param[JAIDE_PARAM_EROLE], e->param[JAIDE_PARAM_WMEM], e->hbuf,
                                                   e->x0, e->inv, e->memdense);
    }
    if (!check_cuda(cudaGetLastError(), "k_assemble")) return false;
    phase_end(e, JAIDE_PHASE_ASSEMBLE);
    phase_begin(e, JAIDE_PHASE_STACK);
    const size_t stack_shared = (size_t)(3 * d + 256) * sizeof(float);
    k_stack_forward<<<P, 256, stack_shared>>>(e->d_bank, e->d_perm, e->d_src_s, e->d_src_t, e->param[JAIDE_PARAM_STAB],
                                              e->param[JAIDE_PARAM_TTAB], e->x0, e->xstack, e->yfinal, e->logdet);
    if (!check_cuda(cudaGetLastError(), "k_stack_forward")) return false;
    phase_end(e, JAIDE_PHASE_STACK);
    phase_begin(e, JAIDE_PHASE_GEMM);
    if (!gemm_ab(e->blas, (int)P, m, d, e->yfinal, e->param[JAIDE_PARAM_WOUT], e->zvec, 1.0f, 0.0f)) return false;
    if (!gemm_ab(e->blas, (int)P, m, d, e->yfinal, e->param[JAIDE_PARAM_WLAT], e->lat, 1.0f, 0.0f)) return false;
    phase_end(e, JAIDE_PHASE_GEMM);
    return true;
}

int jaide_cuda_forward(void *engine, float *logits_out, uint32_t logit_stride, uint32_t logit_count,
                       float *latent_out, uint32_t latent_stride) {
    Engine *e = engine_from(engine);
    if (e == nullptr) {
        fail("forward: bad argument");
        return 1;
    }
    if (!run_forward_pass(e)) return 1;
    const int m = (int)e->cfg.latent;
    const uint32_t P = e->positions;
    phase_begin(e, JAIDE_PHASE_HEAD);
    k_head_lse<<<(P + 7) / 8, 256, (size_t)(8 * m + 32 * m + 16 * 32) * sizeof(float)>>>(
        e->zvec, e->param[JAIDE_PARAM_CODEBOOK], e->param[JAIDE_PARAM_CODEBOOK_BIAS], e->d_target, P, e->lse, e->nll);
    if (!check_cuda(cudaGetLastError(), "k_head_lse")) return 1;
    if (logits_out != nullptr && logit_count > 0) {
        const uint32_t count = logit_count < e->cfg.vocab ? logit_count : e->cfg.vocab;
        k_logits_sample<<<P, 128>>>(e->zvec, e->param[JAIDE_PARAM_CODEBOOK], e->param[JAIDE_PARAM_CODEBOOK_BIAS], P, count,
                                    logits_out, logit_stride);
        if (!check_cuda(cudaGetLastError(), "k_logits_sample")) return 1;
    }
    phase_end(e, JAIDE_PHASE_HEAD);
    if (latent_out != nullptr) {
        const uint32_t stride = latent_stride == 0 ? (uint32_t)m : latent_stride;
        for (uint32_t p = 0; p < P; ++p) {
            if (!check_cuda(cudaMemcpy(latent_out + (size_t)p * stride, e->lat + (size_t)p * m, sizeof(float) * m,
                                       cudaMemcpyDeviceToHost), "latent copy"))
                return 1;
        }
    }
    return 0;
}

int jaide_cuda_step(void *engine, float lr, float weight_decay, jaide_step_stats *stats) {
    phase_flush(engine_from(engine));
    Engine *e = engine_from(engine);
    if (e == nullptr) {
        fail("step: bad argument");
        return 1;
    }
    const jaide_config &c = e->cfg;
    const uint32_t P = e->positions;
    const int d = (int)c.dim;
    const int m = (int)c.latent;
    const int v = (int)c.vocab;
    const int h = d / 2;
    phase_begin(e, JAIDE_PHASE_REDUCE);
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] == 0) continue;
        k_zero<<<64, 256>>>(e->grad[i], e->span_len[i]);
    }
    phase_end(e, JAIDE_PHASE_REDUCE);
    if (!run_forward_pass(e)) return 1;
    phase_begin(e, JAIDE_PHASE_BACKWARD);
    phase_begin(e, JAIDE_PHASE_HEAD);
    const size_t head_shared = (size_t)(8 * m + 32 * m + 16 * 32) * sizeof(float);
    k_head_lse<<<(P + 7) / 8, 256, head_shared>>>(e->zvec, e->param[JAIDE_PARAM_CODEBOOK],
                                                  e->param[JAIDE_PARAM_CODEBOOK_BIAS], e->d_target, P, e->lse, e->nll);
    if (!check_cuda(cudaGetLastError(), "k_head_lse")) return 1;
    const size_t grad_shared = (size_t)(8 * m + 32 * m + 8 * 32) * sizeof(float);
    k_head_grad<<<(P + 7) / 8, 256, grad_shared>>>(e->zvec, e->param[JAIDE_PARAM_CODEBOOK],
                                                   e->param[JAIDE_PARAM_CODEBOOK_BIAS], e->lse, e->d_target,
                                                   e->d_weight, P, e->gmat, e->dzvec);
    if (!check_cuda(cudaGetLastError(), "k_head_grad")) return 1;
    const int dim3_vocab = (v + 63) / 64;
    const int dim3_latent = (m + 63) / 64;
    if (dim3_vocab > 0 && dim3_latent > 0) {
        dim3 grid(dim3_vocab, dim3_latent);
        k_head_codebook_grad<<<grid, 256>>>(e->gmat, e->zvec, e->param[JAIDE_PARAM_CODEBOOK], P,
                                            e->grad[JAIDE_PARAM_CODEBOOK]);
        if (!check_cuda(cudaGetLastError(), "k_head_codebook_grad")) return 1;
    }
    k_head_bias_grad<<<(v + 255) / 256, 256>>>(e->gmat, P, e->grad[JAIDE_PARAM_CODEBOOK_BIAS]);
    if (!check_cuda(cudaGetLastError(), "k_head_bias_grad")) return 1;
    if (!gemm_abt(e->blas, (int)P, d, m, e->dzvec, e->param[JAIDE_PARAM_WOUT], e->dyvec, 1.0f, 0.0f)) return 1;
    phase_end(e, JAIDE_PHASE_HEAD);
    if (!gemm_atb(e->blas, d, m, (int)P, e->yfinal, e->dzvec, e->grad[JAIDE_PARAM_WOUT], 1.0f, 1.0f)) return 1;
    if (!gemm_ab(e->blas, (int)P, m, d, e->x0, e->param[JAIDE_PARAM_WMID0], e->front0, 1.0f, 0.0f)) return 1;
    if (!gemm_ab(e->blas, (int)P, m, d, e->yfinal, e->param[JAIDE_PARAM_WMID1], e->endf, 1.0f, 0.0f)) return 1;
    k_mid_term<<<P, 256>>>(e->front0, e->endf, e->logdet, P, e->gf, e->nll + P, e->nll + 2 * P);
    if (!check_cuda(cudaGetLastError(), "k_mid_term")) return 1;
    if (!gemm_abt(e->blas, (int)P, d, m, e->gf, e->param[JAIDE_PARAM_WMID0], e->dx0, 1.0f, 0.0f)) return 1;
    if (!gemm_abt(e->blas, (int)P, d, m, e->gf, e->param[JAIDE_PARAM_WMID1], e->dyvec, -1.0f, 1.0f)) return 1;
    if (!gemm_atb(e->blas, d, m, (int)P, e->x0, e->gf, e->grad[JAIDE_PARAM_WMID0], 1.0f, 1.0f)) return 1;
    if (!gemm_atb(e->blas, d, m, (int)P, e->yfinal, e->gf, e->grad[JAIDE_PARAM_WMID1], -1.0f, 1.0f)) return 1;
    const size_t layer_shared = (size_t)(3 * d + 3 * h) * sizeof(float);
    for (int layer = (int)c.layers - 1; layer >= 0; --layer) {
        k_layer_backward<<<P, 256, layer_shared>>>(layer, e->d_bank, e->d_perm_inv, e->d_src_s, e->d_src_t,
                                                   e->param[JAIDE_PARAM_STAB], e->param[JAIDE_PARAM_TTAB],
                                                   e->grad[JAIDE_PARAM_STAB], e->grad[JAIDE_PARAM_TTAB], e->xstack,
                                                   e->logdet, P, e->dyvec);
        if (!check_cuda(cudaGetLastError(), "k_layer_backward")) return 1;
    }
    k_add_in_place<<<64, 256>>>(e->dx0, e->dyvec, (size_t)P * d);
    if (!check_cuda(cudaGetLastError(), "k_add_in_place")) return 1;
    k_input_backward<<<P, 256>>>(e->d_token, e->d_role, e->d_dist, e->x0, e->inv, e->dx0, e->grad[JAIDE_PARAM_EMB],
                                 e->grad[JAIDE_PARAM_EDIST], e->grad[JAIDE_PARAM_EROLE], e->hbuf);
    if (!check_cuda(cudaGetLastError(), "k_input_backward")) return 1;
    phase_end(e, JAIDE_PHASE_BACKWARD);
    if (!gemm_atb(e->blas, m, d, (int)P, e->memdense, e->hbuf, e->grad[JAIDE_PARAM_WMEM], 1.0f, 1.0f)) return 1;
    phase_begin(e, JAIDE_PHASE_REDUCE);
    float *grad_sumsq = e->host_nll + 3 * P;
    if (!check_cuda(cudaMemset(grad_sumsq, 0, sizeof(float)), "grad sumsq clear")) return 1;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (e->span_len[i] == 0 || i == JAIDE_PARAM_WLAT) continue;
        k_sumsq<<<64, 256>>>(e->grad[i], e->span_len[i], grad_sumsq);
    }
    if (!check_cuda(cudaGetLastError(), "k_sumsq")) return 1;
    float host_sumsq = 0.0f;
    if (!check_cuda(cudaMemcpy(&host_sumsq, grad_sumsq, sizeof(float), cudaMemcpyDeviceToHost), "grad sumsq read")) return 1;
    float count = 0.0f;
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) count += (float)e->span_len[i];
    const float norm = sqrtf(host_sumsq);
    const float rms = count > 0.0f ? norm / sqrtf(count) : 0.0f;
    if (rms > e->opt_clip && rms > 0.0f) {
        const float scale = e->opt_clip / rms;
        for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
            if (e->span_len[i] == 0 || i == JAIDE_PARAM_WLAT) continue;
            k_scale_grads<<<64, 256>>>(e->grad[i], e->span_len[i], scale);
        }
        if (!check_cuda(cudaGetLastError(), "k_scale_grads")) return 1;
    }
    phase_end(e, JAIDE_PHASE_REDUCE);
    phase_begin(e, JAIDE_PHASE_SFD);
    e->opt_steps += 1;
    const float opt_bias = 1.0f - powf(e->opt_decay, (float)e->opt_steps);
    for (int i = 0; i < JAIDE_PARAM_COUNT; ++i) {
        if (i == JAIDE_PARAM_WLAT || e->fish_count[i] == 0) continue;
        const int block = (int)e->fish_block[i];
        const uint32_t blocks = e->fish_count[i];
        const uint32_t threads = 128;
        const uint32_t grid = (blocks + threads - 1) / threads;
        k_sfd_step<<<grid, threads>>>(e->param[i], e->grad[i], e->mom[i], e->fish[i], e->opt_scratch, block, (int)blocks,
                                      e->opt_decay, e->opt_mom, e->opt_damp, opt_bias, e->opt_trust, lr, weight_decay);
        if (!check_cuda(cudaGetLastError(), "k_sfd_step")) return 1;
    }
    if (!check_cuda(cudaDeviceSynchronize(), "step sync")) return 1;
    phase_end(e, JAIDE_PHASE_SFD);
    phase_flush(e);
    if (stats != nullptr) {
        float *sums = e->host_nll;
        if (!check_cuda(cudaMemset(sums, 0, 2 * sizeof(float)), "stats clear")) return 1;
        k_sum2<<<64, 256>>>(e->nll, e->nll + P, P, sums);
        if (!check_cuda(cudaGetLastError(), "k_sum2")) return 1;
        float host_sums[2] = {0.0f, 0.0f};
        if (!check_cuda(cudaMemcpy(host_sums, sums, sizeof(host_sums), cudaMemcpyDeviceToHost), "stats read")) return 1;
        stats->nll = P > 0 ? host_sums[0] / (float)P : 0.0f;
        stats->grad_norm = rms;
        stats->logdet = 0.0f;
        stats->positions = P;
    }
    return 0;
}

int jaide_cuda_phase_times(void *engine, float *out, uint32_t count) {
    Engine *e = engine_from(engine);
    if (e == nullptr || out == nullptr) return 1;
    for (uint32_t i = 0; i < count && i < JAIDE_PHASE_COUNT; ++i) out[i] = e->phase_ms[i];
    return 0;
}

const char *jaide_cuda_last_error(void) {
    static thread_local char buffer[256];
    cudaError_t err = cudaGetLastError();
    const char *message = cudaGetErrorString(err);
    std::snprintf(buffer, sizeof(buffer), "%s", message);
    return buffer;
}

}
