#ifndef JAIDE_UNIFIED_CUDA_KERNELS_H
#define JAIDE_UNIFIED_CUDA_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t vocab;
    uint32_t dim;
    uint32_t layers;
    uint32_t banks;
    uint32_t knots;
    uint32_t latent;
    uint32_t slots;
    uint32_t dist_buckets;
    uint32_t roles;
    uint32_t window;
    float s_lo;
    float s_hi;
    float t_lo;
    float t_hi;
    float mid_weight;
    float vol_weight;
    float assistant_weight;
    float context_weight;
} jaide_config;

typedef struct {
    uint32_t token;
    uint32_t target;
    uint32_t role;
    uint32_t bank;
    uint32_t dist;
    float weight;
} jaide_meta;

typedef struct {
    float nll;
    float grad_norm;
    float logdet;
    uint32_t positions;
} jaide_step_stats;

enum {
    JAIDE_PARAM_EMB = 0,
    JAIDE_PARAM_CODEBOOK = 1,
    JAIDE_PARAM_CODEBOOK_BIAS = 2,
    JAIDE_PARAM_WOUT = 3,
    JAIDE_PARAM_WMEM = 4,
    JAIDE_PARAM_WMID0 = 5,
    JAIDE_PARAM_WMID1 = 6,
    JAIDE_PARAM_WLAT = 7,
    JAIDE_PARAM_EDIST = 8,
    JAIDE_PARAM_EROLE = 9,
    JAIDE_PARAM_STAB = 10,
    JAIDE_PARAM_TTAB = 11,
    JAIDE_PARAM_COUNT = 12
};

uint64_t jaide_cuda_param_count(const jaide_config *config);
uint64_t jaide_cuda_param_offset(const jaide_config *config, int which);
uint64_t jaide_cuda_activation_bytes(const jaide_config *config, uint32_t positions);

int jaide_cuda_create(const jaide_config *config, uint64_t seed, int precision, uint32_t positions, void **engine);
void jaide_cuda_destroy(void *engine);
int jaide_cuda_resize(void *engine, uint32_t positions);
int jaide_cuda_set_params(void *engine, const float *host, uint64_t count);
int jaide_cuda_get_params(void *engine, float *host, uint64_t count);
int jaide_cuda_set_optimizer(void *engine, float decay, float mom, float damp, float trust, float clip);
int jaide_cuda_set_index(void *engine, const uint32_t *perm, const uint32_t *perm_inv, const uint32_t *src_s, const uint32_t *src_t);
int jaide_cuda_set_batch(void *engine, const jaide_meta *meta, const uint32_t *mem_index, const float *mem_value, uint32_t mem_stride, uint32_t positions);
int jaide_cuda_forward(void *engine, float *logits_out, uint32_t logit_stride, uint32_t logit_count, float *latent_out, uint32_t latent_stride);
int jaide_cuda_step(void *engine, float lr, float weight_decay, jaide_step_stats *stats);
int jaide_cuda_check_finite(void *engine, float *bad);
int jaide_cuda_sync(void);
int jaide_cuda_phase_times(void *engine, float *out, uint32_t count);

enum {
    JAIDE_PHASE_ASSEMBLE = 0,
    JAIDE_PHASE_STACK = 1,
    JAIDE_PHASE_GEMM = 2,
    JAIDE_PHASE_HEAD = 3,
    JAIDE_PHASE_BACKWARD = 4,
    JAIDE_PHASE_REDUCE = 5,
    JAIDE_PHASE_SFD = 6,
    JAIDE_PHASE_COUNT = 7
};

const char *jaide_cuda_last_error(void);

#ifdef __cplusplus
}
#endif

#endif
