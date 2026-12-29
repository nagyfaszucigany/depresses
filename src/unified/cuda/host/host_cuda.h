#pragma once

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ucontext.h>
#include <vector>

typedef int cudaError_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cublasMath_t;
typedef void *cublasHandle_t;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};

enum {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_PEDANTIC_MATH = 2,
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
    CUBLAS_DEFAULT_MATH = 0,
    CUBLAS_TF32_TENSOR_OP_MATH = 3
};

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8
};

struct uint3 {
    unsigned int x, y, z;
};

struct dim3 {
    unsigned int x, y, z;
    explicit dim3(unsigned int a = 1, unsigned int b = 1, unsigned int c = 1) : x(a), y(b), z(c) {}
};

struct host_event {
    std::chrono::steady_clock::time_point at;
};

typedef host_event *cudaEvent_t;

static uint3 threadIdx = {0, 0, 0};
static uint3 blockIdx = {0, 0, 0};
static uint3 blockDim = {1, 1, 1};
static uint3 gridDim = {1, 1, 1};

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() ::hostrt::sync_point()
#define cudaMemcpyToSymbol(symbol, src, count) \
    do {                                       \
        std::memcpy((void *)&(symbol), (src), (count)); \
    } while (0)

namespace hostrt {

constexpr size_t kStackBytes = 192 * 1024;

struct slot {
    ucontext_t ctx;
    bool done;
    bool live;
};

inline std::vector<slot> &slots() {
    static std::vector<slot> table;
    return table;
}

inline std::vector<unsigned char> &stacks() {
    static std::vector<unsigned char> arena;
    return arena;
}

inline ucontext_t &scheduler() {
    static ucontext_t ctx;
    return ctx;
}

inline int &current() {
    static int tid = -1;
    return tid;
}

inline void (*&task())(void *) {
    static void (*fn)(void *) = nullptr;
    return fn;
}

inline void *&task_arg() {
    static void *arg = nullptr;
    return arg;
}

inline float *&dynamic_smem() {
    static float *arena = nullptr;
    return arena;
}

inline void sync_point() {
    int tid = current();
    if (tid < 0) return;
    swapcontext(&slots()[(size_t)tid].ctx, &scheduler());
}

inline void trampoline() {
    int tid = current();
    threadIdx.x = (unsigned int)tid;
    threadIdx.y = 0;
    threadIdx.z = 0;
    task()(task_arg());
    slots()[(size_t)tid].done = true;
    swapcontext(&slots()[(size_t)tid].ctx, &scheduler());
}

inline void ensure_threads(unsigned int count) {
    if (slots().size() >= count) return;
    slots().resize(count);
    stacks().resize((size_t)count * kStackBytes);
}

inline void run_block(unsigned int count) {
    for (unsigned int i = 0; i < count; ++i) {
        slot &s = slots()[(size_t)i];
        s.done = false;
        s.live = true;
        getcontext(&s.ctx);
        s.ctx.uc_stack.ss_sp = stacks().data() + (size_t)i * kStackBytes;
        s.ctx.uc_stack.ss_size = kStackBytes;
        s.ctx.uc_link = &scheduler();
        makecontext(&s.ctx, (void (*)())trampoline, 0);
    }
    unsigned int remaining = count;
    while (remaining > 0) {
        for (unsigned int i = 0; i < count; ++i) {
            if (slots()[(size_t)i].done) continue;
            current() = (int)i;
            swapcontext(&scheduler(), &slots()[(size_t)i].ctx);
        }
        remaining = 0;
        for (unsigned int i = 0; i < count; ++i) {
            if (!slots()[(size_t)i].done) remaining++;
        }
    }
    current() = -1;
}

struct extents {
    unsigned int x, y, z;
};

inline extents as_extents(unsigned int value) { return {value, 1, 1}; }
inline extents as_extents(int value) { return {(unsigned int)value, 1, 1}; }
inline extents as_extents(unsigned long value) { return {(unsigned int)value, 1, 1}; }
inline extents as_extents(dim3 value) { return {value.x, value.y, value.z}; }

template <typename Fn>
inline void launch(unsigned int grid_x, unsigned int grid_y, unsigned int grid_z, unsigned int block, size_t smem,
                   Fn fn) {
    std::vector<unsigned char> arena(smem == 0 ? sizeof(float) : smem);
    dynamic_smem() = (float *)arena.data();
    ensure_threads(block);
    blockDim.x = block;
    blockDim.y = 1;
    blockDim.z = 1;
    gridDim.x = grid_x;
    gridDim.y = grid_y;
    gridDim.z = grid_z;
    task() = *[](void *p) { (*static_cast<Fn *>(p))(); };
    task_arg() = (void *)&fn;
    for (unsigned int bz = 0; bz < grid_z; ++bz) {
        for (unsigned int by = 0; by < grid_y; ++by) {
            for (unsigned int bx = 0; bx < grid_x; ++bx) {
                blockIdx.x = bx;
                blockIdx.y = by;
                blockIdx.z = bz;
                run_block(block);
            }
        }
    }
    task() = nullptr;
    task_arg() = nullptr;
    dynamic_smem() = nullptr;
}

}  // namespace hostrt

template <typename G, typename B, typename Fn, typename... Args>
inline void jaide_launch(G grid, B block, size_t smem, Fn fn, Args... args) {
    auto call = [&]() { fn(args...); };
    const hostrt::extents g = hostrt::as_extents(grid);
    const hostrt::extents b = hostrt::as_extents(block);
    hostrt::launch(g.x, g.y, g.z, b.x, smem, call);
}

inline cudaError_t cudaMalloc(void **ptr, size_t bytes) {
    *ptr = std::malloc(bytes == 0 ? 1 : bytes);
    return *ptr == nullptr ? 1 : 0;
}

inline cudaError_t cudaFree(void *ptr) {
    std::free(ptr);
    return 0;
}

inline cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind) {
    std::memcpy(dst, src, bytes);
    return 0;
}

inline cudaError_t cudaMemset(void *dst, int value, size_t bytes) {
    std::memset(dst, value, bytes);
    return 0;
}

inline cudaError_t cudaDeviceSynchronize(void) { return 0; }
inline cudaError_t cudaGetLastError(void) { return 0; }
inline cudaError_t cudaPeekAtLastError(void) { return 0; }
inline cudaError_t cudaFuncSetAttribute(const void *, int, int) { return 0; }
inline const char *cudaGetErrorString(cudaError_t) { return "host emulation: success"; }

inline cudaError_t cudaEventCreate(cudaEvent_t *event) {
    *event = new host_event();
    return 0;
}

inline cudaError_t cudaEventRecord(cudaEvent_t event) {
    if (event != nullptr) event->at = std::chrono::steady_clock::now();
    return 0;
}

inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }

inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t stop) {
    if (ms == nullptr || start == nullptr || stop == nullptr) return 1;
    const std::chrono::duration<float, std::milli> gap = stop->at - start->at;
    *ms = gap.count();
    return 0;
}

inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    delete event;
    return 0;
}

inline cublasStatus_t cublasCreate(cublasHandle_t *handle) {
    *handle = (cublasHandle_t)1;
    return 0;
}

inline cublasStatus_t cublasDestroy(cublasHandle_t) { return 0; }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t, cublasMath_t) { return 0; }

inline cublasStatus_t cublasSgemm(cublasHandle_t, cublasOperation_t op_a, cublasOperation_t op_b, int m, int n, int k,
                                  const float *alpha, const float *a, int lda, const float *b, int ldb,
                                  const float *beta, float *c, int ldc) {
    const float scale_a = alpha == nullptr ? 1.0f : *alpha;
    const float scale_b = beta == nullptr ? 0.0f : *beta;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int inner = 0; inner < k; ++inner) {
                const double av = op_a == CUBLAS_OP_N ? a[(size_t)inner * lda + row] : a[(size_t)row * lda + inner];
                const double bv = op_b == CUBLAS_OP_N ? b[(size_t)col * ldb + inner] : b[(size_t)inner * ldb + col];
                acc += av * bv;
            }
            const size_t at = (size_t)col * ldc + row;
            c[at] = (float)(scale_a * acc) + (scale_b == 0.0f ? 0.0f : scale_b * c[at]);
        }
    }
    return 0;
}

using std::isfinite;
using std::isinf;
using std::isnan;

inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __log2f(float x) { return std::log2(x); }
inline float __powf(float x, float y) { return std::pow(x, y); }
inline float __fdividef(float x, float y) { return x / y; }
inline float __sinf(float x) { return std::sin(x); }
inline float __cosf(float x) { return std::cos(x); }
inline float __saturatef(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }

inline float atomicAdd(float *address, float value) {
    *address += value;
    return *address;
}

inline int atomicAdd(int *address, int value) {
    *address += value;
    return *address;
}

inline unsigned int atomicAdd(unsigned int *address, unsigned int value) {
    *address += value;
    return *address;
}

inline unsigned long long atomicAdd(unsigned long long *address, unsigned long long value) {
    *address += value;
    return *address;
}

inline int atomicCAS(int *address, int compare, int value) {
    int old = *address;
    if (old == compare) *address = value;
    return old;
}

inline unsigned int atomicCAS(unsigned int *address, unsigned int compare, unsigned int value) {
    unsigned int old = *address;
    if (old == compare) *address = value;
    return old;
}

inline int atomicMax(int *address, int value) {
    if (value > *address) *address = value;
    return *address;
}

inline int atomicMin(int *address, int value) {
    if (value < *address) *address = value;
    return *address;
}
