#include "lora.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace stralith {
struct Pair {
    float* a;
    int rank, in, out;
};
// One immutable adapter per worker. Graph replays use the same device addresses.
static Pair pairs[40][4];

bool load(std::string& error) {
    const wchar_t* path = _wgetenv(L"STRALITH_LORA");
    if (!path) return true;
    static bool loaded = false;
    if (loaded) return true;
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    unsigned magic, count;
    auto read = [&](unsigned& n) { return bool(f.read(reinterpret_cast<char*>(&n), 4)); };
    if (!read(magic) || magic != 0x3141524c || !read(count) || !count || count > 40) {
        error = "invalid Stralith LoRA header";
        return false;
    }
    for (unsigned i = 0; i < count; ++i) {
        unsigned l, p, r;
        if (!read(l) || !read(p) || !read(r) || l >= 40 || l % 4 != 3 || p >= 4 || !r || r > 64 || pairs[l][p].a) {
            error = "invalid Stralith LoRA target";
            return false;
        }
        auto& a = pairs[l][p];
        a.rank = r;
        a.in = p == O ? 4096 : 2048;
        a.out = p == Q ? 8192 : p == O ? 2048 : 512;
        std::vector<float> data(r * (a.in + a.out));
        const size_t bytes = data.size() * sizeof(float);
        if (!f.read(reinterpret_cast<char*>(data.data()), bytes) ||
            cudaMalloc(&a.a, bytes) != cudaSuccess ||
            cudaMemcpy(a.a, data.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            error = "Stralith LoRA read or device upload failed";
            return false;
        }
    }
    if (std::getenv("STRALITH_OVERLAY"))
        fprintf(stderr, "[stralith] LoRA overlay active\n");
    loaded = true;
    fprintf(stderr, "[stralith] LoRA loaded: %u projections\n", count);
    return true;
}

bool active(int64_t l, Projection p) { return l >= 0 && l < 40 && pairs[l][p].a; }

// Each block owns one token. Keep Ax in shared memory, then stream B transposed
// across output channels. No cross-stream scratch or allocations during capture.
template<class X, class Y>
__global__ void residual(Pair w, const X* x, Y* y) {
    __shared__ float ax[64];
    const int t = threadIdx.x;
    x += blockIdx.x * w.in;
    y += blockIdx.x * w.out;
    for (int i = t / 32; i < w.rank; i += 8) {
        float sum = 0;
        for (int j = t % 32; j < w.in; j += 32)
            sum += w.a[i * w.in + j] * float(x[j]);
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
        if (t % 32 == 0) ax[i] = sum;
    }
    __syncthreads();
    const float* bt = w.a + w.rank * w.in;
    for (int j = t; j < w.out; j += 256) {
        float value = float(y[j]);
        for (int i = 0; i < w.rank; ++i) value += bt[i * w.out + j] * ax[i];
        y[j] = Y(value);
    }
}

template<class X, class Y>
void launch(int64_t l, Projection p, const X* x, Y* y, int64_t rows, void* stream) {
    if (active(l, p))
        residual<<<unsigned(rows), 256, 0, (cudaStream_t)stream>>>(pairs[l][p], x, y);
}
void add(int64_t l, Projection p, const float* x, float* y, int64_t rows, void* s) {
    launch(l, p, x, y, rows, s);
}
void add(int64_t l, Projection p, const uint16_t* x, float* y, int64_t rows, void* s) {
    launch(l, p, (const __half*)x, y, rows, s);
}
void add(int64_t l, Projection p, const uint16_t* x, uint16_t* y, int64_t rows, void* s) {
    launch(l, p, (const __half*)x, (__nv_bfloat16*)y, rows, s);
}
}
