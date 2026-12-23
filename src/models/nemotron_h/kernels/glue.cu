// src/models/nemotron_h/kernels/glue.cu - small elementwise/gather kernels for the Nemotron-H session.
#include "models/nemotron_h/kernels/glue.hpp"

#include "stralith/kernels/bf16_bits.hpp"

#include <cuda_fp16.h>

namespace stralith::models::nemotron_h::glue {
namespace {

__global__ void embed_bf16_row_kernel(const uint16_t* __restrict__ table, int32_t token, int n_embd,
                                      float* __restrict__ out) {
    const uint16_t* row = table + (size_t) token * (size_t) n_embd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x)
        out[i] = stralith::kernels::f32_from_bf16(row[i]);
}

__global__ void nope_kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                     uint16_t* __restrict__ kc, uint16_t* __restrict__ vc, int64_t cell, int n,
                                     int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    (void) head_dim;
    const size_t at = (size_t) cell * (size_t) n + (size_t) i;
    kc[at] = __half_as_ushort(__float2half_rn(k[i]));
    vc[at] = __half_as_ushort(__float2half_rn(v[i]));
}

__global__ void relu2_inplace_kernel(float* __restrict__ x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float u = x[i];
        const float r = u > 0.0f ? u : 0.0f;
        x[i] = r * r;
    }
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] += src[i];
}

__global__ void moe_residual_add_kernel(float* __restrict__ hidden, const float* __restrict__ expert_rows,
                                        const float* __restrict__ weights, int k, const float* __restrict__ shared,
                                        int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float sum = shared[i];
        for (int j = 0; j < k; ++j) sum += weights[j] * expert_rows[(size_t) j * (size_t) n + (size_t) i];
        hidden[i] += sum;
    }
}

int blocks(int n, int threads = 256) { return (n + threads - 1) / threads; }

}  // namespace

cudaError_t embed_bf16_row(const uint16_t* table, int32_t token, int n_embd, float* out, cudaStream_t stream) {
    if (n_embd <= 0) return cudaErrorInvalidValue;
    embed_bf16_row_kernel<<<blocks(n_embd), 256, 0, stream>>>(table, token, n_embd, out);
    return cudaGetLastError();
}

cudaError_t nope_kv_store(const float* k, const float* v, uint16_t* k_cache, uint16_t* v_cache, int64_t cell, int n_kv,
                          int head_dim, cudaStream_t stream) {
    const int n = n_kv * head_dim;
    if (n <= 0) return cudaErrorInvalidValue;
    nope_kv_store_kernel<<<blocks(n), 256, 0, stream>>>(k, v, k_cache, v_cache, cell, n, head_dim);
    return cudaGetLastError();
}

cudaError_t relu2_inplace(float* x, int n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    relu2_inplace_kernel<<<blocks(n), 256, 0, stream>>>(x, n);
    return cudaGetLastError();
}

cudaError_t add_inplace(float* dst, const float* src, int n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    add_inplace_kernel<<<blocks(n), 256, 0, stream>>>(dst, src, n);
    return cudaGetLastError();
}

cudaError_t moe_residual_add(float* hidden, const float* expert_rows, const float* weights, int k, const float* shared,
                             int n, cudaStream_t stream) {
    if (n <= 0) return cudaSuccess;
    moe_residual_add_kernel<<<blocks(n), 256, 0, stream>>>(hidden, expert_rows, weights, k, shared, n);
    return cudaGetLastError();
}

}  // namespace stralith::models::nemotron_h::glue
