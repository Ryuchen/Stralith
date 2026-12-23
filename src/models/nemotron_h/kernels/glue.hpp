// src/models/nemotron_h/kernels/glue.hpp - the small kernels Nemotron-H's session needs besides the shared GEMMs, GQA
// attention, router, sampler and the Mamba2 mixer core: embedding gather, NoPE KV append, ReLU^2 and the residual adds.
#pragma once

#include <cstdint>

#include <cuda_runtime_api.h>

namespace stralith::models::nemotron_h::glue {

/// out[i] = f32(table[token * n_embd + i]); the table is BF16 rows of n_embd values (device memory).
cudaError_t embed_bf16_row(const uint16_t* table, int32_t token, int n_embd, float* out, cudaStream_t stream);

/// Store one token's K and V (fp32, [n_kv][head_dim]) as fp16 at cache cell `cell`; both caches are [cell][n_kv][head_dim].
cudaError_t nope_kv_store(const float* k, const float* v, uint16_t* k_cache, uint16_t* v_cache, int64_t cell, int n_kv,
                          int head_dim, cudaStream_t stream);

/// x[i] = relu(x[i])^2.
cudaError_t relu2_inplace(float* x, int n, cudaStream_t stream);

/// dst[i] += src[i].
cudaError_t add_inplace(float* dst, const float* src, int n, cudaStream_t stream);

/// hidden[i] += shared[i] + sum_{j < k} weights[j] * expert_rows[j * n + i].  `weights` is device memory [k].
cudaError_t moe_residual_add(float* hidden, const float* expert_rows, const float* weights, int k, const float* shared,
                             int n, cudaStream_t stream);

}  // namespace stralith::models::nemotron_h::glue
