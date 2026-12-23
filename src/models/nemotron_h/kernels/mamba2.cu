// src/models/nemotron_h/kernels/mamba2.cu - CUDA kernels for the Nemotron-H Mamba2 mixer core.
//
// Three kernels, all float32 in / float32 state out:
//
//   conv1d_silu_kernel   one thread per (batch, channel), walking the sequence in order; the conv window lives
//                        in K registers and is written back once, so a prompt and a decode token use one kernel
//                        and the state is never read/written per token.
//   selective_scan_kernel one block per (batch, head, head_dim); the dstate elements of that block's state row
//                        are spread over 128 threads (up to 8 per thread) and stay in registers for the whole
//                        sequence.  Every token sums s*C over dstate with a block reduction and adds D*x.
//   gated_rmsnorm_kernel one block per (row, 512-channel group); u = y*silu(z) goes to dynamic shared memory,
//                        the sum of squares is reduced across the block, then out = u*rstd*weight.  Shared memory
//                        makes the in-place out == y case safe.
//
// These are correctness-first kernels covering the full 2688-wide geometry (see the parity test for timings).
// A production path would fuse conv+scan, process head_dim per block to reuse B/C, and cast parameters once at
// load; see README.md.
#include "mamba2_cuda.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>

namespace stralith::models::nemotron_h::mamba2 {
namespace {

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

/// Softplus with the same x > 20 shortcut as mamba_ssm's Triton kernel (there softplus(x) == x in float).
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float clamp_f(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/// Sum over a whole block; every thread receives the total.  `warp_sums` is BLOCK/32 floats of shared memory.
/// The trailing barrier lets the same shared scratch be reused on the next loop iteration.
template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float v, float* warp_sums) {
    constexpr int WARPS = BLOCK / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) total += warp_sums[w];
    __syncthreads();
    return total;
}

// ---------------------------------------------------------------------------------------------
// conv1d + bias + SiLU
// ---------------------------------------------------------------------------------------------

constexpr int kConvThreads = 256;

__global__ void conv1d_silu_kernel(const float* __restrict__ xbc, int xbc_stride,
                                   const float* __restrict__ weight, const float* __restrict__ bias,
                                   float* __restrict__ y, int y_stride, float* __restrict__ conv_state,
                                   int batch, int seq, int conv_dim, int conv_kernel) {
    const int c = blockIdx.x * kConvThreads + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= conv_dim || b >= batch) return;

    // On entry state[c][0..K-1] = x[t-K]..x[t-1].  Each token shifts left, appends its own input, and dots the
    // resulting window [x[t-K+1]..x[t]] with weight[c][0..K-1] (weight 0 = oldest tap).  After the last token the
    // state holds the last K inputs, the same window HF's conv_states holds.
    const float* wc = weight + static_cast<std::size_t>(c) * conv_kernel;
    float* st = conv_state + (static_cast<std::size_t>(b) * conv_dim + c) * conv_kernel;
    float w[kCudaMaxConvKernel];
    float s[kCudaMaxConvKernel];
#pragma unroll
    for (int k = 0; k < kCudaMaxConvKernel; ++k) {
        w[k] = (k < conv_kernel) ? wc[k] : 0.0f;
        s[k] = (k < conv_kernel) ? st[k] : 0.0f;
    }
    const float bias_c = bias ? bias[c] : 0.0f;

    for (int t = 0; t < seq; ++t) {
        const std::size_t row = static_cast<std::size_t>(b) * seq + t;
        const float xnew = xbc[row * xbc_stride + c];
        // slide left and append the current input: this IS the window for token t
#pragma unroll
        for (int k = 0; k < kCudaMaxConvKernel - 1; ++k) {
            if (k + 1 < conv_kernel) s[k] = s[k + 1];
        }
        s[conv_kernel - 1] = xnew;
        float acc = bias_c;
#pragma unroll
        for (int k = 0; k < kCudaMaxConvKernel; ++k) {
            if (k < conv_kernel) acc += w[k] * s[k];
        }
        y[row * y_stride + c] = silu_f(acc);
    }
#pragma unroll
    for (int k = 0; k < kCudaMaxConvKernel; ++k) {
        if (k < conv_kernel) st[k] = s[k];
    }
}

// ---------------------------------------------------------------------------------------------
// selective scan
// ---------------------------------------------------------------------------------------------

__global__ void selective_scan_kernel(const float* __restrict__ x, int x_stride,
                                      const float* __restrict__ b, int b_stride,
                                      const float* __restrict__ c, int c_stride,
                                      const float* __restrict__ dt_raw, int dt_stride,
                                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                      const float* __restrict__ d, float* __restrict__ y, int y_stride,
                                      float* __restrict__ ssm_state, float* __restrict__ dt_debug, int batch,
                                      int seq, int nheads, int head_dim, int dstate, int ngroups, float dt_min,
                                      float dt_max) {
    const int p = blockIdx.z;  // head_dim
    const int h = blockIdx.y;  // head
    const int bi = blockIdx.x; // batch
    if (bi >= batch || h >= nheads || p >= head_dim) return;
    const int tid = threadIdx.x;

    const int hpg = nheads / ngroups;
    const int g = h / hpg;  // Mamba2 head -> group map: contiguous blocks of heads share B/C.
    const std::size_t state_base =
        ((static_cast<std::size_t>(bi) * nheads + h) * head_dim + p) * dstate;
    const int nitems = (dstate + kCudaScanThreads - 1) / kCudaScanThreads;

    float s[kCudaMaxDstate / kCudaScanThreads];
#pragma unroll
    for (int i = 0; i < kCudaMaxDstate / kCudaScanThreads; ++i) {
        const int n = tid + i * kCudaScanThreads;
        s[i] = (i < nitems && n < dstate) ? ssm_state[state_base + n] : 0.0f;
    }

    const float A = -expf(a_log[h]);
    const float dt_b = dt_bias[h];
    const float Dh = d[h];
    __shared__ float warp_sums[kCudaScanThreads / 32];

    for (int t = 0; t < seq; ++t) {
        const std::size_t row = static_cast<std::size_t>(bi) * seq + t;
        const float xv = x[row * x_stride + h * head_dim + p];
        const float dt = clamp_f(softplus_f(dt_raw[row * dt_stride + h] + dt_b), dt_min, dt_max);
        if (dt_debug && p == 0 && tid == 0) dt_debug[row * nheads + h] = dt;
        const float dA = expf(dt * A);
        const float* Bg = b + row * b_stride + static_cast<std::size_t>(g) * dstate;
        const float* Cg = c + row * c_stride + static_cast<std::size_t>(g) * dstate;

        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kCudaMaxDstate / kCudaScanThreads; ++i) {
            if (i < nitems) {
                const int n = tid + i * kCudaScanThreads;
                if (n < dstate) {
                    s[i] = s[i] * dA + (dt * Bg[n]) * xv;
                    partial += s[i] * Cg[n];
                }
            }
        }
        const float total = block_reduce_sum<kCudaScanThreads>(partial, warp_sums);
        if (tid == 0) y[row * y_stride + h * head_dim + p] = total + Dh * xv;
    }

#pragma unroll
    for (int i = 0; i < kCudaMaxDstate / kCudaScanThreads; ++i) {
        const int n = tid + i * kCudaScanThreads;
        if (i < nitems && n < dstate) ssm_state[state_base + n] = s[i];
    }
}

// ---------------------------------------------------------------------------------------------
// gated group RMSNorm (norm_before_gate = false)
// ---------------------------------------------------------------------------------------------

constexpr int kNormThreads = 128;

__global__ void gated_rmsnorm_kernel(const float* __restrict__ y, int y_stride,
                                     const float* __restrict__ gate, int gate_stride,
                                     const float* __restrict__ weight, float* __restrict__ out, int out_stride,
                                     int ngroups, int group_size, float eps) {
    const int rg = blockIdx.x;
    const int row = rg / ngroups;
    const int g = rg - row * ngroups;
    const int base = g * group_size;
    __shared__ float warp_sums[kNormThreads / 32];
    extern __shared__ float u[];

    const std::size_t ybase = static_cast<std::size_t>(row) * y_stride + base;
    const std::size_t gbase = static_cast<std::size_t>(row) * gate_stride + base;
    float sumsq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += kNormThreads) {
        // gate BEFORE the norm: u = y * silu(z)
        const float uv = y[ybase + i] * silu_f(gate[gbase + i]);
        u[i] = uv;
        sumsq += uv * uv;
    }
    const float total = block_reduce_sum<kNormThreads>(sumsq, warp_sums);
    const float rstd = 1.0f / sqrtf(total / static_cast<float>(group_size) + eps);
    const std::size_t obase = static_cast<std::size_t>(row) * out_stride + base;
    for (int i = threadIdx.x; i < group_size; i += kNormThreads) {
        out[obase + i] = u[i] * rstd * weight[base + i];
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// launchers
// ---------------------------------------------------------------------------------------------

cudaError_t reset_state_cuda(float* conv_state, float* ssm_state, int batch, const Dims& dims,
                             cudaStream_t stream) {
    if (!dims.valid() || batch <= 0 || !conv_state || !ssm_state) return cudaErrorInvalidValue;
    cudaError_t err = cudaMemsetAsync(conv_state, 0, conv_state_floats(batch, dims) * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    return cudaMemsetAsync(ssm_state, 0, ssm_state_floats(batch, dims) * sizeof(float), stream);
}

cudaError_t conv1d_silu_cuda(const Conv1dArgs& args, const Dims& dims, cudaStream_t stream) {
    if (!dims.valid() || args.batch <= 0 || args.seq <= 0) return cudaErrorInvalidValue;
    if (dims.conv_kernel > kCudaMaxConvKernel) return cudaErrorInvalidValue;
    if (!args.xbc || !args.weight || !args.y || !args.conv_state) return cudaErrorInvalidValue;
    const int conv_dim = dims.conv_dim();
    const int K = dims.conv_kernel;
    const int xbc_stride = stride_or(args.xbc_stride, conv_dim);
    const int y_stride = stride_or(args.y_stride, conv_dim);
    const dim3 grid((conv_dim + kConvThreads - 1) / kConvThreads, args.batch);
    conv1d_silu_kernel<<<grid, kConvThreads, 0, stream>>>(args.xbc, xbc_stride, args.weight, args.bias, args.y,
                                                          y_stride, args.conv_state, args.batch, args.seq,
                                                          conv_dim, K);
    return cudaGetLastError();
}

cudaError_t selective_scan_cuda(const ScanArgs& args, const Dims& dims, cudaStream_t stream) {
    if (!dims.valid() || args.batch <= 0 || args.seq <= 0) return cudaErrorInvalidValue;
    if (dims.dstate > kCudaMaxDstate) return cudaErrorInvalidValue;
    if (!args.x || !args.b || !args.c || !args.dt || !args.a_log || !args.dt_bias || !args.d || !args.y ||
        !args.ssm_state)
        return cudaErrorInvalidValue;
    const int inter = dims.intermediate();
    const int x_stride = stride_or(args.x_stride, inter);
    const int b_stride = stride_or(args.b_stride, dims.ngroups * dims.dstate);
    const int c_stride = stride_or(args.c_stride, dims.ngroups * dims.dstate);
    const int dt_stride = stride_or(args.dt_stride, dims.nheads);
    const int y_stride = stride_or(args.y_stride, inter);
    // One block per (batch, head, head_dim); blockDim == kCudaScanThreads is assumed by the reduction.
    const dim3 grid(args.batch, dims.nheads, dims.head_dim);
    selective_scan_kernel<<<grid, kCudaScanThreads, 0, stream>>>(
        args.x, x_stride, args.b, b_stride, args.c, c_stride, args.dt, dt_stride, args.a_log, args.dt_bias,
        args.d, args.y, y_stride, args.ssm_state, args.dt_debug, args.batch, args.seq, dims.nheads,
        dims.head_dim, dims.dstate, dims.ngroups, dims.dt_min, dims.dt_max);
    return cudaGetLastError();
}

cudaError_t gated_rmsnorm_cuda(const GatedNormArgs& args, int width, int group_size, float eps,
                               cudaStream_t stream) {
    if (width <= 0 || group_size <= 0 || width % group_size != 0 || args.rows < 0) return cudaErrorInvalidValue;
    if (group_size > kCudaMaxNormGroup) return cudaErrorInvalidValue;
    if (args.rows == 0) return cudaSuccess;
    if (!args.y || !args.gate || !args.weight || !args.out) return cudaErrorInvalidValue;
    const int ngroups = width / group_size;
    const int y_stride = stride_or(args.y_stride, width);
    const int gate_stride = stride_or(args.gate_stride, width);
    const int out_stride = stride_or(args.out_stride, width);
    const dim3 grid(static_cast<unsigned>(args.rows) * static_cast<unsigned>(ngroups));
    const std::size_t smem = static_cast<std::size_t>(group_size) * sizeof(float);
    gated_rmsnorm_kernel<<<grid, kNormThreads, smem, stream>>>(args.y, y_stride, args.gate, gate_stride,
                                                              args.weight, args.out, out_stride, ngroups,
                                                              group_size, eps);
    return cudaGetLastError();
}

cudaError_t mixer_cuda(const MixerArgs& args, const Dims& dims, const MixerParams& params,
                       cudaStream_t stream) {
    if (!dims.valid() || args.batch <= 0 || args.seq <= 0) return cudaErrorInvalidValue;
    if (!args.projected || !args.conv_workspace || !args.out_norm || !args.conv_state || !args.ssm_state)
        return cudaErrorInvalidValue;
    if (!params.conv_weight || !params.dt_bias || !params.a_log || !params.d || !params.norm_weight)
        return cudaErrorInvalidValue;
    const int proj_stride = stride_or(args.projected_stride, dims.projected_dim());
    const int out_stride = stride_or(args.out_stride, dims.intermediate());
    const int conv_dim = dims.conv_dim();

    // 1. conv1d + SiLU on xBC = projected[xbc_offset..] into the packed scratch buffer.
    Conv1dArgs ca;
    ca.xbc = args.projected + dims.xbc_offset();
    ca.xbc_stride = proj_stride;
    ca.weight = params.conv_weight;
    ca.bias = params.conv_bias;
    ca.y = args.conv_workspace;
    ca.y_stride = conv_dim;
    ca.conv_state = args.conv_state;
    ca.batch = args.batch;
    ca.seq = args.seq;
    cudaError_t err = conv1d_silu_cuda(ca, dims, stream);
    if (err != cudaSuccess) return err;

    // 2. selective scan: x/B/C are slices of the scratch row, dt is the tail of the projected row.
    ScanArgs sa;
    sa.x = args.conv_workspace + dims.x_offset();
    sa.x_stride = conv_dim;
    sa.b = args.conv_workspace + dims.b_offset();
    sa.b_stride = conv_dim;
    sa.c = args.conv_workspace + dims.c_offset();
    sa.c_stride = conv_dim;
    sa.dt = args.projected + dims.dt_offset();
    sa.dt_stride = proj_stride;
    sa.a_log = params.a_log;
    sa.dt_bias = params.dt_bias;
    sa.d = params.d;
    sa.y = args.out_norm;
    sa.y_stride = out_stride;
    sa.ssm_state = args.ssm_state;
    sa.batch = args.batch;
    sa.seq = args.seq;
    err = selective_scan_cuda(sa, dims, stream);
    if (err != cudaSuccess) return err;

    // 3. gated group RMSNorm in place on the scan output; z is the head of the projected row.
    GatedNormArgs na;
    na.y = args.out_norm;
    na.y_stride = out_stride;
    na.gate = args.projected + dims.z_offset();
    na.gate_stride = proj_stride;
    na.weight = params.norm_weight;
    na.out = args.out_norm;
    na.out_stride = out_stride;
    na.rows = args.batch * args.seq;
    return gated_rmsnorm_cuda(na, dims.intermediate(), dims.group_size(), params.eps, stream);
}

}  // namespace stralith::models::nemotron_h::mamba2
