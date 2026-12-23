// src/models/nemotron_h/kernels/mamba2_cuda.hpp - CUDA entry points for the Nemotron-H Mamba2 mixer core.
//
// The CUDA path mirrors the CPU reference in mamba2_reference.hpp one-for-one (same Dims / MixerParams / argument
// structs, same float32 layouts and head -> group mapping).  All pointers are DEVICE pointers and all weights are
// float32.  There is no in_proj / out_proj here: those are ordinary GEMMs the engine already has.
//
// Naive but correct: one kernel for conv1d+SiLU, one for the selective scan (a prompt of any length and a
// single-token decode are the same kernel; the state is loaded once, kept in registers and stored once), one
// for the gated group RMSNorm.  mixer_cuda() runs the three in order with a caller-provided scratch buffer.
// Nothing in here is tuned for the 2688-wide model; see tests/models/nemotron_h/README.md for the measured timings
// and the list of things a production path would change.
#pragma once

#include "mamba2_reference.hpp"

#include <cuda_runtime_api.h>

namespace stralith::models::nemotron_h::mamba2 {

/// Limits of the naive CUDA kernels; launchers return cudaErrorInvalidValue outside them.
inline constexpr int kCudaMaxConvKernel = 8;   ///< conv_kernel register window
inline constexpr int kCudaScanThreads = 128;   ///< one block per (batch, head, head_dim), threads over dstate
inline constexpr int kCudaMaxDstate = kCudaScanThreads * 8;  ///< up to 8 state elements per thread (1024)
inline constexpr int kCudaMaxNormGroup = 8192; ///< dynamic shared memory for one norm group (32 KiB)

/// cudaMemsetAsync both states to zero.
cudaError_t reset_state_cuda(float* conv_state, float* ssm_state, int batch, const Dims& dims,
                             cudaStream_t stream);

/// Depthwise causal conv1d + bias + SiLU, updating args.conv_state in place.
cudaError_t conv1d_silu_cuda(const Conv1dArgs& args, const Dims& dims, cudaStream_t stream);

/// Selective scan over args.seq tokens, updating args.ssm_state in place; writes the D skip connection.
cudaError_t selective_scan_cuda(const ScanArgs& args, const Dims& dims, cudaStream_t stream);

/// Gated group RMSNorm (norm_before_gate=false).  args.out may alias args.y with the same layout.
cudaError_t gated_rmsnorm_cuda(const GatedNormArgs& args, int width, int group_size, float eps,
                               cudaStream_t stream);

/// The whole mixer core on projected states: conv1d+SiLU -> selective scan -> gated RMSNorm, writing the
/// out_proj input to args.out_norm.  args.conv_workspace is required and holds batch*seq*conv_dim floats.
cudaError_t mixer_cuda(const MixerArgs& args, const Dims& dims, const MixerParams& params,
                       cudaStream_t stream);

}  // namespace stralith::models::nemotron_h::mamba2
