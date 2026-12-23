// src/models/nemotron_h/kernels/mamba2_reference.hpp - the standalone Mamba2 mixer core for Nemotron-H.
//
// Scope: the non-projection part of NemotronHMamba2Mixer (modeling_nemotron_h.py, "torch_forward"):
//
//   1. gated projection layout     [z (intermediate) | xBC (conv_dim) | dt (nheads)]
//                                  xBC = [x (intermediate) | B (ngroups*dstate) | C (ngroups*dstate)]
//   2. depthwise causal conv1d (kernel K, groups = conv_dim, bias, left padding K-1) + SiLU
//   3. selective state-space recurrence (per batch/head/head_dim/state)
//   4. gated group RMSNorm:  out = rms_norm(x * silu(z)) * weight   (norm_before_gate = False)
//   5. the out_proj input (the tensor handed to self.out_proj)
// plus, for the CPU reference only, the in_proj / out_proj GEMMs so the whole mixer can be compared
// end-to-end.  The engine's in_proj / out_proj are ordinary GEMMs and are not part of the CUDA core here.
//
// Mathematics (all float32; b = batch, t = token, h = head, p = head_dim, n = dstate, g = group):
//
//   g(h)  = h / (nheads / ngroups)                 <-- Mamba2: contiguous head blocks share a B/C group
//   conv  window_t = [x[t-K+1] .. x[t]]            (stored state; zero-padded before token 0)
//         yc[c]    = silu(bias[c] + sum_{k=0..K-1} w[c,k] * window_t[k])  (w[c,0] = oldest tap, w[c,K-1] = current)
//   dt    = clamp(softplus(dt_raw[b,t,h] + dt_bias[h]), time_step_limit[0], time_step_limit[1])
//   A     = -exp(A_log[h])
//   dA    = exp(dt * A)
//   S     = S * dA + (dt * B[b,t,g,n]) * x[b,t,h,p]          (state is (b, h, p, n), float32)
//   y     = sum_n S * C[b,t,g,n] + D[h] * x[b,t,h,p]
//   out   = y * silu(z)                                      (gate first: norm_before_gate=False)
//   norm  = out / sqrt(mean_group(out^2) + eps) * norm_weight
//
// The HF Nemotron-H `torch_forward` prompt branch writes `B.repeat(1, 1, nheads // ngroups, 1)` which maps
// head h to group h % ngroups; its own cached single-token branch (expand), its fast path
// (mamba_chunk_scan_combined / selective_state_update) and mamba_ssm all map head h to group h / (nheads/ngroups).
// The h % ngroups prompt branch is an HF slow-path bug: it disagrees with the same class's decode branch and
// with the kernels the checkpoint was trained with.  This file implements the normative h / (nheads/ngroups)
// map only.  See tests/models/nemotron_h/README.md for the measured difference.
//
// Memory layouts (all float32, row-major, batch outermost):
//
//   projected    (batch, seq, projected_dim)   [z | xBC | dt]
//   xBC          (batch, seq, conv_dim)        [x | B | C]
//   conv_state   (batch, conv_dim, conv_kernel)  the K most recent pre-conv xBC rows, oldest first
//                                               (K zero rows before the first token).  After a call it is the
//                                               same window HF keeps in HybridMambaAttentionDynamicCache.conv_states.
//   ssm_state    (batch, nheads, head_dim, dstate)   state after the last token of the call
//   y            (batch, seq, nheads*head_dim)   channel = h*head_dim + p
//   out_norm     (batch, seq, nheads*head_dim)   == the out_proj input
//
// Every "view" argument below carries an explicit row stride (floats per token row).  A stride <= 0 means the
// natural packed stride, so a contiguous buffer only sets the pointers.  This lets the mixer slice xBC / B / C /
// dt / z straight out of the fused in_proj buffer without a copy.
//
// The two implementations share this header: mamba2_reference.cpp is the host reference and mamba2.cu is the
// CUDA implementation (entry points in mamba2_cuda.hpp).  Nothing here includes Stralith shared headers, so the
// files can be compiled and tested on their own; see tests/models/nemotron_h/README.md.
#pragma once

#include <cassert>
#include <cstddef>
#include <limits>

namespace stralith::models::nemotron_h::mamba2 {

/// Geometry and runtime time-step limits of one Mamba2 mixer layer.
struct Dims {
    int hidden_size = 2688;   ///< residual stream width
    int nheads = 64;          ///< mamba_num_heads
    int head_dim = 64;        ///< mamba_head_dim
    int dstate = 128;         ///< ssm_state_size
    int ngroups = 8;          ///< n_groups
    int conv_kernel = 4;      ///< conv_kernel / mamba_d_conv
    float dt_min = 0.0f;      ///< time_step_limit[0] (NOT time_step_min; that one only initialises dt_bias)
    float dt_max = std::numeric_limits<float>::infinity();  ///< time_step_limit[1]

    constexpr int intermediate() const { return nheads * head_dim; }
    constexpr int group_size() const { return intermediate() / ngroups; }  ///< gated RMSNorm group (512)
    constexpr int heads_per_group() const { return nheads / ngroups; }     ///< 8 heads share one B/C group
    constexpr int conv_dim() const { return intermediate() + 2 * ngroups * dstate; }
    /// in_proj output: z (intermediate) + xBC (conv_dim) + dt (nheads) = 4096 + 6144 + 64 = 10304.
    constexpr int projected_dim() const { return intermediate() + conv_dim() + nheads; }

    // Offsets inside one projected row: [z | xBC | dt]
    constexpr int z_offset() const { return 0; }
    constexpr int xbc_offset() const { return intermediate(); }
    constexpr int dt_offset() const { return intermediate() + conv_dim(); }
    // Offsets inside one xBC row: [x | B | C]
    constexpr int x_offset() const { return 0; }
    constexpr int b_offset() const { return intermediate(); }
    constexpr int c_offset() const { return intermediate() + ngroups * dstate; }

    constexpr bool valid() const {
        return hidden_size > 0 && nheads > 0 && head_dim > 0 && dstate > 0 && ngroups > 0 &&
               conv_kernel >= 1 && nheads % ngroups == 0 && dt_min <= dt_max;
    }
};

/// The shipped Cascade-3-30B-A3B geometry: hidden 2688, 64 heads x 64, dstate 128, 8 groups, conv K=4.
/// time_step_limit is the config default (0, +inf); time_step_min=0.001 / time_step_max=0.1 only bound the
/// initialisation of dt_bias and are not forward-time clamps.
inline constexpr Dims cascade3_30b() { return Dims{}; }

/// Resolve a "<= 0 means packed" stride.
inline constexpr int stride_or(int stride, int natural) { return stride > 0 ? stride : natural; }

/// Per-layer parameters that are not the two big projection matrices.  All pointers are float32 and contiguous.
struct MixerParams {
    const float* conv_weight = nullptr;  ///< (conv_dim, conv_kernel); depthwise, kernel[0] hits the oldest input
    const float* conv_bias = nullptr;    ///< (conv_dim) or nullptr when use_conv_bias is false
    const float* dt_bias = nullptr;      ///< (nheads)
    const float* a_log = nullptr;        ///< (nheads); A = -exp(A_log)
    const float* d = nullptr;            ///< (nheads); skip connection, multiplies the post-conv x (before dt)
    const float* norm_weight = nullptr;  ///< (intermediate); one weight per channel, inside its own 512 group
    float eps = 1e-5f;                   ///< layer_norm_epsilon, inside the sqrt: mean(x^2) + eps
};

/// The two linear projections (CPU reference only; the engine supplies its own GEMMs).
struct MixerWeights {
    const float* in_proj = nullptr;        ///< (projected_dim, hidden_size), nn.Linear [out, in]
    const float* in_proj_bias = nullptr;   ///< (projected_dim) or nullptr
    const float* out_proj = nullptr;       ///< (hidden_size, intermediate), nn.Linear [out, in]
    const float* out_proj_bias = nullptr;  ///< (hidden_size) or nullptr
};

/// One conv1d+SiLU call.  xbc and y are (batch, seq, conv_dim); conv_state is (batch, conv_dim, conv_kernel).
struct Conv1dArgs {
    const float* xbc = nullptr;
    int xbc_stride = 0;
    const float* weight = nullptr;  ///< (conv_dim, conv_kernel)
    const float* bias = nullptr;    ///< (conv_dim) or nullptr
    float* y = nullptr;             ///< may alias xbc only with an identical layout
    int y_stride = 0;
    float* conv_state = nullptr;    ///< in/out
    int batch = 1;
    int seq = 1;
};

/// One selective-scan call (a whole prompt, or a single decode token with seq=1).
struct ScanArgs {
    const float* x = nullptr;   ///< (batch, seq, nheads*head_dim), channel h*head_dim + p
    int x_stride = 0;
    const float* b = nullptr;   ///< (batch, seq, ngroups*dstate)
    int b_stride = 0;
    const float* c = nullptr;   ///< (batch, seq, ngroups*dstate)
    int c_stride = 0;
    const float* dt = nullptr;  ///< (batch, seq, nheads), raw pre-softplus dt
    int dt_stride = 0;
    const float* a_log = nullptr;   ///< (nheads); A = -exp(A_log)
    const float* dt_bias = nullptr; ///< (nheads)
    const float* d = nullptr;       ///< (nheads); multiplies the post-conv x (before dt)
    float* y = nullptr;         ///< (batch, seq, nheads*head_dim); may alias x only with an identical layout
    int y_stride = 0;
    float* ssm_state = nullptr; ///< (batch, nheads, head_dim, dstate), in/out
    float* dt_debug = nullptr;  ///< optional (batch, seq, nheads): writes the clamped dt actually used
    int batch = 1;
    int seq = 1;
};

/// One gated group RMSNorm call over rows = batch*seq flattened.
struct GatedNormArgs {
    const float* y = nullptr;        ///< scan output (rows, intermediate)
    int y_stride = 0;
    const float* gate = nullptr;     ///< z (rows, intermediate)
    int gate_stride = 0;
    const float* weight = nullptr;   ///< (intermediate)
    float* out = nullptr;            ///< (rows, intermediate); may alias y with the same layout
    int out_stride = 0;
    int rows = 0;                    ///< flattened batch*seq
};

/// The mixer core: projected states in, out_proj input out.  conv_workspace is (batch, seq, conv_dim) scratch:
/// required by the CUDA path, optional for the CPU reference (allocated internally when null).
struct MixerArgs {
    const float* projected = nullptr;  ///< (batch, seq, projected_dim)
    int projected_stride = 0;
    float* conv_workspace = nullptr;
    float* out_norm = nullptr;         ///< (batch, seq, intermediate) == out_proj input
    int out_stride = 0;
    float* conv_state = nullptr;       ///< (batch, conv_dim, conv_kernel), in/out
    float* ssm_state = nullptr;        ///< (batch, nheads, head_dim, dstate), in/out
    int batch = 1;
    int seq = 1;
};

inline std::size_t conv_state_floats(int batch, const Dims& d) {
    return static_cast<std::size_t>(batch) * static_cast<std::size_t>(d.conv_dim()) *
           static_cast<std::size_t>(d.conv_kernel);
}

inline std::size_t ssm_state_floats(int batch, const Dims& d) {
    return static_cast<std::size_t>(batch) * static_cast<std::size_t>(d.nheads) *
           static_cast<std::size_t>(d.head_dim) * static_cast<std::size_t>(d.dstate);
}

// ---------------------------------------------------------------------------------------------
// CPU reference (mamba2_reference.cpp)
// ---------------------------------------------------------------------------------------------

/// Zero the recurrent state ("no tokens seen yet"): zero conv window, zero SSM state.
void reset_state_cpu(float* conv_state, float* ssm_state, int batch, const Dims& dims);

/// Depthwise causal conv1d + bias + SiLU over seq tokens, updating the K-row conv state.
void conv1d_silu_cpu(const Conv1dArgs& args, const Dims& dims);

/// Selective scan (prompt or one decode token) with state in/out and the D skip connection.
void selective_scan_cpu(const ScanArgs& args, const Dims& dims);

/// Gated group RMSNorm with norm_before_gate=false: out = rms_group(y * silu(gate)) * weight.
void gated_rmsnorm_cpu(const GatedNormArgs& args, int width, int group_size, float eps);

/// Full mixer core on precomputed projected states: conv1d+SiLU -> selective scan -> gated RMSNorm.
/// Writes the out_proj input to args.out_norm and advances conv_state / ssm_state.
void mixer_core_cpu(const MixerArgs& args, const Dims& dims, const MixerParams& params);

/// End-to-end CPU reference: in_proj -> mixer core -> out_proj.  hidden and out are (batch, seq, hidden_size)
/// contiguous.  States must be initialised by the caller (reset_state_cpu for a fresh sequence).
void mamba2_forward_cpu(const float* hidden, int batch, int seq, const Dims& dims, const MixerParams& params,
                        const MixerWeights& weights, float* conv_state, float* ssm_state, float* out);

}  // namespace stralith::models::nemotron_h::mamba2
