// src/models/nemotron_h/kernels/mamba2_reference.cpp - float32 CPU reference for the Nemotron-H Mamba2 core.
//
// This is deliberately a straight transcription of the formulas in mamba2_reference.hpp with double-precision
// accumulators, one token at a time.  It is the oracle for the CUDA kernels and for the HF torch comparison; it
// is not a fast code path.  Everything that depends on the token order (the conv window, the SSM recurrence) is
// looped over t explicitly, so a prompt and token-by-token decode with the same carried state give the same
// numbers up to floating-point reassociation.
#include "mamba2_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace stralith::models::nemotron_h::mamba2 {
namespace {

inline float silu_f(float x) {
    // x * sigmoid(x); expf overflows to +inf for large negative x, giving -0.0, which is the right limit.
    return x / (1.0f + std::exp(-x));
}

inline float softplus_f(float x) {
    // Same branch as mamba_ssm's Triton softplus: x > 20 is already x to float precision.
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

inline float clamp_f(float x, float lo, float hi) {
    return std::fmin(std::fmax(x, lo), hi);
}

// dt is per head (not per head_dim): softplus(raw + bias), clamped to time_step_limit.  Shared by CPU and CUDA.
inline float discretize_dt(float raw, float bias, float lo, float hi) {
    return clamp_f(softplus_f(raw + bias), lo, hi);
}

inline float decay_a(float a_log) { return -std::exp(a_log); }

}  // namespace

void reset_state_cpu(float* conv_state, float* ssm_state, int batch, const Dims& dims) {
    assert(dims.valid());
    assert(batch > 0);
    const std::size_t conv_n = conv_state_floats(batch, dims);
    const std::size_t ssm_n = ssm_state_floats(batch, dims);
    if (conv_n) std::fill(conv_state, conv_state + conv_n, 0.0f);
    if (ssm_n) std::fill(ssm_state, ssm_state + ssm_n, 0.0f);
}

void conv1d_silu_cpu(const Conv1dArgs& args, const Dims& dims) {
    assert(dims.valid());
    const int batch = args.batch;
    const int seq = args.seq;
    const int conv_dim = dims.conv_dim();
    const int K = dims.conv_kernel;
    if (batch <= 0 || seq <= 0) return;
    assert(K <= 8 && "the CUDA conv kernel assumes conv_kernel <= 8");
    assert(args.xbc && args.weight && args.y && args.conv_state);
    const int xbc_stride = stride_or(args.xbc_stride, conv_dim);
    const int y_stride = stride_or(args.y_stride, conv_dim);

    // One channel at a time.  On entry state[c][0..K-1] is x[t-K]..x[t-1]; the token's window is
    // [x[t-K+1]..x[t-1], x[t]], i.e. shift left, append the current input, then dot with w[0..K-1] (w[0]
    // multiplies the oldest tap).  The state is left holding that window, the same thing HF's conv_states holds.
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < conv_dim; ++c) {
            float* st = args.conv_state + (static_cast<std::size_t>(b) * conv_dim + c) * K;
            const float* w = args.weight + static_cast<std::size_t>(c) * K;
            const float bias = args.bias ? args.bias[c] : 0.0f;
            for (int t = 0; t < seq; ++t) {
                const float xnew = args.xbc[(static_cast<std::size_t>(b) * seq + t) * xbc_stride + c];
                for (int k = 0; k + 1 < K; ++k) st[k] = st[k + 1];
                st[K - 1] = xnew;
                double acc = bias;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(w[k]) * static_cast<double>(st[k]);
                args.y[(static_cast<std::size_t>(b) * seq + t) * y_stride + c] = silu_f(static_cast<float>(acc));
            }
        }
    }
}

void selective_scan_cpu(const ScanArgs& args, const Dims& dims) {
    assert(dims.valid());
    const int batch = args.batch;
    const int seq = args.seq;
    const int nheads = dims.nheads;
    const int head_dim = dims.head_dim;
    const int dstate = dims.dstate;
    const int ngroups = dims.ngroups;
    const int inter = dims.intermediate();
    const int hpg = dims.heads_per_group();
    if (batch <= 0 || seq <= 0) return;
    assert(args.x && args.b && args.c && args.dt && args.y && args.ssm_state);
    const int x_stride = stride_or(args.x_stride, inter);
    const int b_stride = stride_or(args.b_stride, ngroups * dstate);
    const int c_stride = stride_or(args.c_stride, ngroups * dstate);
    const int dt_stride = stride_or(args.dt_stride, nheads);
    const int y_stride = stride_or(args.y_stride, inter);

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < nheads; ++h) {
            const int g = h / hpg;  // Mamba2: contiguous blocks of hpg heads share one B/C group.
            const float A = decay_a(args.a_log[h]);
            const float dt_bias = args.dt_bias[h];
            const float D = args.d[h];
            float* S = args.ssm_state + (static_cast<std::size_t>(b) * nheads + h) * head_dim * dstate;
            for (int t = 0; t < seq; ++t) {
                const std::size_t row = static_cast<std::size_t>(b) * seq + t;
                const float dt = discretize_dt(args.dt[row * dt_stride + h], dt_bias, dims.dt_min, dims.dt_max);
                if (args.dt_debug) args.dt_debug[row * nheads + h] = dt;
                const float dA = std::exp(dt * A);
                const float* Bg = args.b + row * b_stride + static_cast<std::size_t>(g) * dstate;
                const float* Cg = args.c + row * c_stride + static_cast<std::size_t>(g) * dstate;
                for (int p = 0; p < head_dim; ++p) {
                    const float x = args.x[row * x_stride + h * head_dim + p];
                    float* Sp = S + static_cast<std::size_t>(p) * dstate;
                    double dot = 0.0;
                    for (int n = 0; n < dstate; ++n) {
                        const float s = Sp[n] * dA + dt * Bg[n] * x;
                        Sp[n] = s;
                        dot += static_cast<double>(s) * static_cast<double>(Cg[n]);
                    }
                    args.y[row * y_stride + h * head_dim + p] = static_cast<float>(dot) + D * x;
                }
            }
        }
    }
}

void gated_rmsnorm_cpu(const GatedNormArgs& args, int width, int group_size, float eps) {
    assert(width > 0 && group_size > 0 && width % group_size == 0);
    const int groups = width / group_size;
    const int rows = args.rows;
    if (rows <= 0) return;
    assert(args.y && args.gate && args.weight && args.out);
    const int y_stride = stride_or(args.y_stride, width);
    const int gate_stride = stride_or(args.gate_stride, width);
    const int out_stride = stride_or(args.out_stride, width);

    for (int row = 0; row < rows; ++row) {
        const float* y = args.y + static_cast<std::size_t>(row) * y_stride;
        const float* z = args.gate + static_cast<std::size_t>(row) * gate_stride;
        float* o = args.out + static_cast<std::size_t>(row) * out_stride;
        for (int g = 0; g < groups; ++g) {
            const int base = g * group_size;
            double sumsq = 0.0;
            for (int i = 0; i < group_size; ++i) {
                // norm_before_gate=False: gate is applied BEFORE the RMSNorm, so the statistic is over y* silu(z).
                const float u = y[base + i] * silu_f(z[base + i]);
                sumsq += static_cast<double>(u) * static_cast<double>(u);
            }
            const float mean = static_cast<float>(sumsq / group_size);
            const float rstd = 1.0f / std::sqrt(mean + eps);
            for (int i = 0; i < group_size; ++i) {
                const float u = y[base + i] * silu_f(z[base + i]);
                o[base + i] = u * rstd * args.weight[base + i];
            }
        }
    }
}

namespace {

// C[r, o] = sum_i A[r, i] * W[o, i] (+ bias[o]) with A (rows, in_dim) and W (out_dim, in_dim).
void linear_cpu(const float* A, const float* W, const float* bias, float* C, int rows, int in_dim, int out_dim) {
    for (int r = 0; r < rows; ++r) {
        const float* a = A + static_cast<std::size_t>(r) * in_dim;
        float* c = C + static_cast<std::size_t>(r) * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* w = W + static_cast<std::size_t>(o) * in_dim;
            double acc = bias ? bias[o] : 0.0;
            for (int i = 0; i < in_dim; ++i) acc += static_cast<double>(a[i]) * static_cast<double>(w[i]);
            c[o] = static_cast<float>(acc);
        }
    }
}

}  // namespace

void mixer_core_cpu(const MixerArgs& args, const Dims& dims, const MixerParams& params) {
    assert(dims.valid());
    const int batch = args.batch;
    const int seq = args.seq;
    if (batch <= 0 || seq <= 0) return;
    assert(args.projected && args.out_norm && args.conv_state && args.ssm_state);
    assert(params.conv_weight && params.dt_bias && params.a_log && params.d && params.norm_weight);
    assert(dims.conv_kernel <= 8 && "conv state registers in the CUDA kernel assume K <= 8");
    const int proj_stride = stride_or(args.projected_stride, dims.projected_dim());
    const int out_stride = stride_or(args.out_stride, dims.intermediate());
    const int conv_dim = dims.conv_dim();

    std::vector<float> owned_workspace;
    float* workspace = args.conv_workspace;
    if (!workspace) {
        owned_workspace.assign(static_cast<std::size_t>(batch) * seq * conv_dim, 0.0f);
        workspace = owned_workspace.data();
    }

    // 1. conv1d + SiLU over xBC = projected[xbc_offset + ...], writing the packed (batch, seq, conv_dim) scratch.
    Conv1dArgs ca;
    ca.xbc = args.projected + dims.xbc_offset();
    ca.xbc_stride = proj_stride;
    ca.weight = params.conv_weight;
    ca.bias = params.conv_bias;
    ca.y = workspace;
    ca.y_stride = conv_dim;
    ca.conv_state = args.conv_state;
    ca.batch = batch;
    ca.seq = seq;
    conv1d_silu_cpu(ca, dims);

    // 2. selective scan: x/B/C are slices of the scratch row, dt is the tail of the projected row, z stays put.
    ScanArgs sa;
    sa.x = workspace + dims.x_offset();
    sa.x_stride = conv_dim;
    sa.b = workspace + dims.b_offset();
    sa.b_stride = conv_dim;
    sa.c = workspace + dims.c_offset();
    sa.c_stride = conv_dim;
    sa.dt = args.projected + dims.dt_offset();
    sa.dt_stride = proj_stride;
    sa.a_log = params.a_log;
    sa.dt_bias = params.dt_bias;
    sa.d = params.d;
    sa.y = args.out_norm;
    sa.y_stride = out_stride;
    sa.ssm_state = args.ssm_state;
    sa.batch = batch;
    sa.seq = seq;
    selective_scan_cpu(sa, dims);

    // 3. gated group RMSNorm in place on the scan output; z is the head of the projected row.
    GatedNormArgs na;
    na.y = args.out_norm;
    na.y_stride = out_stride;
    na.gate = args.projected + dims.z_offset();
    na.gate_stride = proj_stride;
    na.weight = params.norm_weight;
    na.out = args.out_norm;
    na.out_stride = out_stride;
    na.rows = batch * seq;
    gated_rmsnorm_cpu(na, dims.intermediate(), dims.group_size(), params.eps);
}

void mamba2_forward_cpu(const float* hidden, int batch, int seq, const Dims& dims, const MixerParams& params,
                        const MixerWeights& weights, float* conv_state, float* ssm_state, float* out) {
    assert(dims.valid());
    if (batch <= 0 || seq <= 0) return;
    assert(hidden && weights.in_proj && weights.out_proj && conv_state && ssm_state && out);
    const std::size_t tokens = static_cast<std::size_t>(batch) * seq;
    const int hidden_size = dims.hidden_size;
    const int inter = dims.intermediate();

    std::vector<float> projected(tokens * dims.projected_dim());
    linear_cpu(hidden, weights.in_proj, weights.in_proj_bias, projected.data(), static_cast<int>(tokens),
               hidden_size, dims.projected_dim());

    std::vector<float> out_norm(tokens * inter);
    MixerArgs ma;
    ma.projected = projected.data();
    ma.projected_stride = dims.projected_dim();
    ma.out_norm = out_norm.data();
    ma.out_stride = inter;
    ma.conv_state = conv_state;
    ma.ssm_state = ssm_state;
    ma.batch = batch;
    ma.seq = seq;
    mixer_core_cpu(ma, dims, params);

    linear_cpu(out_norm.data(), weights.out_proj, weights.out_proj_bias, out, static_cast<int>(tokens), inter,
               hidden_size);
}

}  // namespace stralith::models::nemotron_h::mamba2
