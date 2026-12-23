// tests/models/nemotron_h/mamba2_test_support.hpp - shared harness, independent double oracles and builders.
//
// Included only by mamba2_parity.cpp (single translation unit).  The double oracles are deliberately independent
// of src/models/nemotron_h/kernels: hf_chunk_scan_ref is a line-by-line transcription of the HF torch_forward
// chunked SSD math with repeat_interleave group mapping, exposed twice (correct map vs the shipped B.repeat map).
#pragma once

#include "mamba2_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace m2 = stralith::models::nemotron_h::mamba2;

namespace m2_test {

// =============================================================================================================
// tiny test harness
// =============================================================================================================

int g_checks = 0;
int g_failures = 0;

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
    std::fflush(stdout);
}

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    ++g_checks;
    if (ok) {
        std::printf("  PASS  %-64s %s\n", what.c_str(), detail.c_str());
    } else {
        ++g_failures;
        std::printf("  FAIL  %-64s %s\n", what.c_str(), detail.c_str());
    }
    std::fflush(stdout);
}

struct Diff {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double ref_max = 0.0;
};

Diff compare(const std::vector<float>& got, const std::vector<float>& want) {
    Diff d;
    if (got.size() != want.size()) {
        d.rel_l2 = d.max_abs = d.ref_max = std::numeric_limits<double>::infinity();
        return d;
    }
    double d2 = 0.0, w2 = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], w = want[i];
        d2 += (g - w) * (g - w);
        w2 += w * w;
        d.max_abs = std::max(d.max_abs, std::fabs(g - w));
        d.ref_max = std::max(d.ref_max, std::fabs(w));
    }
    const double wn = std::sqrt(w2);
    d.rel_l2 = d2 > 0.0 ? std::sqrt(d2) / std::max(wn, 1e-300) : 0.0;
    return d;
}

std::string describe(const Diff& d) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "rel_l2=%.3e max_abs=%.3e (|ref|max=%.3e)", d.rel_l2, d.max_abs, d.ref_max);
    return buf;
}

void expect_close(const std::string& what, const std::vector<float>& got, const std::vector<float>& want,
                  double rel_tol, double abs_tol) {
    const Diff d = compare(got, want);
    const bool ok = d.rel_l2 <= rel_tol && d.max_abs <= abs_tol * std::max(1.0, d.ref_max);
    check(ok, what, describe(d));
}

void expect_different(const std::string& what, const std::vector<float>& got, const std::vector<float>& wrong,
                      double min_rel_l2) {
    const Diff d = compare(got, wrong);
    check(d.rel_l2 >= min_rel_l2, what, describe(d));
}

struct Rng {
    std::mt19937 gen;
    explicit Rng(std::uint32_t seed) : gen(seed) {}
    float normal(float sigma = 1.0f, float mu = 0.0f) {
        return mu + sigma * std::normal_distribution<float>(0.0f, 1.0f)(gen);
    }
};

std::vector<float> make_normal(Rng& rng, std::size_t n, float sigma = 1.0f, float mu = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) x = rng.normal(sigma, mu);
    return v;
}

std::vector<double> to_double(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = v[i];
    return out;
}
std::vector<float> to_float(const std::vector<double>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
    return out;
}

// =============================================================================================================
// double-precision scalar / oracle helpers (independent of mamba2_reference.cpp)
// =============================================================================================================

double silu_d(double x) { return x / (1.0 + std::exp(-x)); }
double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double clamp_d(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
double dt_d(double raw, double bias, double lo, double hi) { return clamp_d(softplus_d(raw + bias), lo, hi); }

/// Double oracle for conv1d + bias + SiLU.  state is (batch, conv_dim, K), in/out; y is (batch, seq, conv_dim).
void conv_oracle(const std::vector<float>& xbc, const std::vector<float>& w, const std::vector<float>* bias,
                 int batch, int seq, int conv_dim, int K, std::vector<double>& state, std::vector<double>& y) {
    y.assign(static_cast<std::size_t>(batch) * seq * conv_dim, 0.0);
    for (int b = 0; b < batch; ++b) {
        for (int c = 0; c < conv_dim; ++c) {
            double* st = &state[(static_cast<std::size_t>(b) * conv_dim + c) * K];
            for (int t = 0; t < seq; ++t) {
                const double xn = xbc[(static_cast<std::size_t>(b) * seq + t) * conv_dim + c];
                // Window for token t = [x[t-K+1] .. x[t]]: shift the previous window, append x[t], then dot.
                for (int k = 0; k + 1 < K; ++k) st[k] = st[k + 1];
                st[K - 1] = xn;
                double acc = bias ? static_cast<double>((*bias)[c]) : 0.0;
                for (int k = 0; k < K; ++k) acc += static_cast<double>(w[c * K + k]) * st[k];
                y[(static_cast<std::size_t>(b) * seq + t) * conv_dim + c] = silu_d(acc);
            }
        }
    }
}

/// Double oracle for gated group RMSNorm, packed (rows, width).  norm_before_gate=true is the WRONG variant used
/// only by trap checks.
void norm_oracle(const std::vector<double>& y, const std::vector<double>& gate, const std::vector<float>& weight,
                 int rows, int width, int group_size, double eps, bool norm_before_gate, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(rows) * width, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < width / group_size; ++g) {
            const int base = r * width + g * group_size;
            double ss = 0.0;
            for (int i = 0; i < group_size; ++i) {
                double u;
                if (norm_before_gate) u = y[base + i];
                else u = y[base + i] * silu_d(gate[base + i]);
                ss += u * u;
            }
            const double rstd = 1.0 / std::sqrt(ss / group_size + eps);
            for (int i = 0; i < group_size; ++i) {
                double u = norm_before_gate ? y[base + i] * rstd : y[base + i] * silu_d(gate[base + i]) * rstd;
                out[base + i] = u * weight[g * group_size + i];
            }
        }
    }
}

// =============================================================================================================
// Independent double-precision transcription of the HF torch_forward chunked SSD math
// (modeling_nemotron_h.py lines 620-693, with repeat_interleave group mapping).
// =============================================================================================================

struct ScanProblem {
    m2::Dims dims;
    int batch = 1;
    int seq = 1;
    int chunk_size = 4;
    std::vector<float> x;        // (batch, seq, nheads*head_dim)
    std::vector<float> b;        // (batch, seq, ngroups*dstate)
    std::vector<float> c;        // (batch, seq, ngroups*dstate)
    std::vector<float> dt_raw;   // (batch, seq, nheads)
    std::vector<float> a_log;    // (nheads)
    std::vector<float> dt_bias;  // (nheads)
    std::vector<float> d;        // (nheads)
    std::vector<float> init_state;  // empty => zeros; else (batch, nheads, head_dim, dstate)
};

struct ScanRef {
    std::vector<float> y;           // (batch, seq, nheads*head_dim)
    std::vector<float> final_state; // (batch, nheads, head_dim, dstate)
    std::vector<float> dt_used;     // (batch, seq, nheads)
};

/// The chunked SSD path of HF's torch_forward, in double precision.  `wrong_group_map` replaces
/// g = h / (nheads/ngroups) with g = h % ngroups (the shipped `B.repeat` bug) so the trap can measure it.
ScanRef hf_chunk_scan_ref(const ScanProblem& p, bool wrong_group_map = false) {
    const int B = p.batch, L = p.seq, H = p.dims.nheads, P = p.dims.head_dim, N = p.dims.dstate,
              G = p.dims.ngroups, C = p.chunk_size;
    const int HPG = H / G;
    const int pad = (C - L % C) % C;
    const int nc = (L + pad) / C;
    const double dt_lo = p.dims.dt_min, dt_hi = p.dims.dt_max;
    ScanRef r;
    r.y.assign(static_cast<std::size_t>(B) * L * H * P, 0.0f);
    r.final_state.assign(static_cast<std::size_t>(B) * H * P * N, 0.0f);
    r.dt_used.assign(static_cast<std::size_t>(B) * L * H, 0.0f);

    auto x_at = [&](int bi, int t, int h, int pp) -> double {
        return p.x[((static_cast<std::size_t>(bi) * L + t) * H + h) * P + pp];
    };
    auto b_at = [&](int bi, int t, int g, int n) -> double {
        return p.b[((static_cast<std::size_t>(bi) * L + t) * G + g) * N + n];
    };
    auto c_at = [&](int bi, int t, int g, int n) -> double {
        return p.c[((static_cast<std::size_t>(bi) * L + t) * G + g) * N + n];
    };
    auto dtraw_at = [&](int bi, int t, int h) -> double {
        return p.dt_raw[(static_cast<std::size_t>(bi) * L + t) * H + h];
    };

    for (int bi = 0; bi < B; ++bi) {
        for (int h = 0; h < H; ++h) {
            const int g = wrong_group_map ? (h % G) : (h / HPG);
            const double A = -std::exp(static_cast<double>(p.a_log[h]));
            const double dth = p.dt_bias[h];
            const double Dh = p.d[h];

            // Per-token clamped dt and A_cumsum inside each chunk (padded tokens have dt = 0).
            std::vector<double> dtv(static_cast<std::size_t>(L), 0.0);
            for (int t = 0; t < L; ++t) {
                dtv[t] = dt_d(dtraw_at(bi, t, h), dth, dt_lo, dt_hi);
                r.dt_used[(static_cast<std::size_t>(bi) * L + t) * H + h] = static_cast<float>(dtv[t]);
            }
            std::vector<double> acs(static_cast<std::size_t>(nc) * C, 0.0);
            for (int c = 0; c < nc; ++c) {
                double cum = 0.0;
                for (int l = 0; l < C; ++l) {
                    const int t = c * C + l;
                    if (t < L) cum += dtv[t] * A;
                    acs[c * C + l] = cum;
                }
            }

            // local_state[c][p][n] = sum_s B[s,n] * exp(cs[last]-cs[s]) * (x[s,p]*dt_s)
            std::vector<double> local(static_cast<std::size_t>(nc) * P * N, 0.0);
            for (int c = 0; c < nc; ++c) {
                const double last = acs[c * C + C - 1];
                for (int s = 0; s < C; ++s) {
                    const int t = c * C + s;
                    if (t >= L) break;
                    const double decay = std::exp(last - acs[c * C + s]);
                    for (int n = 0; n < N; ++n) {
                        const double bn = b_at(bi, t, g, n) * decay;
                        for (int pp = 0; pp < P; ++pp)
                            local[((static_cast<std::size_t>(c) * P + pp) * N) + n] += bn * x_at(bi, t, h, pp) * dtv[t];
                    }
                }
            }

            // state_start[c][p][n]: state entering chunk c.  start[nc] is the final state.
            std::vector<double> start(static_cast<std::size_t>(nc + 1) * P * N, 0.0);
            if (!p.init_state.empty()) {
                for (int pp = 0; pp < P; ++pp)
                    for (int n = 0; n < N; ++n)
                        start[pp * N + n] = p.init_state[((static_cast<std::size_t>(bi) * H + h) * P + pp) * N + n];
            }
            for (int c = 0; c < nc; ++c) {
                const double chunk_decay = std::exp(acs[c * C + C - 1]);
                for (int pp = 0; pp < P; ++pp) {
                    for (int n = 0; n < N; ++n) {
                        start[((static_cast<std::size_t>(c + 1) * P + pp) * N) + n] =
                            start[((static_cast<std::size_t>(c) * P + pp) * N) + n] * chunk_decay +
                            local[((static_cast<std::size_t>(c) * P + pp) * N) + n];
                    }
                }
            }
            for (int pp = 0; pp < P; ++pp)
                for (int n = 0; n < N; ++n)
                    r.final_state[((static_cast<std::size_t>(bi) * H + h) * P + pp) * N + n] =
                        static_cast<float>(start[((static_cast<std::size_t>(nc) * P + pp) * N) + n]);

            // Outputs: intra-chunk diagonal (Y_diag) + inter-chunk state term (Y_off) + D*x.
            for (int c = 0; c < nc; ++c) {
                for (int l = 0; l < C; ++l) {
                    const int t = c * C + l;
                    if (t >= L) break;
                    // gcoef[s] = (sum_n C_l[n] * B_s[n]) * exp(cs[l] - cs[s]) for s <= l in this chunk
                    std::vector<double> gcoef(static_cast<std::size_t>(l + 1), 0.0);
                    for (int s = 0; s <= l; ++s) {
                        const int ts = c * C + s;
                        double cb = 0.0;
                        for (int n = 0; n < N; ++n) cb += c_at(bi, t, g, n) * b_at(bi, ts, g, n);
                        gcoef[s] = cb * std::exp(acs[c * C + l] - acs[c * C + s]);
                    }
                    const double off_decay = std::exp(acs[c * C + l]);
                    for (int pp = 0; pp < P; ++pp) {
                        double yd = 0.0;
                        for (int s = 0; s <= l; ++s) {
                            const int ts = c * C + s;
                            yd += gcoef[s] * x_at(bi, ts, h, pp) * dtv[ts];
                        }
                        double off = 0.0;
                        for (int n = 0; n < N; ++n) {
                            off += c_at(bi, t, g, n) *
                                   start[((static_cast<std::size_t>(c) * P + pp) * N) + n];
                        }
                        off *= off_decay;
                        const double yv = yd + off + Dh * x_at(bi, t, h, pp);
                        r.y[((static_cast<std::size_t>(bi) * L + t) * H + h) * P + pp] = static_cast<float>(yv);
                    }
                }
            }
        }
    }
    return r;
}

// =============================================================================================================
// a deliberately WRONG recurrence (decay AFTER the rank-1 update), for the order trap
// =============================================================================================================

std::vector<float> wrong_order_scan(const ScanProblem& p) {
    const int B = p.batch, L = p.seq, H = p.dims.nheads, P = p.dims.head_dim, N = p.dims.dstate, G = p.dims.ngroups;
    const int HPG = H / G;
    std::vector<double> state(static_cast<std::size_t>(B) * H * P * N, 0.0);
    if (!p.init_state.empty()) state.assign(p.init_state.begin(), p.init_state.end());
    std::vector<float> y(static_cast<std::size_t>(B) * L * H * P, 0.0f);
    for (int bi = 0; bi < B; ++bi) {
        for (int h = 0; h < H; ++h) {
            const int g = h / HPG;
            const double A = -std::exp(static_cast<double>(p.a_log[h]));
            for (int t = 0; t < L; ++t) {
                const std::size_t row = static_cast<std::size_t>(bi) * L + t;
                const double dt = dt_d(p.dt_raw[row * H + h], p.dt_bias[h], p.dims.dt_min, p.dims.dt_max);
                const double dA = std::exp(dt * A);
                for (int pp = 0; pp < P; ++pp) {
                    const double xv = p.x[row * H * P + h * P + pp];
                    double dot = 0.0;
                    for (int n = 0; n < N; ++n) {
                        double& s = state[((static_cast<std::size_t>(bi) * H + h) * P + pp) * N + n];
                        s = (s + dt * p.b[(row * G + g) * N + n] * xv) * dA;  // WRONG: decay after update
                        dot += s * p.c[(row * G + g) * N + n];
                    }
                    y[row * H * P + h * P + pp] = static_cast<float>(dot + p.d[h] * xv);
                }
            }
        }
    }
    return y;
}

// =============================================================================================================
// builders for problems / params / states
// =============================================================================================================

m2::Dims tiny_dims(int hidden = 32, int nheads = 4, int head_dim = 4, int dstate = 8, int ngroups = 2,
                   int conv_kernel = 4) {
    m2::Dims d;
    d.hidden_size = hidden;
    d.nheads = nheads;
    d.head_dim = head_dim;
    d.dstate = dstate;
    d.ngroups = ngroups;
    d.conv_kernel = conv_kernel;
    return d;
}

struct Weights {
    m2::MixerParams params;
    m2::MixerWeights proj;
    std::vector<float> conv_w, conv_b, dt_bias, a_log, d, norm_w, in_proj, out_proj;
};

Weights make_weights(Rng& rng, const m2::Dims& dims, bool with_bias = true) {
    Weights w;
    w.conv_w = make_normal(rng, static_cast<std::size_t>(dims.conv_dim()) * dims.conv_kernel, 0.5f);
    w.conv_b = make_normal(rng, dims.conv_dim(), 0.25f);
    w.dt_bias = make_normal(rng, dims.nheads, 0.35f, 0.3f);
    w.a_log.resize(dims.nheads);
    for (int h = 0; h < dims.nheads; ++h)
        w.a_log[h] = std::log(static_cast<float>(h + 1)) + rng.normal(0.08f);
    w.d = make_normal(rng, dims.nheads, 0.4f, 0.8f);
    w.norm_w = make_normal(rng, dims.intermediate(), 0.3f, 1.0f);
    w.in_proj = make_normal(rng, static_cast<std::size_t>(dims.projected_dim()) * dims.hidden_size, 0.3f);
    w.out_proj = make_normal(rng, static_cast<std::size_t>(dims.hidden_size) * dims.intermediate(), 0.3f);
    w.params.conv_weight = w.conv_w.data();
    w.params.conv_bias = with_bias ? w.conv_b.data() : nullptr;
    w.params.dt_bias = w.dt_bias.data();
    w.params.a_log = w.a_log.data();
    w.params.d = w.d.data();
    w.params.norm_weight = w.norm_w.data();
    w.params.eps = 1e-5f;
    w.proj.in_proj = w.in_proj.data();
    w.proj.in_proj_bias = nullptr;
    w.proj.out_proj = w.out_proj.data();
    w.proj.out_proj_bias = nullptr;
    return w;
}

ScanProblem make_scan_problem(Rng& rng, const m2::Dims& dims, int batch, int seq, bool initial_state = false,
                              float x_scale = 0.8f, float dt_scale = 1.6f) {
    ScanProblem p;
    p.dims = dims;
    p.batch = batch;
    p.seq = seq;
    p.chunk_size = 4;
    p.x = make_normal(rng, static_cast<std::size_t>(batch) * seq * dims.intermediate(), x_scale);
    p.b = make_normal(rng, static_cast<std::size_t>(batch) * seq * dims.ngroups * dims.dstate, 0.5f);
    p.c = make_normal(rng, static_cast<std::size_t>(batch) * seq * dims.ngroups * dims.dstate, 0.5f);
    p.dt_raw = make_normal(rng, static_cast<std::size_t>(batch) * seq * dims.nheads, dt_scale, -1.0f);
    p.a_log.resize(dims.nheads);
    for (int h = 0; h < dims.nheads; ++h)
        p.a_log[h] = std::log(static_cast<float>(h + 1)) + rng.normal(0.08f);
    p.dt_bias = make_normal(rng, dims.nheads, 0.3f, 0.4f);
    p.d = make_normal(rng, dims.nheads, 0.4f, 0.8f);
    if (initial_state) p.init_state = make_normal(rng, m2::ssm_state_floats(batch, dims), 0.2f);
    return p;
}

std::vector<float> run_cpu_scan(const ScanProblem& p, std::vector<float>& ssm_out,
                                std::vector<float>* dt_out = nullptr) {
    std::vector<float> ssm = p.init_state.empty()
                                 ? std::vector<float>(m2::ssm_state_floats(p.batch, p.dims), 0.0f)
                                 : p.init_state;
    std::vector<float> y(static_cast<std::size_t>(p.batch) * p.seq * p.dims.intermediate(), 0.0f);
    std::vector<float> dtbuf(static_cast<std::size_t>(p.batch) * p.seq * p.dims.nheads, 0.0f);
    m2::ScanArgs sa;
    sa.x = p.x.data();
    sa.b = p.b.data();
    sa.c = p.c.data();
    sa.dt = p.dt_raw.data();
    sa.a_log = p.a_log.data();
    sa.dt_bias = p.dt_bias.data();
    sa.d = p.d.data();
    sa.y = y.data();
    sa.ssm_state = ssm.data();
    sa.dt_debug = dt_out ? dtbuf.data() : nullptr;
    sa.batch = p.batch;
    sa.seq = p.seq;
    m2::selective_scan_cpu(sa, p.dims);
    ssm_out = std::move(ssm);
    if (dt_out) *dt_out = std::move(dtbuf);
    return y;
}

}  // namespace m2_test
