// tests/models/nemotron_h/mamba2_cuda_support.hpp - CUDA buffers, device-weight upload, CUDA-vs-CPU helper and
// the full-geometry micro-benchmark.  Only included when MAMBA2_PARITY_CUDA is defined.
#pragma once

#include "mamba2_test_support.hpp"
#include "mamba2_cuda.hpp"

#include <cuda_runtime.h>

namespace m2_test {

#if defined(MAMBA2_PARITY_CUDA)

#define CUDA_CHECK(call)                                                                                     \
    do {                                                                                                     \
        const cudaError_t err_ = (call);                                                                     \
        if (err_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n", __FILE__, __LINE__, #call,               \
                         cudaGetErrorString(err_));                                                          \
            std::exit(1);                                                                                    \
        }                                                                                                    \
    } while (0)

template <typename T>
struct DevBuf {
    T* p = nullptr;
    std::size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(std::size_t count) { alloc(count); }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void alloc(std::size_t count) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
        n = count;
        if (count) CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)));
    }
    void upload(const std::vector<T>& v) {
        if (v.size() != n) alloc(v.size());
        if (n) CUDA_CHECK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        if (n) CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    void zero() {
        if (n) CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
};

/// Host weights uploaded to the device once; `params` points at the device copies.
struct DevWeights {
    DevBuf<float> conv_w, conv_b, dt_bias, a_log, d, norm_w;
    m2::MixerParams params;
    void upload(const Weights& w) {
        conv_w.upload(w.conv_w);
        conv_b.upload(w.conv_b);
        dt_bias.upload(w.dt_bias);
        a_log.upload(w.a_log);
        d.upload(w.d);
        norm_w.upload(w.norm_w);
        params = w.params;
        params.conv_weight = conv_w.p;
        params.conv_bias = w.params.conv_bias ? conv_b.p : nullptr;
        params.dt_bias = dt_bias.p;
        params.a_log = a_log.p;
        params.d = d.p;
        params.norm_weight = norm_w.p;
    }
};

/// Run mixer_core_cpu and mixer_cuda on the same projected states and compare out_norm and both states.
void cuda_mixer_parity(const std::string& label, const m2::Dims& dims, int batch, int seq,
                       const std::vector<float>& projected, const std::vector<float>& initial_conv,
                       const std::vector<float>& initial_ssm, const m2::MixerParams& params,
                       const std::vector<float>& conv_w, const std::vector<float>& conv_b,
                       const std::vector<float>& dt_bias, const std::vector<float>& a_log,
                       const std::vector<float>& d, const std::vector<float>& norm_w, double rel_tol,
                       double abs_tol) {
    const int proj_dim = dims.projected_dim();
    const int inter = dims.intermediate();
    const std::size_t out_n = static_cast<std::size_t>(batch) * seq * inter;

    // CPU reference
    std::vector<float> cpu_out(out_n, 0.0f);
    std::vector<float> cpu_conv = initial_conv, cpu_ssm = initial_ssm;
    std::vector<float> cpu_ws(static_cast<std::size_t>(batch) * seq * dims.conv_dim(), 0.0f);
    m2::MixerArgs ca;
    ca.projected = projected.data();
    ca.projected_stride = proj_dim;
    ca.conv_workspace = cpu_ws.data();
    ca.out_norm = cpu_out.data();
    ca.out_stride = inter;
    ca.conv_state = cpu_conv.data();
    ca.ssm_state = cpu_ssm.data();
    ca.batch = batch;
    ca.seq = seq;
    m2::mixer_core_cpu(ca, dims, params);

    // CUDA
    DevBuf<float> d_proj, d_ws, d_out, d_conv, d_ssm;
    DevBuf<float> d_cw, d_cb, d_dtb, d_alog, d_D, d_nw;
    d_proj.upload(projected);
    d_ws.alloc(static_cast<std::size_t>(batch) * seq * dims.conv_dim());
    d_out.alloc(out_n);
    d_conv.upload(initial_conv);
    d_ssm.upload(initial_ssm);
    d_cw.upload(conv_w);
    d_cb.upload(conv_b);
    d_dtb.upload(dt_bias);
    d_alog.upload(a_log);
    d_D.upload(d);
    d_nw.upload(norm_w);
    m2::MixerParams gp = params;
    gp.conv_weight = d_cw.p;
    gp.conv_bias = params.conv_bias ? d_cb.p : nullptr;
    gp.dt_bias = d_dtb.p;
    gp.a_log = d_alog.p;
    gp.d = d_D.p;
    gp.norm_weight = d_nw.p;
    m2::MixerArgs ma;
    ma.projected = d_proj.p;
    ma.projected_stride = proj_dim;
    ma.conv_workspace = d_ws.p;
    ma.out_norm = d_out.p;
    ma.out_stride = inter;
    ma.conv_state = d_conv.p;
    ma.ssm_state = d_ssm.p;
    ma.batch = batch;
    ma.seq = seq;
    CUDA_CHECK(m2::mixer_cuda(ma, dims, gp, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<float> gpu_out = d_out.download();
    const std::vector<float> gpu_conv = d_conv.download();
    const std::vector<float> gpu_ssm = d_ssm.download();
    expect_close(label + ": out_norm GPU vs CPU", gpu_out, cpu_out, rel_tol, abs_tol);
    expect_close(label + ": conv_state GPU vs CPU", gpu_conv, cpu_conv, rel_tol, abs_tol);
    expect_close(label + ": ssm_state GPU vs CPU", gpu_ssm, cpu_ssm, rel_tol, abs_tol);
}


void run_cuda_bench() {
    section("CUDA micro-benchmark: full 2688-wide geometry, batch 1, mixer core only (no in_proj/out_proj)");
    const m2::Dims d = m2::cascade3_30b();
    const int batch = 1;
    Rng rng(0xBE4C4u);
    Weights w = make_weights(rng, d);
    // Realistic dynamics for repeated launches: A = -h, dt around 0.05-0.35 => dA < 1 for every head.
    for (int h = 0; h < d.nheads; ++h) {
        w.a_log[h] = std::log(static_cast<float>(h + 1));
        w.dt_bias[h] = -2.0f + 0.01f * static_cast<float>(h);
    }
    const int proj_dim = d.projected_dim(), conv_dim = d.conv_dim(), inter = d.intermediate();
    for (int seq : {1, 128}) {
        const int iters = seq == 1 ? 200 : 30;
        const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(seq) * proj_dim, 0.7f);
        DevBuf<float> d_proj, d_ws, d_out, d_conv, d_ssm, d_cw, d_cb, d_dtb, d_alog, d_D, d_nw;
        d_proj.upload(projected);
        d_ws.alloc(static_cast<std::size_t>(seq) * conv_dim);
        d_out.alloc(static_cast<std::size_t>(seq) * inter);
        d_conv.alloc(m2::conv_state_floats(batch, d));
        d_ssm.alloc(m2::ssm_state_floats(batch, d));
        d_cw.upload(w.conv_w);
        d_cb.upload(w.conv_b);
        d_dtb.upload(w.dt_bias);
        d_alog.upload(w.a_log);
        d_D.upload(w.d);
        d_nw.upload(w.norm_w);
        d_conv.zero();
        d_ssm.zero();
        m2::MixerParams gp = w.params;
        gp.conv_weight = d_cw.p;
        gp.conv_bias = d_cb.p;
        gp.dt_bias = d_dtb.p;
        gp.a_log = d_alog.p;
        gp.d = d_D.p;
        gp.norm_weight = d_nw.p;

        m2::MixerArgs ma;
        ma.projected = d_proj.p;
        ma.projected_stride = proj_dim;
        ma.conv_workspace = d_ws.p;
        ma.out_norm = d_out.p;
        ma.out_stride = inter;
        ma.conv_state = d_conv.p;
        ma.ssm_state = d_ssm.p;
        ma.batch = batch;
        ma.seq = seq;
        CUDA_CHECK(m2::mixer_cuda(ma, d, gp, nullptr));  // fill d_out with finite values for the norm stage
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        const auto timed = [&](auto&& fn) -> double {
            // Min over 5 trials after a 20-iteration warmup: the T=1 kernels are only a few microseconds, so a
            // single event pair shows clock-ramp / launch-gap noise (we saw 0.015 -> 0.085 ms across runs).
            for (int i = 0; i < 20; ++i) fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            double best = std::numeric_limits<double>::infinity();
            for (int trial = 0; trial < 5; ++trial) {
                CUDA_CHECK(cudaEventRecord(ev0, nullptr));
                for (int i = 0; i < iters; ++i) fn();
                CUDA_CHECK(cudaEventRecord(ev1, nullptr));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                best = std::min(best, static_cast<double>(ms) / iters);
            }
            return best;
        };

        m2::Conv1dArgs ca;
        ca.xbc = d_proj.p + d.xbc_offset();
        ca.xbc_stride = proj_dim;
        ca.weight = d_cw.p;
        ca.bias = d_cb.p;
        ca.y = d_ws.p;
        ca.y_stride = conv_dim;
        ca.conv_state = d_conv.p;
        ca.batch = batch;
        ca.seq = seq;
        const double t_conv = timed([&] { CUDA_CHECK(m2::conv1d_silu_cuda(ca, d, nullptr)); });

        m2::ScanArgs sa;
        sa.x = d_ws.p + d.x_offset();
        sa.x_stride = conv_dim;
        sa.b = d_ws.p + d.b_offset();
        sa.b_stride = conv_dim;
        sa.c = d_ws.p + d.c_offset();
        sa.c_stride = conv_dim;
        sa.dt = d_proj.p + d.dt_offset();
        sa.dt_stride = proj_dim;
        sa.a_log = d_alog.p;
        sa.dt_bias = d_dtb.p;
        sa.d = d_D.p;
        sa.y = d_out.p;
        sa.y_stride = inter;
        sa.ssm_state = d_ssm.p;
        sa.batch = batch;
        sa.seq = seq;
        const double t_scan = timed([&] { CUDA_CHECK(m2::selective_scan_cuda(sa, d, nullptr)); });

        m2::GatedNormArgs na;
        na.y = d_out.p;
        na.y_stride = inter;
        na.gate = d_proj.p + d.z_offset();
        na.gate_stride = proj_dim;
        na.weight = d_nw.p;
        na.out = d_out.p;
        na.out_stride = inter;
        na.rows = seq;
        const double t_norm = timed([&] { CUDA_CHECK(m2::gated_rmsnorm_cuda(na, inter, d.group_size(), gp.eps, nullptr)); });

        const double t_mix = timed([&] { CUDA_CHECK(m2::mixer_cuda(ma, d, gp, nullptr)); });
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        std::printf("  %-6s T=%3d (B=1, %3d iters x 5 trials, min): conv %.4f ms | scan %.4f ms | norm %.4f ms"
                    " | mixer total %.4f ms (%.1f tok/s)\n",
                    seq == 1 ? "decode" : "prompt", seq, iters, t_conv, t_scan, t_norm, t_mix,
                    static_cast<double>(seq) * 1000.0 / t_mix);
        check(t_mix > 0.0 && t_conv > 0.0 && t_scan > 0.0 && t_norm > 0.0,
              "bench " + std::to_string(seq) + "-token full-geometry mixer ran");
        std::fflush(stdout);
    }
}

#endif  // MAMBA2_PARITY_CUDA

}  // namespace m2_test
