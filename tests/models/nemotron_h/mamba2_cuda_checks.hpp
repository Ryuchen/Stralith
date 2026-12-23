// tests/models/nemotron_h/mamba2_cuda_checks.hpp - GPU parity on small shapes and full geometry, prompt == chunked
// == per-token decode, stage-level checks, and the optional benchmark.
#pragma once

#include "mamba2_cuda_support.hpp"

namespace m2_test {

/// Returns false when no CUDA device is visible (the caller maps that to exit code 77 / ctest SKIP).
bool test_cuda_parity(const bool bench) {
    section("CUDA parity: small shapes, full 2688-wide geometry, prompt == chunked == decode");
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::printf("  no CUDA device visible: GPU parity skipped (CPU checks above still ran)\n");
        return false;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("  GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    Rng rng(0xC0DA5u);
    // ---- tiny geometry, three shapes: 1 token, 7 tokens, 7 tokens split [3,4] -----------------------------
    {
        const m2::Dims d = tiny_dims(32, 4, 4, 8, 2, 4);
        const int batch = 2;
        Weights w = make_weights(rng, d);
        DevWeights dw;
        dw.upload(w);
        for (int seq : {1, 7}) {
            const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.7f);
            const std::vector<float> init_conv(m2::conv_state_floats(batch, d), 0.0f);
            const std::vector<float> init_ssm(m2::ssm_state_floats(batch, d), 0.0f);
            cuda_mixer_parity("tiny T=" + std::to_string(seq), d, batch, seq, projected, init_conv, init_ssm, w.params,
                              w.conv_w, w.conv_b, w.dt_bias, w.a_log, w.d, w.norm_w, 2e-5, 5e-5);
        }

        // GPU prompt == GPU split chunks == GPU token-by-token (carried states).
        const int seq = 7;
        const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.7f);
        const int proj_dim = d.projected_dim(), inter = d.intermediate(), conv_dim = d.conv_dim();
        const std::size_t conv_n = m2::conv_state_floats(batch, d), ssm_n = m2::ssm_state_floats(batch, d);

        DevBuf<float> d_proj, d_ws, d_out, d_conv, d_ssm;
        d_proj.upload(projected);
        d_ws.alloc(static_cast<std::size_t>(batch) * seq * conv_dim);
        d_out.alloc(static_cast<std::size_t>(batch) * seq * inter);
        d_conv.alloc(conv_n);
        d_ssm.alloc(ssm_n);
        d_conv.zero();
        d_ssm.zero();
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
        CUDA_CHECK(m2::mixer_cuda(ma, d, dw.params, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<float> full_out = d_out.download();
        const std::vector<float> full_conv = d_conv.download();
        const std::vector<float> full_ssm = d_ssm.download();

        // CPU reference for the same prompt.
        std::vector<float> cpu_out(static_cast<std::size_t>(batch) * seq * inter, 0.0f);
        std::vector<float> cpu_conv = std::vector<float>(conv_n, 0.0f), cpu_ssm(ssm_n, 0.0f);
        std::vector<float> cpu_ws(static_cast<std::size_t>(batch) * seq * conv_dim, 0.0f);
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
        m2::mixer_core_cpu(ca, d, w.params);
        expect_close("GPU prompt vs CPU prompt (tiny, T=7)", full_out, cpu_out, 2e-5, 5e-5);
        expect_close("GPU prompt final ssm vs CPU", full_ssm, cpu_ssm, 2e-5, 5e-5);

        // Split [3,4] keeping the same device state buffers (state carried).
        d_conv.zero();
        d_ssm.zero();
        std::vector<float> split_out(static_cast<std::size_t>(batch) * seq * inter, 0.0f);
        for (auto [t0, len] : {std::pair<int, int>{0, 3}, std::pair<int, int>{3, 4}}) {
            // Per-batch slices make the token window contiguous per batch; run one batch at a time.
            for (int b = 0; b < batch; ++b) {
                m2::MixerArgs mc = ma;
                mc.batch = 1;
                mc.seq = len;
                mc.projected = d_proj.p + (static_cast<std::size_t>(b) * seq + t0) * proj_dim;
                mc.conv_workspace = d_ws.p;
                mc.out_norm = d_out.p;
                mc.conv_state = d_conv.p + static_cast<std::size_t>(b) * conv_dim * d.conv_kernel;
                mc.ssm_state = d_ssm.p + static_cast<std::size_t>(b) * d.nheads * d.head_dim * d.dstate;
                CUDA_CHECK(m2::mixer_cuda(mc, d, dw.params, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                const std::vector<float> ochunk = d_out.download();
                for (int t = 0; t < len; ++t)
                    std::copy_n(ochunk.data() + static_cast<std::size_t>(t) * inter, inter,
                                split_out.data() + (static_cast<std::size_t>(b) * seq + t0 + t) * inter);
            }
        }
        expect_close("GPU split [3,4] vs GPU prompt", split_out, full_out, 1e-5, 2e-5);
        expect_close("GPU split final conv state vs full", d_conv.download(), full_conv, 1e-6, 1e-6);
        expect_close("GPU split final ssm state vs full", d_ssm.download(), full_ssm, 1e-5, 2e-5);

        // Token-by-token GPU decode.
        d_conv.zero();
        d_ssm.zero();
        std::vector<float> dec_out(static_cast<std::size_t>(batch) * seq * inter, 0.0f);
        for (int t = 0; t < seq; ++t) {
            for (int b = 0; b < batch; ++b) {
                m2::MixerArgs md = ma;
                md.batch = 1;
                md.seq = 1;
                md.projected = d_proj.p + (static_cast<std::size_t>(b) * seq + t) * proj_dim;
                md.conv_workspace = d_ws.p;
                md.out_norm = d_out.p;
                md.conv_state = d_conv.p + static_cast<std::size_t>(b) * conv_dim * d.conv_kernel;
                md.ssm_state = d_ssm.p + static_cast<std::size_t>(b) * d.nheads * d.head_dim * d.dstate;
                CUDA_CHECK(m2::mixer_cuda(md, d, dw.params, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                const std::vector<float> otok = d_out.download();
                std::copy_n(otok.data(), inter, dec_out.data() + (static_cast<std::size_t>(b) * seq + t) * inter);
            }
        }
        expect_close("GPU token-by-token decode vs GPU prompt", dec_out, full_out, 1e-5, 2e-5);
        expect_close("GPU decode final ssm state vs full", d_ssm.download(), full_ssm, 1e-5, 2e-5);
    }

    // ---- full Cascade geometry: parity at T=1 and T=17, plus stage-level checks and the prompt/decode state ----
    {
        const m2::Dims d = m2::cascade3_30b();
        const int batch = 1;
        Weights w = make_weights(rng, d);
        DevWeights dw;
        dw.upload(w);
        for (int seq : {1, 17}) {
            const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.7f);
            const std::vector<float> init_conv(m2::conv_state_floats(batch, d), 0.0f);
            const std::vector<float> init_ssm(m2::ssm_state_floats(batch, d), 0.0f);
            cuda_mixer_parity("full geometry T=" + std::to_string(seq), d, batch, seq, projected, init_conv, init_ssm,
                              w.params, w.conv_w, w.conv_b, w.dt_bias, w.a_log, w.d, w.norm_w, 2e-5, 5e-5);
        }
        // Full geometry with a nonzero initial state at T=17 (chunked prefill continuation).
        {
            const int seq = 17;
            const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.7f);
            const std::vector<float> init_conv = make_normal(rng, m2::conv_state_floats(batch, d), 0.5f);
            const std::vector<float> init_ssm = make_normal(rng, m2::ssm_state_floats(batch, d), 0.15f);
            cuda_mixer_parity("full geometry T=17 with carried state", d, batch, seq, projected, init_conv, init_ssm,
                              w.params, w.conv_w, w.conv_b, w.dt_bias, w.a_log, w.d, w.norm_w, 2e-5, 5e-5);
        }

        // GPU full-geometry prompt (T=17) vs GPU split [9,8] vs GPU token-by-token: reuse the CPU reference too.
        {
            const int seq = 17, proj_dim = d.projected_dim(), inter = d.intermediate(), conv_dim = d.conv_dim();
            const std::size_t conv_n = m2::conv_state_floats(batch, d), ssm_n = m2::ssm_state_floats(batch, d);
            const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * proj_dim, 0.7f);
            DevBuf<float> d_proj, d_ws, d_out, d_conv, d_ssm;
            d_proj.upload(projected);
            d_ws.alloc(static_cast<std::size_t>(batch) * seq * conv_dim);
            d_out.alloc(static_cast<std::size_t>(batch) * seq * inter);
            d_conv.alloc(conv_n);
            d_ssm.alloc(ssm_n);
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
            d_conv.zero();
            d_ssm.zero();
            CUDA_CHECK(m2::mixer_cuda(ma, d, dw.params, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::vector<float> full_out = d_out.download();
            const std::vector<float> full_ssm = d_ssm.download();

            std::vector<float> cpu_out(static_cast<std::size_t>(batch) * seq * inter, 0.0f);
            std::vector<float> cpu_conv(conv_n, 0.0f), cpu_ssm(ssm_n, 0.0f);
            std::vector<float> cpu_ws(static_cast<std::size_t>(batch) * seq * conv_dim, 0.0f);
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
            m2::mixer_core_cpu(ca, d, w.params);
            expect_close("full geometry GPU prompt vs CPU prompt (T=17)", full_out, cpu_out, 2e-5, 5e-5);
            expect_close("full geometry GPU final ssm vs CPU (T=17)", full_ssm, cpu_ssm, 2e-5, 5e-5);

            // split [9,8] on GPU
            d_conv.zero();
            d_ssm.zero();
            std::vector<float> split_out(static_cast<std::size_t>(seq) * inter, 0.0f);
            for (auto [t0, len] : {std::pair<int, int>{0, 9}, std::pair<int, int>{9, 8}}) {
                m2::MixerArgs mc = ma;
                mc.seq = len;
                mc.projected = d_proj.p + static_cast<std::size_t>(t0) * proj_dim;
                mc.out_norm = d_out.p;
                CUDA_CHECK(m2::mixer_cuda(mc, d, dw.params, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                const std::vector<float> ochunk = d_out.download();
                std::copy_n(ochunk.data(), static_cast<std::size_t>(len) * inter, split_out.data() + static_cast<std::size_t>(t0) * inter);
            }
            expect_close("full geometry GPU split [9,8] vs GPU prompt", split_out, full_out, 1e-5, 2e-5);
            expect_close("full geometry GPU split final ssm vs full", d_ssm.download(), full_ssm, 1e-5, 2e-5);

            // token-by-token decode on GPU
            d_conv.zero();
            d_ssm.zero();
            std::vector<float> dec_out(static_cast<std::size_t>(seq) * inter, 0.0f);
            for (int t = 0; t < seq; ++t) {
                m2::MixerArgs md = ma;
                md.seq = 1;
                md.projected = d_proj.p + static_cast<std::size_t>(t) * proj_dim;
                md.out_norm = d_out.p;
                CUDA_CHECK(m2::mixer_cuda(md, d, dw.params, nullptr));
                CUDA_CHECK(cudaDeviceSynchronize());
                const std::vector<float> otok = d_out.download();
                std::copy_n(otok.data(), inter, dec_out.data() + static_cast<std::size_t>(t) * inter);
            }
            expect_close("full geometry GPU token-by-token decode vs GPU prompt", dec_out, full_out, 1e-5, 2e-5);
            expect_close("full geometry GPU decode final ssm vs full", d_ssm.download(), full_ssm, 1e-5, 2e-5);
        }

        // Stage-level CUDA vs CPU at full geometry, T=17 (conv, scan, norm separately).
        {
            const int seq = 17;
            const std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(seq) * d.projected_dim(), 0.7f);
            const int proj_dim = d.projected_dim(), conv_dim = d.conv_dim(), inter = d.intermediate();
            // CPU stages
            std::vector<float> cpu_conv_n = std::vector<float>(m2::conv_state_floats(1, d), 0.0f), cpu_ssm_n(m2::ssm_state_floats(1, d), 0.0f);
            std::vector<float> cpu_ws(static_cast<std::size_t>(seq) * conv_dim, 0.0f), cpu_y(static_cast<std::size_t>(seq) * inter, 0.0f);
            std::vector<float> cpu_outn(static_cast<std::size_t>(seq) * inter, 0.0f);
            m2::Conv1dArgs cc;
            cc.xbc = projected.data() + d.xbc_offset();
            cc.xbc_stride = proj_dim;
            cc.weight = w.conv_w.data();
            cc.bias = w.conv_b.data();
            cc.y = cpu_ws.data();
            cc.conv_state = cpu_conv_n.data();
            cc.batch = 1;
            cc.seq = seq;
            m2::conv1d_silu_cpu(cc, d);
            m2::ScanArgs cs;
            cs.x = cpu_ws.data() + d.x_offset();
            cs.x_stride = conv_dim;
            cs.b = cpu_ws.data() + d.b_offset();
            cs.b_stride = conv_dim;
            cs.c = cpu_ws.data() + d.c_offset();
            cs.c_stride = conv_dim;
            cs.dt = projected.data() + d.dt_offset();
            cs.dt_stride = proj_dim;
            cs.a_log = w.a_log.data();
            cs.dt_bias = w.dt_bias.data();
            cs.d = w.d.data();
            cs.y = cpu_y.data();
            cs.y_stride = inter;
            cs.ssm_state = cpu_ssm_n.data();
            cs.batch = 1;
            cs.seq = seq;
            m2::selective_scan_cpu(cs, d);
            m2::GatedNormArgs cn;
            cn.y = cpu_y.data();
            cn.gate = projected.data() + d.z_offset();
            cn.gate_stride = proj_dim;
            cn.weight = w.norm_w.data();
            cn.out = cpu_outn.data();
            cn.rows = seq;
            m2::gated_rmsnorm_cpu(cn, inter, d.group_size(), w.params.eps);

            // GPU stages
            DevBuf<float> d_proj, d_ws, d_y, d_outn, d_conv, d_ssm;
            d_proj.upload(projected);
            d_ws.alloc(cpu_ws.size());
            d_y.alloc(cpu_y.size());
            d_outn.alloc(cpu_outn.size());
            d_conv.alloc(m2::conv_state_floats(1, d));
            d_ssm.alloc(m2::ssm_state_floats(1, d));
            d_conv.zero();
            d_ssm.zero();
            m2::Conv1dArgs gc = cc;
            gc.xbc = d_proj.p + d.xbc_offset();
            gc.y = d_ws.p;
            gc.conv_state = d_conv.p;
            gc.weight = dw.params.conv_weight;
            gc.bias = dw.params.conv_bias;
            CUDA_CHECK(m2::conv1d_silu_cuda(gc, d, nullptr));
            m2::ScanArgs gs = cs;
            gs.x = d_ws.p + d.x_offset();
            gs.b = d_ws.p + d.b_offset();
            gs.c = d_ws.p + d.c_offset();
            gs.dt = d_proj.p + d.dt_offset();
            gs.y = d_y.p;
            gs.ssm_state = d_ssm.p;
            gs.a_log = dw.params.a_log;
            gs.dt_bias = dw.params.dt_bias;
            gs.d = dw.params.d;
            CUDA_CHECK(m2::selective_scan_cuda(gs, d, nullptr));
            m2::GatedNormArgs gn = cn;
            gn.y = d_y.p;
            gn.gate = d_proj.p + d.z_offset();
            gn.out = d_outn.p;
            gn.weight = dw.params.norm_weight;
            CUDA_CHECK(m2::gated_rmsnorm_cuda(gn, inter, d.group_size(), dw.params.eps, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            expect_close("stage conv1d+SiLU GPU vs CPU (full geometry, T=17)", d_ws.download(), cpu_ws, 1e-5, 2e-5);
            expect_close("stage selective scan GPU vs CPU (full geometry, T=17)", d_y.download(), cpu_y, 2e-5, 5e-5);
            expect_close("stage gated RMSNorm GPU vs CPU (full geometry, T=17)", d_outn.download(), cpu_outn, 1e-4, 5e-4);
            expect_close("stage conv state GPU vs CPU", d_conv.download(), cpu_conv_n, 1e-6, 1e-6);
            expect_close("stage ssm state GPU vs CPU", d_ssm.download(), cpu_ssm_n, 2e-5, 5e-5);

            // no initial state => zero-state reset via reset_state_cuda
            CUDA_CHECK(m2::reset_state_cuda(d_conv.p, d_ssm.p, 1, d, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            bool all_zero = true;
            for (float v : d_conv.download()) all_zero = all_zero && v == 0.0f;
            for (float v : d_ssm.download()) all_zero = all_zero && v == 0.0f;
            check(all_zero, "reset_state_cuda zeroes both states");
        }
    }

    if (bench) run_cuda_bench();
    return true;
}

}  // namespace m2_test
