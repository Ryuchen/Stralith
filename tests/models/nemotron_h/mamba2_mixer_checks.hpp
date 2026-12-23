// tests/models/nemotron_h/mamba2_mixer_checks.hpp - mixer core / end-to-end CPU forward and the HF torch golden
// vector checks (hf_mamba2_golden.inc); also runs the CUDA golden check when built with CUDA.
#pragma once

#include "mamba2_test_support.hpp"
#if defined(MAMBA2_PARITY_CUDA)
#include "mamba2_cuda_support.hpp"
#endif
#include "hf_mamba2_golden.inc"

namespace m2_test {

void test_mixer_core_and_forward() {
    section("mixer core + full forward: projected layout, prompt == chunked == decode, full geometry");
    Rng rng(0xA11CEu);
    // ---- small geometry, end-to-end in_proj -> core -> out_proj vs double oracle -------------------------
    {
        const m2::Dims d = tiny_dims(32, 4, 4, 8, 2, 4);
        const int batch = 2, seq = 6;
        Weights w = make_weights(rng, d);
        const std::vector<float> hidden_in = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.8f);
        std::vector<float> conv_st(m2::conv_state_floats(batch, d), 0.0f), ssm_st(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> out(static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.0f);
        m2::mamba2_forward_cpu(hidden_in.data(), batch, seq, d, w.params, w.proj, conv_st.data(), ssm_st.data(), out.data());

        // Independent double pipeline: in_proj, conv oracle, HF chunked scan, norm oracle, out_proj.
        const int tokens = batch * seq, hsz = d.hidden_size, inter = d.intermediate(), proj = d.projected_dim();
        std::vector<double> projected_d(static_cast<std::size_t>(tokens) * proj, 0.0);
        for (int r = 0; r < tokens; ++r)
            for (int o = 0; o < proj; ++o) {
                double acc = 0.0;
                for (int i = 0; i < hsz; ++i) acc += static_cast<double>(hidden_in[r * hsz + i]) * w.in_proj[o * hsz + i];
                projected_d[r * proj + o] = acc;
            }
        std::vector<float> proj_f = to_float(projected_d);
        // xBC slice -> conv oracle
        std::vector<float> xbc(static_cast<std::size_t>(tokens) * d.conv_dim());
        for (int r = 0; r < tokens; ++r)
            std::copy_n(proj_f.data() + r * proj + d.xbc_offset(), d.conv_dim(), xbc.data() + r * d.conv_dim());
        std::vector<double> conv_st_or(m2::conv_state_floats(batch, d), 0.0), xbc_conv_or;
        conv_oracle(xbc, w.conv_w, &w.conv_b, batch, seq, d.conv_dim(), d.conv_kernel, conv_st_or, xbc_conv_or);
        // -> scan oracle (note: HF chunked reference expects x with stride intermediate; build packed slices)
        ScanProblem sp;
        sp.dims = d;
        sp.batch = batch;
        sp.seq = seq;
        sp.chunk_size = 4;
        sp.x.assign(static_cast<std::size_t>(tokens) * inter, 0.0f);
        sp.b.assign(static_cast<std::size_t>(tokens) * d.ngroups * d.dstate, 0.0f);
        sp.c.assign(static_cast<std::size_t>(tokens) * d.ngroups * d.dstate, 0.0f);
        sp.dt_raw.assign(static_cast<std::size_t>(tokens) * d.nheads, 0.0f);
        for (int r = 0; r < tokens; ++r) {
            const double* row = &xbc_conv_or[r * d.conv_dim()];
            for (int i = 0; i < inter; ++i) sp.x[r * inter + i] = static_cast<float>(row[i]);
            for (int i = 0; i < d.ngroups * d.dstate; ++i) {
                sp.b[r * d.ngroups * d.dstate + i] = static_cast<float>(row[d.b_offset() + i]);
                sp.c[r * d.ngroups * d.dstate + i] = static_cast<float>(row[d.c_offset() + i]);
            }
            for (int h = 0; h < d.nheads; ++h) sp.dt_raw[r * d.nheads + h] = proj_f[r * proj + d.dt_offset() + h];
        }
        sp.a_log = w.a_log;
        sp.dt_bias = w.dt_bias;
        sp.d = w.d;
        const ScanRef sr = hf_chunk_scan_ref(sp);
        // -> gated norm oracle, gate = z slice
        std::vector<double> gate_d(static_cast<std::size_t>(tokens) * inter, 0.0);
        for (int r = 0; r < tokens; ++r)
            for (int i = 0; i < inter; ++i) gate_d[r * inter + i] = projected_d[r * proj + d.z_offset() + i];
        std::vector<double> norm_or;
        norm_oracle(to_double(sr.y), gate_d, w.norm_w, tokens, inter, d.group_size(), w.params.eps, false, norm_or);
        // -> out_proj
        std::vector<double> out_or(static_cast<std::size_t>(tokens) * hsz, 0.0);
        for (int r = 0; r < tokens; ++r)
            for (int o = 0; o < hsz; ++o) {
                double acc = 0.0;
                for (int i = 0; i < inter; ++i) acc += norm_or[r * inter + i] * w.out_proj[o * inter + i];
                out_or[r * hsz + o] = acc;
            }
        expect_close("full forward (CPU) vs double oracle", out, to_float(out_or), 2e-5, 5e-5);
        expect_close("full forward final conv state vs double oracle", conv_st, to_float(conv_st_or), 1e-6, 1e-6);
        expect_close("full forward final ssm state vs double oracle", ssm_st, sr.final_state, 2e-5, 5e-5);

        // Prompt == chunked [2,4] == token-by-token, with carried state.
        auto run_forward_chunks = [&](const std::vector<int>& splits) {
            std::vector<float> cs(m2::conv_state_floats(batch, d), 0.0f), ss(m2::ssm_state_floats(batch, d), 0.0f);
            std::vector<float> y(static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.0f);
            int t0 = 0;
            for (int len : splits) {
                std::vector<float> hchunk(static_cast<std::size_t>(batch) * len * d.hidden_size);
                for (int b = 0; b < batch; ++b)
                    std::copy_n(hidden_in.data() + (static_cast<std::size_t>(b) * seq + t0) * d.hidden_size,
                                len * d.hidden_size, hchunk.data() + static_cast<std::size_t>(b) * len * d.hidden_size);
                std::vector<float> ochunk(static_cast<std::size_t>(batch) * len * d.hidden_size);
                m2::mamba2_forward_cpu(hchunk.data(), batch, len, d, w.params, w.proj, cs.data(), ss.data(), ochunk.data());
                for (int b = 0; b < batch; ++b)
                    std::copy_n(ochunk.data() + static_cast<std::size_t>(b) * len * d.hidden_size, len * d.hidden_size,
                                y.data() + (static_cast<std::size_t>(b) * seq + t0) * d.hidden_size);
                t0 += len;
            }
            return std::make_tuple(y, cs, ss);
        };
        auto [y_split, cs_split, ss_split] = run_forward_chunks({2, 4});
        expect_close("full forward split [2,4] vs full prompt", y_split, out, 1e-6, 1e-6);
        expect_close("split final conv state vs full", cs_split, conv_st, 1e-7, 1e-7);
        expect_close("split final ssm state vs full", ss_split, ssm_st, 1e-6, 1e-6);

        auto [y_dec, cs_dec, ss_dec] = run_forward_chunks({1, 1, 1, 1, 1, 1});
        expect_close("full forward token-by-token vs full prompt", y_dec, out, 1e-6, 1e-6);
        expect_close("decode final conv state vs full", cs_dec, conv_st, 1e-7, 1e-7);
        expect_close("decode final ssm state vs full", ss_dec, ssm_st, 1e-6, 1e-6);

        // Conv state layout: after a prompt of >= K tokens the state is the last K xBC rows, oldest first.
        // Recompute the xBC rows from the independent double projection.
        bool conv_layout_ok = true;
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < d.conv_dim(); ++c)
                for (int k = 0; k < d.conv_kernel; ++k) {
                    const int t = seq - d.conv_kernel + k;
                    const float want_row = proj_f[(static_cast<std::size_t>(b) * seq + t) * proj + d.xbc_offset() + c];
                    conv_layout_ok = conv_layout_ok && std::fabs(conv_st[(static_cast<std::size_t>(b) * d.conv_dim() + c) * d.conv_kernel + k] - want_row) < 1e-6f;
                }
        check(conv_layout_ok, "conv_state after prompt == last K xBC rows, oldest first (HF cache layout)");
    }

    // ---- full Cascade geometry: mixer core at real widths, HF chunk oracle (chunk 2 and 128) --------------
    {
        const m2::Dims d = m2::cascade3_30b();
        const int batch = 1, seq = 5;
        Weights w = make_weights(rng, d);
        std::vector<float> projected = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.7f);
        std::vector<float> cs(m2::conv_state_floats(batch, d), 0.0f), ss(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> out_norm(static_cast<std::size_t>(batch) * seq * d.intermediate(), 0.0f);
        m2::MixerArgs ma;
        ma.projected = projected.data();
        ma.projected_stride = d.projected_dim();
        ma.out_norm = out_norm.data();
        ma.out_stride = d.intermediate();
        ma.conv_state = cs.data();
        ma.ssm_state = ss.data();
        ma.batch = batch;
        ma.seq = seq;
        m2::mixer_core_cpu(ma, d, w.params);

        std::vector<float> xbc(static_cast<std::size_t>(batch) * seq * d.conv_dim());
        for (int r = 0; r < batch * seq; ++r)
            std::copy_n(projected.data() + r * d.projected_dim() + d.xbc_offset(), d.conv_dim(), xbc.data() + r * d.conv_dim());
        std::vector<double> conv_or(m2::conv_state_floats(batch, d), 0.0), xbc_conv_or;
        conv_oracle(xbc, w.conv_w, &w.conv_b, batch, seq, d.conv_dim(), d.conv_kernel, conv_or, xbc_conv_or);

        ScanProblem sp;
        sp.dims = d;
        sp.batch = batch;
        sp.seq = seq;
        sp.chunk_size = 2;
        sp.x.assign(static_cast<std::size_t>(batch) * seq * d.intermediate(), 0.0f);
        sp.b.assign(static_cast<std::size_t>(batch) * seq * d.ngroups * d.dstate, 0.0f);
        sp.c.assign(static_cast<std::size_t>(batch) * seq * d.ngroups * d.dstate, 0.0f);
        sp.dt_raw.assign(static_cast<std::size_t>(batch) * seq * d.nheads, 0.0f);
        for (int r = 0; r < batch * seq; ++r) {
            const double* row = &xbc_conv_or[r * d.conv_dim()];
            for (int i = 0; i < d.intermediate(); ++i) sp.x[r * d.intermediate() + i] = static_cast<float>(row[i]);
            for (int i = 0; i < d.ngroups * d.dstate; ++i) {
                sp.b[r * d.ngroups * d.dstate + i] = static_cast<float>(row[d.b_offset() + i]);
                sp.c[r * d.ngroups * d.dstate + i] = static_cast<float>(row[d.c_offset() + i]);
            }
            for (int h = 0; h < d.nheads; ++h) sp.dt_raw[r * d.nheads + h] = projected[r * d.projected_dim() + d.dt_offset() + h];
        }
        sp.a_log = w.a_log;
        sp.dt_bias = w.dt_bias;
        sp.d = w.d;

        for (int chunk : {2, 128, 4}) {
            ScanProblem pc = sp;
            pc.chunk_size = chunk;
            const ScanRef sr = hf_chunk_scan_ref(pc);
            std::vector<double> gate_d(static_cast<std::size_t>(batch) * seq * d.intermediate(), 0.0);
            for (int r = 0; r < batch * seq; ++r)
                for (int i = 0; i < d.intermediate(); ++i)
                    gate_d[r * d.intermediate() + i] = projected[r * d.projected_dim() + d.z_offset() + i];
            std::vector<double> norm_or;
            norm_oracle(to_double(sr.y), gate_d, w.norm_w, batch * seq, d.intermediate(), d.group_size(), w.params.eps, false, norm_or);
            expect_close("full geometry mixer core vs double oracle, chunk=" + std::to_string(chunk), out_norm, to_float(norm_or), 1e-5, 2e-5);
            expect_close("full geometry final ssm state, chunk=" + std::to_string(chunk), ss, sr.final_state, 1e-5, 2e-5);
        }
        expect_close("full geometry final conv state vs double oracle", cs, to_float(conv_or), 1e-6, 1e-6);
    }

    // ---- full width end-to-end forward (in_proj/out_proj at 2688 x 10304 / 4096 x 2688) -------------------
    {
        const m2::Dims d = m2::cascade3_30b();
        const int batch = 1, seq = 2;
        Weights w = make_weights(rng, d);
        const std::vector<float> hidden_in = make_normal(rng, static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.6f);
        std::vector<float> cs(m2::conv_state_floats(batch, d), 0.0f), ss(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> out(static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.0f);
        m2::mamba2_forward_cpu(hidden_in.data(), batch, seq, d, w.params, w.proj, cs.data(), ss.data(), out.data());
        // Compare out_proj(out_norm) independently: compute out_norm via a second core run and project in double.
        std::vector<float> projected(static_cast<std::size_t>(batch) * seq * d.projected_dim(), 0.0f);
        for (int r = 0; r < batch * seq; ++r)
            for (int o = 0; o < d.projected_dim(); ++o) {
                double acc = 0.0;
                for (int i = 0; i < d.hidden_size; ++i)
                    acc += static_cast<double>(hidden_in[r * d.hidden_size + i]) * w.in_proj[o * d.hidden_size + i];
                projected[r * d.projected_dim() + o] = static_cast<float>(acc);
            }
        // tiny fixture: compare the full forward against in_proj->core->out_proj composed from the reference parts
        std::vector<float> cs2(m2::conv_state_floats(batch, d), 0.0f), ss2(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> out_norm(static_cast<std::size_t>(batch) * seq * d.intermediate(), 0.0f);
        m2::MixerArgs ma;
        ma.projected = projected.data();
        ma.projected_stride = d.projected_dim();
        ma.out_norm = out_norm.data();
        ma.out_stride = d.intermediate();
        ma.conv_state = cs2.data();
        ma.ssm_state = ss2.data();
        ma.batch = batch;
        ma.seq = seq;
        m2::mixer_core_cpu(ma, d, w.params);
        std::vector<float> out2(static_cast<std::size_t>(batch) * seq * d.hidden_size, 0.0f);
        for (int r = 0; r < batch * seq; ++r)
            for (int o = 0; o < d.hidden_size; ++o) {
                double acc = 0.0;
                for (int i = 0; i < d.intermediate(); ++i) acc += out_norm[r * d.intermediate() + i] * w.out_proj[o * d.intermediate() + i];
                out2[r * d.hidden_size + o] = static_cast<float>(acc);
            }
        expect_close("full width 2688 forward == in_proj->core->out_proj", out, out2, 1e-5, 2e-5);
        expect_close("full width states == core states", cs, cs2, 0.0, 0.0);
        expect_close("full width ssm states == core ssm states", ss, ss2, 0.0, 0.0);
    }
}

void test_hf_golden() {
    section("HF torch golden vectors (hf_mamba2_golden.inc from the real NemotronHMamba2Mixer.torch_forward)");
    using namespace hf_golden;
    const m2::Dims d = [&] {
        m2::Dims x;
        x.hidden_size = kHiddenSize;
        x.nheads = kHeads;
        x.head_dim = kHeadDim;
        x.dstate = kDstate;
        x.ngroups = kGroups;
        x.conv_kernel = kConvKernel;
        x.dt_min = kDtMin;
        x.dt_max = kDtMax;
        return x;
    }();
    check(d.valid(), "golden dims valid");
    check(d.intermediate() == kIntermediate && d.conv_dim() == kConvDim && d.projected_dim() == kProjDim,
          "golden geometry constants agree with Dims");
    check(sizeof(kInProj) / sizeof(float) == static_cast<std::size_t>(kProjDim) * kHiddenSize, "kInProj size");
    check(sizeof(kOutProj) / sizeof(float) == static_cast<std::size_t>(kHiddenSize) * kIntermediate, "kOutProj size");
    check(sizeof(kHiddenInput) / sizeof(float) == static_cast<std::size_t>(kBatch) * kSeq * kHiddenSize, "kHiddenInput size");
    check(sizeof(kHfOutDecode) / sizeof(float) == static_cast<std::size_t>(kBatch) * kSeq * kHiddenSize, "kHfOutDecode size");

    m2::MixerParams params;
    params.conv_weight = kConvWeight;
    params.conv_bias = kConvBias;
    params.dt_bias = kDtBias;
    params.a_log = kALog;
    params.d = kD;
    params.norm_weight = kNormWeight;
    params.eps = kEps;
    m2::MixerWeights wts;
    wts.in_proj = kInProj;
    wts.in_proj_bias = nullptr;
    wts.out_proj = kOutProj;
    wts.out_proj_bias = nullptr;

    const int batch = kBatch, seq = kSeq;
    const std::size_t out_n = static_cast<std::size_t>(batch) * seq * kHiddenSize;

    // 1. Full CPU forward from a zero state.
    std::vector<float> cs(m2::conv_state_floats(batch, d), 0.0f), ss(m2::ssm_state_floats(batch, d), 0.0f);
    std::vector<float> out(out_n, 0.0f);
    m2::mamba2_forward_cpu(kHiddenInput, batch, seq, d, params, wts, cs.data(), ss.data(), out.data());
    const std::vector<float> hf_decode_out(kHfOutDecode, kHfOutDecode + out_n);
    const std::vector<float> hf_fixed_out(kHfOutFixedPrompt, kHfOutFixedPrompt + out_n);
    const std::vector<float> hf_orig_out(kHfOutOrigPrompt, kHfOutOrigPrompt + out_n);
    expect_close("CPU forward vs HF cached decode branch (torch_forward)", out, hf_decode_out, 5e-5, 2e-4);
    expect_close("CPU forward vs HF fixed-group prompt branch", out, hf_fixed_out, 5e-5, 2e-4);
    expect_different("CPU forward vs shipped HF prompt branch (the h%ngroups bug) -- documented mismatch", out, hf_orig_out, 1e-1);

    // 2. Final states vs what the HF fixed prompt cache holds (conv (b,conv_dim,K), ssm (b,h,p,n)).
    const std::vector<float> hf_conv_state(kHfConvState, kHfConvState + sizeof(kHfConvState) / sizeof(float));
    const std::vector<float> hf_ssm_state(kHfSsmState, kHfSsmState + sizeof(kHfSsmState) / sizeof(float));
    expect_close("CPU final conv_state vs HF cache.conv_states", cs, hf_conv_state, 2e-5, 1e-4);
    expect_close("CPU final ssm_state vs HF cache.ssm_states", ss, hf_ssm_state, 5e-5, 2e-4);

    // 3. Mixer core on the projected states from the HF in_proj against the captured out_proj input.
    const std::vector<float> projected(kProjected, kProjected + static_cast<std::size_t>(batch) * seq * kProjDim);
    const std::vector<float> hf_norm_decode(kHfOutNormDecode, kHfOutNormDecode + static_cast<std::size_t>(batch) * seq * kIntermediate);
    const std::vector<float> hf_norm_orig(kHfOutNormOrigPrompt, kHfOutNormOrigPrompt + static_cast<std::size_t>(batch) * seq * kIntermediate);
    {
        std::vector<float> cs2(m2::conv_state_floats(batch, d), 0.0f), ss2(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> norm(static_cast<std::size_t>(batch) * seq * kIntermediate, 0.0f);
        m2::MixerArgs ma;
        ma.projected = projected.data();
        ma.projected_stride = kProjDim;
        ma.out_norm = norm.data();
        ma.out_stride = kIntermediate;
        ma.conv_state = cs2.data();
        ma.ssm_state = ss2.data();
        ma.batch = batch;
        ma.seq = seq;
        m2::mixer_core_cpu(ma, d, params);
        expect_close("CPU mixer core on HF projected states vs HF out_proj input (decode)", norm, hf_norm_decode, 5e-5, 2e-4);
        expect_different("CPU mixer core vs shipped prompt out_proj input (buggy group map)", norm, hf_norm_orig, 1e-1);
        expect_close("core final conv_state vs HF cache", cs2, hf_conv_state, 2e-5, 1e-4);
        expect_close("core final ssm_state vs HF cache", ss2, hf_ssm_state, 5e-5, 2e-4);
    }

    // 4. Per-token CPU decode equals the prompt and the HF cached decode branch.
    {
        std::vector<float> csd(m2::conv_state_floats(batch, d), 0.0f), ssd(m2::ssm_state_floats(batch, d), 0.0f);
        std::vector<float> dec(out_n, 0.0f);
        for (int t = 0; t < seq; ++t) {
            std::vector<float> htok(static_cast<std::size_t>(batch) * kHiddenSize);
            for (int b = 0; b < batch; ++b)
                std::copy_n(kHiddenInput + (static_cast<std::size_t>(b) * seq + t) * kHiddenSize, kHiddenSize,
                            htok.data() + static_cast<std::size_t>(b) * kHiddenSize);
            std::vector<float> otok(static_cast<std::size_t>(batch) * kHiddenSize);
            m2::mamba2_forward_cpu(htok.data(), batch, 1, d, params, wts, csd.data(), ssd.data(), otok.data());
            for (int b = 0; b < batch; ++b)
                std::copy_n(otok.data() + static_cast<std::size_t>(b) * kHiddenSize, kHiddenSize,
                            dec.data() + (static_cast<std::size_t>(b) * seq + t) * kHiddenSize);
        }
        expect_close("CPU token-by-token decode vs HF cached decode branch", dec, hf_decode_out, 5e-5, 2e-4);
        expect_close("CPU token-by-token decode vs CPU prompt", dec, out, 1e-6, 1e-6);
        expect_close("decode final conv state vs HF cache", csd, hf_conv_state, 2e-5, 1e-4);
        expect_close("decode final ssm state vs HF cache", ssd, hf_ssm_state, 5e-5, 2e-4);
    }

#if defined(MAMBA2_PARITY_CUDA)
    // 5. CUDA mixer core on the same projected states against the HF captured out_proj input and states.
    {
        // The golden weights are host constexpr arrays: upload them once and point the device params at the copies.
        Weights gw;
        gw.conv_w.assign(kConvWeight, kConvWeight + sizeof(kConvWeight) / sizeof(float));
        gw.conv_b.assign(kConvBias, kConvBias + sizeof(kConvBias) / sizeof(float));
        gw.dt_bias.assign(kDtBias, kDtBias + sizeof(kDtBias) / sizeof(float));
        gw.a_log.assign(kALog, kALog + sizeof(kALog) / sizeof(float));
        gw.d.assign(kD, kD + sizeof(kD) / sizeof(float));
        gw.norm_w.assign(kNormWeight, kNormWeight + sizeof(kNormWeight) / sizeof(float));
        gw.params = params;
        DevWeights dw;
        dw.upload(gw);
        const std::size_t conv_n = m2::conv_state_floats(batch, d);
        const std::size_t ssm_n = m2::ssm_state_floats(batch, d);
        const std::size_t norm_n = static_cast<std::size_t>(batch) * seq * kIntermediate;
        DevBuf<float> d_proj, d_ws, d_norm, d_conv, d_ssm;
        d_proj.upload(projected);
        d_ws.alloc(static_cast<std::size_t>(batch) * seq * kConvDim);
        d_norm.alloc(norm_n);
        d_conv.alloc(conv_n);
        d_ssm.alloc(ssm_n);
        d_conv.zero();
        d_ssm.zero();
        m2::MixerArgs ma;
        ma.projected = d_proj.p;
        ma.projected_stride = kProjDim;
        ma.conv_workspace = d_ws.p;
        ma.out_norm = d_norm.p;
        ma.out_stride = kIntermediate;
        ma.conv_state = d_conv.p;
        ma.ssm_state = d_ssm.p;
        ma.batch = batch;
        ma.seq = seq;
        CUDA_CHECK(m2::mixer_cuda(ma, d, dw.params, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        expect_close("CUDA mixer core on HF projected states vs HF out_proj input", d_norm.download(), hf_norm_decode, 1e-4, 5e-4);
        expect_close("CUDA final conv_state vs HF cache", d_conv.download(), hf_conv_state, 1e-4, 5e-4);
        expect_close("CUDA final ssm_state vs HF cache", d_ssm.download(), hf_ssm_state, 1e-4, 5e-4);
    }
#endif
}

}  // namespace m2_test
