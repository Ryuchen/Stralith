// tests/models/nemotron_h/mamba2_cpu_checks.hpp - CPU-only sections: geometry, conv1d+SiLU, selective scan,
// head->group map, gated RMSNorm (property traps included).
#pragma once

#include "mamba2_test_support.hpp"

namespace m2_test {

void test_geometry() {
    section("geometry: Cascade-3-30B-A3B");
    const m2::Dims d = m2::cascade3_30b();
    check(d.valid(), "Dims::valid()");
    check(d.hidden_size == 2688, "hidden_size == 2688");
    check(d.nheads == 64, "mamba_num_heads == 64");
    check(d.head_dim == 64, "mamba_head_dim == 64");
    check(d.dstate == 128, "ssm_state_size == 128");
    check(d.ngroups == 8, "n_groups == 8");
    check(d.conv_kernel == 4, "conv_kernel == 4");
    check(d.intermediate() == 4096, "intermediate == 64*64 == 4096");
    check(d.conv_dim() == 6144, "conv_dim == 4096 + 2*8*128 == 6144");
    check(d.projected_dim() == 10304, "in_proj output == 4096 + 6144 + 64 == 10304");
    check(d.group_size() == 512, "gated RMSNorm group_size == 4096/8 == 512");
    check(d.heads_per_group() == 8, "nheads/ngroups == 8");
    check(d.dt_min == 0.0f && std::isinf(d.dt_max), "time_step_limit == (0, +inf) (not time_step_min/max)");
    m2::Dims bad = d;
    bad.ngroups = 7;
    check(!bad.valid(), "Dims::valid() rejects nheads % ngroups != 0");
}

void test_conv_hand_and_orientation() {
    section("conv1d + SiLU: hand example, slide direction, state, K=3");
    // nheads=1, head_dim=1, dstate=1, ngroups=1 -> intermediate=1, conv_dim=3, group_size=1.
    const m2::Dims d = tiny_dims(32, 1, 1, 1, 1, 4);
    check(d.conv_dim() == 3, "toy conv_dim == 3");

    const int batch = 1, seq = 5, conv_dim = 3, K = 4;
    std::vector<float> xbc(seq * conv_dim, 0.0f);
    for (int t = 0; t < seq; ++t) xbc[t * conv_dim + 0] = 10.0f * (t + 1);  // [10,20,30,40,50] on channel 0
    std::vector<float> w(conv_dim * K, 0.0f);
    w[0 * K + 0] = 1.0f;
    w[0 * K + 1] = 2.0f;
    w[0 * K + 2] = 3.0f;
    w[0 * K + 3] = 4.0f;
    std::vector<float> bias(conv_dim, 0.0f);
    bias[0] = 0.5f;

    std::vector<float> state(m2::conv_state_floats(batch, d), 0.0f);
    std::vector<float> y(static_cast<std::size_t>(seq) * conv_dim, 0.0f);
    m2::Conv1dArgs ca;
    ca.xbc = xbc.data();
    ca.weight = w.data();
    ca.bias = bias.data();
    ca.y = y.data();
    ca.conv_state = state.data();
    ca.batch = batch;
    ca.seq = seq;
    m2::conv1d_silu_cpu(ca, d);

    // y[t] = silu(bias + sum_k w[k]*x[t-3+k]); w[0] is the OLDEST tap.  Hand-computed inputs to silu:
    const double pre[5] = {40.5, 110.5, 200.5, 300.5, 400.5};
    std::vector<float> want(seq * conv_dim, 0.0f);
    for (int t = 0; t < seq; ++t) want[t * conv_dim + 0] = static_cast<float>(silu_d(pre[t]));
    expect_close("conv hand example y (channel 0)", y, want, 1e-6, 1e-6);
    const std::vector<float> want_state = {20.0f, 30.0f, 40.0f, 50.0f};
    const std::vector<float> got_state = {state[0], state[1], state[2], state[3]};
    expect_close("conv state after prompt == last K inputs [20,30,40,50]", got_state, want_state, 0.0, 0.0);

    // Reversed kernel taps: same inputs, y[0] becomes silu(0.5 + 1*10) instead of silu(0.5 + 4*10).
    std::vector<float> wr = w;
    std::swap(wr[0], wr[3]);
    std::swap(wr[1], wr[2]);
    std::vector<float> state_r(state.size(), 0.0f), yr(seq * conv_dim, 0.0f);
    m2::Conv1dArgs cr = ca;
    cr.weight = wr.data();
    cr.y = yr.data();
    cr.conv_state = state_r.data();
    m2::conv1d_silu_cpu(cr, d);
    expect_different("reversed taps produce a different result (slide direction pinned)", y, yr, 1e-2);

    // No conv bias: y[0] == silu(4*10) == silu(40).
    std::vector<float> state_nb(state.size(), 0.0f), y_nb(seq * conv_dim, 0.0f);
    m2::Conv1dArgs cnb = ca;
    cnb.bias = nullptr;
    cnb.y = y_nb.data();
    cnb.conv_state = state_nb.data();
    m2::conv1d_silu_cpu(cnb, d);
    check(std::fabs(y_nb[0] - static_cast<float>(silu_d(40.0))) < 1e-6f, "conv bias=nullptr => no bias term",
          "y0=" + std::to_string(y_nb[0]));

    // K=3 checks the generic shift loop (and that only the last K-1 inputs are retained between tokens).
    const m2::Dims d3 = tiny_dims(32, 1, 1, 1, 1, 3);
    std::vector<float> x3(4 * 3, 0.0f);
    for (int t = 0; t < 4; ++t) x3[t * 3] = static_cast<float>(t + 1);
    std::vector<float> w3(3 * 3, 0.0f), b3(3, 0.0f), st3(3 * 3, 0.0f), y3(4 * 3, 0.0f);
    w3[0] = 1.0f; w3[1] = 2.0f; w3[2] = 3.0f;
    m2::Conv1dArgs c3;
    c3.xbc = x3.data();
    c3.weight = w3.data();
    c3.bias = b3.data();
    c3.y = y3.data();
    c3.conv_state = st3.data();
    c3.batch = 1;
    c3.seq = 4;
    m2::conv1d_silu_cpu(c3, d3);
    const double pre3[4] = {3.0, 2.0 + 6.0, 1.0 + 4.0 + 9.0, 2.0 + 6.0 + 12.0};
    bool ok3 = true;
    for (int t = 0; t < 4; ++t) ok3 = ok3 && std::fabs(y3[t * 3] - silu_d(pre3[t])) < 1e-6;
    check(ok3, "K=3 hand example [silu(3), silu(8), silu(14), silu(20)]");
    check(st3[0] == 2.0f && st3[1] == 3.0f && st3[2] == 4.0f, "K=3 state == last 3 inputs [2,3,4]");
}

void test_conv_equivalence() {
    section("conv1d: prompt == token-by-token decode == split chunks, double oracle");
    Rng rng(0xC0FFEEu);
    const m2::Dims d = tiny_dims(32, 4, 4, 8, 2, 4);
    const int batch = 2, seq = 11, conv_dim = d.conv_dim(), K = d.conv_kernel;
    const std::size_t n = static_cast<std::size_t>(batch) * seq * conv_dim;
    const std::vector<float> xbc = make_normal(rng, n, 0.7f);
    const std::vector<float> w = make_normal(rng, static_cast<std::size_t>(conv_dim) * K, 0.5f);
    const std::vector<float> bias = make_normal(rng, conv_dim, 0.3f);

    // Full prompt from a zero state.
    std::vector<float> st_full(m2::conv_state_floats(batch, d), 0.0f);
    std::vector<float> y_full(n, 0.0f);
    m2::Conv1dArgs a;
    a.xbc = xbc.data();
    a.weight = w.data();
    a.bias = bias.data();
    a.y = y_full.data();
    a.conv_state = st_full.data();
    a.batch = batch;
    a.seq = seq;
    m2::conv1d_silu_cpu(a, d);

    // Double oracle.
    std::vector<double> st_or(m2::conv_state_floats(batch, d), 0.0), y_or(n, 0.0);
    conv_oracle(xbc, w, &bias, batch, seq, conv_dim, K, st_or, y_or);
    expect_close("conv prompt vs double oracle", y_full, to_float(y_or), 1e-6, 1e-6);
    expect_close("conv final state vs double oracle", st_full, to_float(st_or), 1e-6, 1e-6);

    // Split after 5 tokens.  A batched buffer (batch, seq, conv_dim) is not contiguous per chunk across batches,
    // so the split is run one batch at a time with explicit token-window views (the engine would pass a packed
    // (batch, chunk, conv_dim) view instead).
    std::vector<float> st_split(m2::conv_state_floats(batch, d), 0.0f);
    std::vector<float> y_split(n, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (auto [t0, len] : {std::pair<int, int>{0, 5}, std::pair<int, int>{5, 6}}) {
            m2::Conv1dArgs tb = a;
            tb.batch = 1;
            tb.seq = len;
            tb.xbc = xbc.data() + (static_cast<std::size_t>(b) * seq + t0) * conv_dim;
            tb.y = y_split.data() + (static_cast<std::size_t>(b) * seq + t0) * conv_dim;
            tb.conv_state = st_split.data() + static_cast<std::size_t>(b) * conv_dim * K;
            m2::conv1d_silu_cpu(tb, d);
        }
    }
    expect_close("conv split [5,6] vs full prompt", y_split, y_full, 1e-7, 1e-7);
    expect_close("conv split final state vs full", st_split, st_full, 1e-7, 1e-7);

    // One token at a time.
    std::vector<float> st_dec(m2::conv_state_floats(batch, d), 0.0f);
    std::vector<float> y_dec(n, 0.0f);
    for (int t = 0; t < seq; ++t) {
        for (int b = 0; b < batch; ++b) {
            m2::Conv1dArgs ta = a;
            ta.batch = 1;
            ta.seq = 1;
            ta.xbc = xbc.data() + (static_cast<std::size_t>(b) * seq + t) * conv_dim;
            ta.y = y_dec.data() + (static_cast<std::size_t>(b) * seq + t) * conv_dim;
            ta.conv_state = st_dec.data() + static_cast<std::size_t>(b) * conv_dim * K;
            m2::conv1d_silu_cpu(ta, d);
        }
    }
    expect_close("conv token-by-token vs full prompt", y_dec, y_full, 1e-7, 1e-7);
    expect_close("conv token-by-token final state vs full", st_dec, st_full, 1e-7, 1e-7);
}

void test_scan_hf_chunked() {
    section("selective scan vs HF chunked-SSD double oracle (prompt, chunks, initial state)");
    Rng rng(0x5CA1AB1Eu);
    const m2::Dims d = tiny_dims(32, 4, 4, 8, 2, 4);
    const int batch = 2, seq = 13;
    ScanProblem p = make_scan_problem(rng, d, batch, seq, /*initial_state=*/false);

    std::vector<float> ssm_cpu, dt_cpu;
    const std::vector<float> y_cpu = run_cpu_scan(p, ssm_cpu, &dt_cpu);
    const ScanRef r5 = hf_chunk_scan_ref(p);
    expect_close("scan (CPU float) vs HF chunked double (chunk=4)", y_cpu, r5.y, 1e-5, 2e-5);
    expect_close("final ssm state vs HF chunked double", ssm_cpu, r5.final_state, 1e-5, 2e-5);
    expect_close("clamped dt vs HF oracle", dt_cpu, r5.dt_used, 1e-6, 1e-6);

    // Chunk-size invariance of the HF formula itself: chunk 1, 5, 13 (and 64 > seq) all agree with the CPU scan.
    const char* cname[3] = {"chunk=1 (pure recurrence)", "chunk=5 (partial)", "chunk=13 (==seq)"};
    const int cs[3] = {1, 5, 13};
    for (int i = 0; i < 3; ++i) {
        ScanProblem pc = p;
        pc.chunk_size = cs[i];
        const ScanRef rc = hf_chunk_scan_ref(pc);
        // The CPU scan does not know about chunks; it must agree with every chunking.
        expect_close(std::string("CPU scan vs HF chunked ") + cname[i], y_cpu, rc.y, 1e-5, 2e-5);
        expect_close(std::string("final state vs HF ") + cname[i], ssm_cpu, rc.final_state, 1e-5, 2e-5);
    }

    // Nonzero initial state: HF's chunked path takes initial_states; ours takes init ssm state.
    ScanProblem pi = make_scan_problem(rng, d, batch, seq, /*initial_state=*/true);
    std::vector<float> ssm_i_cpu;
    const std::vector<float> y_i_cpu = run_cpu_scan(pi, ssm_i_cpu);
    const ScanRef ri = hf_chunk_scan_ref(pi);
    expect_close("scan with nonzero initial state vs HF chunked", y_i_cpu, ri.y, 1e-5, 2e-5);
    expect_close("final state with nonzero initial state vs HF", ssm_i_cpu, ri.final_state, 1e-5, 2e-5);
    expect_different("nonzero initial state changes the output", y_i_cpu, y_cpu, 1e-2);

    // Batch independence.
    bool batch_ok = true;
    for (int b = 0; b < batch; ++b) {
        ScanProblem pb = p;
        pb.batch = 1;
        auto slice_rows = [&](const std::vector<float>& src, int width) {
            return std::vector<float>(src.begin() + static_cast<std::ptrdiff_t>(b) * seq * width,
                                      src.begin() + static_cast<std::ptrdiff_t>(b + 1) * seq * width);
        };
        pb.x = slice_rows(p.x, d.intermediate());
        pb.b = slice_rows(p.b, d.ngroups * d.dstate);
        pb.c = slice_rows(p.c, d.ngroups * d.dstate);
        pb.dt_raw = slice_rows(p.dt_raw, d.nheads);
        std::vector<float> ssm_b;
        const std::vector<float> y_b = run_cpu_scan(pb, ssm_b);
        std::vector<float> y_ref(y_b.size()), y_got(y_b.size());
        for (int t = 0; t < seq; ++t) {
            std::copy_n(y_cpu.data() + (static_cast<std::size_t>(b) * seq + t) * d.intermediate(),
                        d.intermediate(), y_ref.data() + static_cast<std::size_t>(t) * d.intermediate());
        }
        y_got = y_b;
        batch_ok = batch_ok && compare(y_got, y_ref).max_abs < 1e-6;
        batch_ok = batch_ok && compare(ssm_b, std::vector<float>(
                                                   ssm_cpu.begin() + static_cast<std::ptrdiff_t>(b) * d.nheads * d.head_dim * d.dstate,
                                                   ssm_cpu.begin() + static_cast<std::ptrdiff_t>(b + 1) * d.nheads * d.head_dim * d.dstate))
                                      .max_abs < 1e-6;
    }
    check(batch_ok, "batch slices match batch=1 runs (outputs and states)");
}

void test_scan_traps() {
    section("selective scan: hand step, decay order, D skip, softplus/dt_bias/clamp");
    // Single-token hand check: nheads=1, head_dim=1, dstate=2, ngroups=1.
    const m2::Dims d = tiny_dims(8, 1, 1, 2, 1, 1);
    ScanProblem p;
    p.dims = d;
    p.batch = 1;
    p.seq = 1;
    p.x = {0.7f};
    p.b = {0.2f, -0.4f};
    p.c = {0.5f, 0.3f};
    p.dt_raw = {1.0f};
    p.a_log = {0.0f};  // A = -1
    p.dt_bias = {0.3f};
    p.d = {0.6f};
    p.init_state = {0.1f, -0.2f};

    const double dt = dt_d(1.0, 0.3, 0.0, std::numeric_limits<double>::infinity());
    const double dA = std::exp(dt * -1.0);
    const double s0 = 0.1 * dA + dt * 0.2 * 0.7;
    const double s1 = -0.2 * dA + dt * -0.4 * 0.7;
    const double y_expect = s0 * 0.5 + s1 * 0.3 + 0.6 * 0.7;

    std::vector<float> ssm, dtbuf;
    const std::vector<float> y = run_cpu_scan(p, ssm, &dtbuf);
    check(std::fabs(y[0] - y_expect) < 2e-6, "single-token hand step y == S1.C + D*x",
          "got=" + std::to_string(y[0]) + " want=" + std::to_string(y_expect));
    check(std::fabs(ssm[0] - s0) < 2e-6 && std::fabs(ssm[1] - s1) < 2e-6, "single-token hand step state S1 = S0*dA + dt*B*x");
    check(std::fabs(dtbuf[0] - dt) < 2e-6, "dt == softplus(dt_raw + dt_bias) (bias inside softplus)",
          "got=" + std::to_string(dtbuf[0]) + " want=" + std::to_string(dt));

    // D skip: x*dt in the D term is a different number (0.6*0.7*1.5 vs 0.6*0.7).
    const double y_wrong_d = y_expect - 0.6 * 0.7 + 0.6 * 0.7 * dt;
    check(std::fabs(y[0] - y_wrong_d) > 0.2, "D multiplies the pre-dt x (not x*dt)");

    // Decay order (decay AFTER update) must differ from the correct recurrence.
    Rng rng(0xD3CA7u);
    const m2::Dims dr = tiny_dims(32, 4, 4, 8, 2, 4);
    ScanProblem pr = make_scan_problem(rng, dr, 2, 9, /*initial_state=*/true);
    std::vector<float> ssm_r;
    const std::vector<float> y_correct = run_cpu_scan(pr, ssm_r);
    const std::vector<float> y_wrong = wrong_order_scan(pr);
    expect_different("decay-before-update (correct) differs from update-then-decay", y_correct, y_wrong, 1e-2);

    // dt clamp uses time_step_limit, not time_step_min/max.
    m2::Dims dc = dr;
    dc.dt_min = 0.001f;
    dc.dt_max = 0.1f;
    ScanProblem pc = pr;
    pc.dims = dc;
    // Push some heads far below and some far above the clamp.
    for (std::size_t i = 0; i < pc.dt_raw.size(); ++i) pc.dt_raw[i] = (i % 3 == 0) ? -30.0f : ((i % 3 == 1) ? 30.0f : 0.0f);
    std::vector<float> ssm_c, dt_c;
    const std::vector<float> y_c = run_cpu_scan(pc, ssm_c, &dt_c);
    float lo = 1e9f, hi = -1e9f;
    for (float v : dt_c) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    check(std::fabs(lo - 0.001f) < 1e-7f && std::fabs(hi - 0.1f) < 1e-7f,
          "dt clamped to time_step_limit (0.001, 0.1)", "min=" + std::to_string(lo) + " max=" + std::to_string(hi));
    ScanProblem pu = pc;
    pu.dims.dt_min = 0.0f;
    pu.dims.dt_max = std::numeric_limits<float>::infinity();
    std::vector<float> ssm_u, dt_u;
    const std::vector<float> y_u = run_cpu_scan(pu, ssm_u, &dt_u);
    expect_different("clamping changes the scan output", y_c, y_u, 1e-2);

    // Clamp + softplus + bias against the scalar double formula for every token/head.
    bool dt_ok = true;
    for (int b = 0; b < pc.batch; ++b)
        for (int t = 0; t < pc.seq; ++t)
            for (int h = 0; h < dc.nheads; ++h) {
                const std::size_t i = (static_cast<std::size_t>(b) * pc.seq + t) * dc.nheads + h;
                const double want = dt_d(pc.dt_raw[i], pc.dt_bias[h], dc.dt_min, dc.dt_max);
                dt_ok = dt_ok && std::fabs(dt_c[i] - want) < 2e-6;
            }
    check(dt_ok, "dt_debug matches clamp(softplus(raw + dt_bias), dt_min, dt_max) elementwise");
}

void test_group_mapping() {
    section("head -> group mapping: h / (nheads/ngroups), NOT h % ngroups");
    Rng rng(0x6A0B6u);
    {
        const m2::Dims d = tiny_dims(32, 4, 2, 4, 2, 2);  // hpg=2: heads 0,1 -> group 0; heads 2,3 -> group 1
        ScanProblem p = make_scan_problem(rng, d, 1, 6);
        std::vector<float> ssm;
        const std::vector<float> y = run_cpu_scan(p, ssm);
        const ScanRef good = hf_chunk_scan_ref(p, /*wrong_group_map=*/false);
        const ScanRef bad = hf_chunk_scan_ref(p, /*wrong_group_map=*/true);
        expect_close("nheads=4, ngroups=2: CPU scan == h//hpg oracle", y, good.y, 1e-5, 2e-5);
        expect_different("nheads=4, ngroups=2: h%ngroups is a DIFFERENT result", y, bad.y, 1e-2);
    }
    {
        // Real head/group ratio (64 heads, 8 groups) with tiny head_dim/state so the trap runs cheaply.
        const m2::Dims d = tiny_dims(32, 64, 1, 4, 8, 2);
        ScanProblem p = make_scan_problem(rng, d, 1, 3);
        std::vector<float> ssm;
        const std::vector<float> y = run_cpu_scan(p, ssm);
        const ScanRef good = hf_chunk_scan_ref(p, false);
        const ScanRef bad = hf_chunk_scan_ref(p, true);
        expect_close("nheads=64, ngroups=8: CPU scan == h//8 oracle", y, good.y, 1e-5, 2e-5);
        expect_different("nheads=64, ngroups=8: h%8 is a DIFFERENT result", y, bad.y, 1e-2);
    }
}

void test_gated_rmsnorm() {
    section("gated group RMSNorm: formula, traps, group isolation, strides, in-place, full width");
    Rng rng(0x4E0A4u);
    // Tiny packed case.
    const int rows = 3, width = 8, gs = 4;
    std::vector<float> y = make_normal(rng, rows * width, 0.8f);
    std::vector<float> gate = make_normal(rng, rows * width, 1.2f);
    std::vector<float> weight = make_normal(rng, width, 0.4f, 1.0f);
    std::vector<float> out(rows * width, 0.0f);
    m2::GatedNormArgs na;
    na.y = y.data();
    na.gate = gate.data();
    na.weight = weight.data();
    na.out = out.data();
    na.rows = rows;
    const float eps = 1e-5f;
    m2::gated_rmsnorm_cpu(na, width, gs, eps);

    std::vector<double> want_d;
    norm_oracle(to_double(y), to_double(gate), weight, rows, width, gs, eps, /*norm_before_gate=*/false, want_d);
    expect_close("gated RMSNorm vs double oracle (norm_before_gate=false)", out, to_float(want_d), 1e-6, 1e-6);

    // Trap 1: norm(y) * silu(z) instead of norm(y * silu(z)).
    std::vector<double> wrong_gate_d;
    norm_oracle(to_double(y), to_double(gate), weight, rows, width, gs, eps, /*norm_before_gate=*/true, wrong_gate_d);
    expect_different("norm-before-gate would give a different result", out, to_float(wrong_gate_d), 1e-2);

    // Trap 2: eps inside the sqrt of the mean (mean + eps), not sqrt(mean) + eps: visible with large eps.
    {
        std::vector<float> ys = make_normal(rng, rows * width, 0.01f);
        std::vector<float> gs_v = make_normal(rng, rows * width, 1.0f);
        std::vector<float> os(rows * width, 0.0f);
        m2::GatedNormArgs ns = na;
        ns.y = ys.data();
        ns.gate = gs_v.data();
        ns.out = os.data();
        const float big_eps = 0.25f;
        m2::gated_rmsnorm_cpu(ns, width, gs, big_eps);
        std::vector<double> wd;
        norm_oracle(to_double(ys), to_double(gs_v), weight, rows, width, gs, big_eps, false, wd);
        // Wrong formula: rstd = 1 / (sqrt(mean) + eps).
        std::vector<double> bad(rows * width, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < width / gs; ++g) {
                const int base = r * width + g * gs;
                double ss = 0;
                for (int i = 0; i < gs; ++i) {
                    const double u = ys[base + i] * silu_d(gs_v[base + i]);
                    ss += u * u;
                }
                const double rstd_bad = 1.0 / (std::sqrt(ss / gs) + big_eps);
                for (int i = 0; i < gs; ++i) {
                    const double u = ys[base + i] * silu_d(gs_v[base + i]);
                    bad[base + i] = u * rstd_bad * weight[g * gs + i];
                }
            }
        expect_close("large-eps norm matches mean+eps in sqrt", os, to_float(wd), 1e-6, 1e-6);
        expect_different("eps outside sqrt would be a different result", os, to_float(bad), 1e-2);
    }

    // Group isolation: perturbing group 1 must not move group 0's outputs (up to the eps'd rstd of its own group).
    {
        std::vector<float> y2 = y;
        for (int r = 0; r < rows; ++r)
            for (int i = 4; i < 8; ++i) y2[r * width + i] += 10.0f;
        std::vector<float> out2(rows * width, 0.0f);
        m2::GatedNormArgs n2 = na;
        n2.y = y2.data();
        n2.out = out2.data();
        m2::gated_rmsnorm_cpu(n2, width, gs, eps);
        bool iso = true;
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < 4; ++i) iso = iso && std::fabs(out2[r * width + i] - out[r * width + i]) < 1e-7f;
        check(iso, "groups are independent (512-channel norm groups do not mix)");
        bool moved = false;
        for (int r = 0; r < rows; ++r)
            for (int i = 4; i < 8; ++i) moved = moved || std::fabs(out2[r * width + i] - out[r * width + i]) > 1.0f;
        check(moved, "perturbing the other group does move that group");
    }

    // Stride views: y packed (stride width), gate embedded in a projected-like row, out with another stride.
    {
        const int gate_stride = 19, out_stride = 13;
        std::vector<float> gate_buf(rows * gate_stride, -7.0f);
        std::vector<float> out_buf(rows * out_stride, -9.0f);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < width; ++i) gate_buf[r * gate_stride + i] = gate[r * width + i];
        m2::GatedNormArgs ns = na;
        ns.y = y.data();
        ns.y_stride = width;
        ns.gate = gate_buf.data();
        ns.gate_stride = gate_stride;
        ns.out = out_buf.data();
        ns.out_stride = out_stride;
        m2::gated_rmsnorm_cpu(ns, width, gs, eps);
        bool stride_ok = true, guard_ok = true;
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < width; ++i) stride_ok = stride_ok && std::fabs(out_buf[r * out_stride + i] - out[r * width + i]) < 1e-7f;
            for (int i = width; i < out_stride; ++i) guard_ok = guard_ok && out_buf[r * out_stride + i] == -9.0f;
        }
        check(stride_ok, "stride views (gate_stride=19, out_stride=13) match packed result");
        check(guard_ok, "out row padding is untouched");
    }

    // In-place out == y aliasing.
    {
        std::vector<float> y_ip = y;
        m2::GatedNormArgs ni = na;
        ni.y = y_ip.data();
        ni.out = y_ip.data();
        m2::gated_rmsnorm_cpu(ni, width, gs, eps);
        expect_close("in-place out == y equals out-of-place", y_ip, out, 0.0, 0.0);
    }

    // Full width 4096, group 512, gate embedded in a 10304-stride projected row.
    {
        const m2::Dims full = m2::cascade3_30b();
        const int width_f = full.intermediate(), gs_f = full.group_size();
        const int rows_f = 2, gate_stride_f = full.projected_dim();
        std::vector<float> yf = make_normal(rng, rows_f * width_f, 0.9f);
        std::vector<float> gate_buf(rows_f * gate_stride_f, 0.0f);
        for (int r = 0; r < rows_f; ++r)
            for (int i = 0; i < width_f; ++i) gate_buf[r * gate_stride_f + full.z_offset() + i] = rng.normal(1.1f);
        std::vector<float> wf = make_normal(rng, width_f, 0.3f, 1.0f);
        std::vector<float> out_f(rows_f * width_f, 0.0f);
        m2::GatedNormArgs nf;
        nf.y = yf.data();
        nf.y_stride = width_f;
        nf.gate = gate_buf.data() + full.z_offset();
        nf.gate_stride = gate_stride_f;
        nf.weight = wf.data();
        nf.out = out_f.data();
        nf.out_stride = width_f;
        nf.rows = rows_f;
        m2::gated_rmsnorm_cpu(nf, width_f, gs_f, eps);
        std::vector<double> yf_d = to_double(yf), gf_d(rows_f * width_f);
        for (int r = 0; r < rows_f; ++r)
            for (int i = 0; i < width_f; ++i) gf_d[r * width_f + i] = gate_buf[r * gate_stride_f + full.z_offset() + i];
        std::vector<double> wf_d;
        norm_oracle(yf_d, gf_d, wf, rows_f, width_f, gs_f, eps, false, wf_d);
        expect_close("full width 4096 / group 512 with strided gate", out_f, to_float(wf_d), 1e-6, 1e-6);
    }
}

}  // namespace m2_test
