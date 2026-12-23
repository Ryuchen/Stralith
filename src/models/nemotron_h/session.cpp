// src/models/nemotron_h/session.cpp - the Nemotron-H single-slot session: one token at a time through the 52 layers
// (Mamba2 / NoPE GQA attention / ReLU^2 MoE), the prompt through the same step, sampling through the shared sampler.
//
// Every dense projection is a BF16 GEMV (`bf16_gemv_fp32_mmvf`) on fp32 activations; Mamba2's non-projection core is
// `mamba2::mixer_cuda`; attention is the shared fp16-cache GQA window kernel (head width 128); the router is the shared
// sigmoid router; the routed experts are the shared gateless ReLU^2 grouped kernel on NVFP4 blobs staged from the mapped
// pack.  The shared expert is two BF16 GEMVs and relu^2.
#include "models/nemotron_h/session.hpp"
#ifdef STRALITH_NEMOTRON_DFLASH2
#include "stralith/models/qwen4exp/decode/dflash2.hpp"
#include "stralith/models/qwen4exp/decode/native_head.hpp"
#include "stralith/models/qwen4exp/decode/layout.hpp"
#endif

#include "models/nemotron_h/kernels/glue.hpp"
#include "models/nemotron_h/kernels/mamba2_cuda.hpp"
#include "models/nemotron_h/model.hpp"

#include "stralith/kernels/bf16_gemv.hpp"
#include "stralith/kernels/gqa_attn.hpp"
#include "stralith/kernels/iq_kernels.hpp"
#include "stralith/kernels/native_mmvq.hpp"
#include "stralith/kernels/row_norm.hpp"
#include "stralith/kernels/router.hpp"
#include "stralith/kernels/sampler.hpp"
#include "stralith/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace stralith::models::nemotron_h {
namespace {

/// The shared gateless ReLU^2 path computes relu(cap * tanh(u / cap))^2.  A large cap makes that exact relu(u)^2 to fp32
/// rounding for every activation this model produces (the error is O(u^2 / cap^2)); the small clamp Mistral 5's SwiGLU
/// used would change this model's output.
constexpr float kRelu2Cap = 1e6f;

struct DevAlloc {
    void* p = nullptr;
    size_t bytes = 0;
    cudaError_t last_error = cudaSuccess;   ///< the cudaMalloc result of the last allocate() (the error text is kept)
    DevAlloc() = default;
    DevAlloc(const DevAlloc&) = delete;
    DevAlloc& operator=(const DevAlloc&) = delete;
    DevAlloc(DevAlloc&& o) noexcept : p(o.p), bytes(o.bytes), last_error(o.last_error) {
        o.p = nullptr;
        o.bytes = 0;
        o.last_error = cudaSuccess;
    }
    DevAlloc& operator=(DevAlloc&& o) noexcept {
        if (this != &o) {
            release();
            p = o.p;
            bytes = o.bytes;
            last_error = o.last_error;
            o.p = nullptr;
            o.bytes = 0;
            o.last_error = cudaSuccess;
        }
        return *this;
    }
    ~DevAlloc() { release(); }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
        last_error = cudaSuccess;
    }
    bool allocate(size_t n) {
        release();
        if (n == 0) n = 1;
        last_error = cudaMalloc(&p, n);
        if (last_error != cudaSuccess) {
            p = nullptr;
            return false;
        }
        bytes = n;
        return true;
    }
    template <class T> T* as() const { return (T*) p; }
};

std::string cuda_err(const char* what) {
    return std::string("nemotron_h: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
}

class NemoSession final : public model::ModelSession {
public:
    NemoSession(NemoModel& model, int64_t context) : model_(model), g_(model.geo()), cap_(context) {
        std::string err;
        if (!init(err)) {
            init_error_ = err;
            return;
        }
        ready_ = true;
    }
    ~NemoSession() override {
        if (stream_) cudaStreamDestroy(stream_);
    }

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result prepare() override {
        if (!ready_) return {model::Status::Error, init_error_};
        return {};
    }
    int max_window() const override {
#ifdef STRALITH_NEMOTRON_DFLASH2
        return dflash2_ ? std::clamp(model_.spec(), 1, 8) : 1;
#else
        return 1;
#endif
    }
    bool copy_drafts() const override { return max_window() > 1; }
    int prompt_fold_window() const override { return 1; }
    double off_card_expert_share() const override { return 1.0; }
    std::string info_words() const override { return "kv=fp16 experts=nvfp4"; }

    const std::string& init_error() const { return init_error_; }

private:
    bool init(std::string& err);
    static bool alloc_bytes(DevAlloc& a, size_t bytes, const char* name, std::string& err);
    void reset_caches();
    model::Result forward(int32_t token, int64_t pos, bool head);
    model::Result sample_and_emit(const model::DecodeRequest& r, int64_t pos, int rows);
    /// DFlash2 support: remember the last token's residual rows for the target's tap layers, and the recurrent
    /// state needed to undo a rejected speculative window.
    bool snapshot_recurrent(int slot);
    bool restore_recurrent(int slot);

    NemoModel& model_;
    const Geometry& g_;
    int64_t cap_ = 0;
    cudaStream_t stream_ = nullptr;
    bool ready_ = false;
    std::string init_error_;

    // activations
    DevAlloc hidden_, normed_;
    DevAlloc mamba_proj_, mamba_conv_ws_, mamba_out_norm_, mamba_out_;
    DevAlloc attn_q_, attn_k_, attn_v_, attn_out_, attn_o_, attn_scratch_;
    DevAlloc router_logits_, router_ids_, router_weights_, act_q8_, expert_scratch_, expert_stage_, expert_out_;
    DevAlloc shared_up_, shared_out_;
    DevAlloc logits_, pick_;
    DevAlloc grp_ptr_, grp_start_, n_groups_, ent_dst_, ent_tok_;
    DevAlloc bias_, mask_, resample_bias_;
    // per-layer state
    std::vector<DevAlloc> kv_k_, kv_v_;       // attention layers, [cap][n_kv][head_dim] fp16
    std::vector<DevAlloc> conv_states_;       // mamba layers, [conv_dim][conv_kernel] f32
    std::vector<DevAlloc> ssm_states_;        // mamba layers, [nheads][head_dim][dstate] f32
    // DFlash2 target taps and the Mamba2 snapshot used to verify a drafted window.
    std::vector<int> tap_layers_;
    DevAlloc taps_;                           // [tap layers][E], the last forward's residual rows
    std::vector<std::vector<DevAlloc>> snap_conv_, snap_ssm_;   // [slot][mamba layer], one per draft window row
    int snapshot_slots_ = 0;
#ifdef STRALITH_NEMOTRON_DFLASH2
    std::unique_ptr<core::Dflash2Drafter> dflash2_;
    core::NativeHead draft_head_;
    core::NativeEmbed draft_embed_;
    int32_t draft_ids_[16] = {};
    float draft_conf_[16] = {};
    int draft_n_ = 0;
#endif
    kernels::NativeExpertLayout expert_layout_{};
    mamba2::Dims mamba_dims_{};

    std::vector<int32_t> host_ids_;
    std::vector<float> host_weights_;
    kernels::SamplerParams sampling_{};
    bool bias_on_ = false;
    bool have_logits_ = false;
    std::vector<float> host_bias_;
    uint64_t draws_ = 0;
};

bool NemoSession::alloc_bytes(DevAlloc& a, size_t bytes, const char* name, std::string& err) {
    if (!a.allocate(bytes)) {
        // DevAlloc keeps the cudaMalloc error code: cudaGetLastError() may have been read already.
        err = std::string("nemotron_h: allocating ") + name + ": " + cudaGetErrorString(a.last_error);
        return false;
    }
    return true;
}

bool NemoSession::init(std::string& err) {
    if (cap_ < 1) {
        err = "nemotron_h: a non-positive context";
        return false;
    }
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = cuda_err("creating the session stream");
        return false;
    }
    const int E = g_.n_embd;
    const int k = g_.expert_used;
    const uint64_t blob = (uint64_t) g_.expert_blob_bytes;
    expert_layout_ = kernels::native_expert_layout(kNvfp4, kNvfp4, g_.n_embd, g_.expert_ff);
    kernels::native_expert_gateless(expert_layout_, kRelu2Cap);
    if (expert_layout_.bytes + 16 > blob) {
        err = "nemotron_h: the expert blob is smaller than its [up | down] rows";
        return false;
    }
    mamba_dims_ = mamba2::Dims{};
    mamba_dims_.hidden_size = g_.n_embd;
    mamba_dims_.nheads = g_.ssm_heads;
    mamba_dims_.head_dim = g_.ssm_head_dim;
    mamba_dims_.dstate = g_.ssm_state;
    mamba_dims_.ngroups = g_.ssm_groups;
    mamba_dims_.conv_kernel = g_.conv_kernel;
    mamba_dims_.dt_min = 0.0f;
    mamba_dims_.dt_max = std::numeric_limits<float>::infinity();

    // ---- activations and scratch.
    auto f = [&](DevAlloc& a, size_t n, const char* name) { return alloc_bytes(a, n * sizeof(float), name, err); };
    const size_t inner = (size_t) g_.ssm_inner;
    const bool ok =
        f(hidden_, (size_t) E, "hidden") && f(normed_, (size_t) E, "normed") &&
        f(mamba_proj_, (size_t) g_.ssm_in_proj, "mamba in_proj") && f(mamba_conv_ws_, (size_t) g_.ssm_conv_dim, "mamba conv workspace") &&
        f(mamba_out_norm_, inner, "mamba normed output") && f(mamba_out_, (size_t) E, "mamba output") &&
        f(attn_q_, (size_t) g_.n_head * g_.head_dim, "attention q") &&
        f(attn_k_, (size_t) g_.n_head_kv * g_.head_dim, "attention k") &&
        f(attn_v_, (size_t) g_.n_head_kv * g_.head_dim, "attention v") &&
        f(attn_out_, (size_t) g_.n_head * g_.head_dim, "attention output") && f(attn_o_, (size_t) E, "attention projection") &&
        f(attn_scratch_, kernels::gqa_decode_scratch_floats(cap_, 1, g_.n_head, g_.head_dim), "attention scratch") &&
        f(router_logits_, (size_t) g_.expert_count, "router logits") && f(router_weights_, (size_t) k, "router weights") &&
        f(shared_up_, (size_t) g_.shared_ff, "shared expert up") && f(shared_out_, (size_t) E, "shared expert down") &&
        f(logits_, (size_t) g_.n_vocab, "logits") && f(expert_out_, (size_t) k * (size_t) E, "expert outputs");
    if (!ok) return false;
    const bool scratch_ok =
        alloc_bytes(act_q8_, kernels::native_q8_1_bytes(E), "MoE activation blocks", err) &&
        alloc_bytes(expert_scratch_, kernels::native_expert_scratch_bytes(expert_layout_, k) + 256, "expert scratch", err) &&
        alloc_bytes(expert_stage_, (size_t) k * (size_t) blob, "expert staging buffer", err) &&
        alloc_bytes(router_ids_, (size_t) k * sizeof(int32_t), "router ids", err) &&
        alloc_bytes(pick_, sizeof(int32_t), "sampler pick", err) &&
        alloc_bytes(grp_ptr_, (size_t) k * sizeof(unsigned long long), "expert group table", err) &&
        alloc_bytes(grp_start_, (size_t) (k + 1) * sizeof(int32_t), "expert group starts", err) &&
        alloc_bytes(n_groups_, sizeof(int32_t), "expert group count", err) &&
        alloc_bytes(ent_dst_, (size_t) k * sizeof(int32_t), "expert destinations", err) &&
        alloc_bytes(ent_tok_, (size_t) k * sizeof(int32_t), "expert tokens", err);
    if (!scratch_ok) return false;
    host_ids_.assign((size_t) k, 0);
    host_weights_.assign((size_t) k, 0.0f);

    // The grouped kernel's per-group address table and entry arrays are constant: group j always points at staging slot
    // j and has exactly one entry (entry j, token 0).
    {
        std::vector<unsigned long long> ptrs((size_t) k);
        std::vector<int32_t> start((size_t) k + 1), dst((size_t) k), tok((size_t) k, 0);
        for (int j = 0; j < k; ++j) {
            ptrs[(size_t) j] = (unsigned long long) ((uint8_t*) expert_stage_.p + (size_t) j * (size_t) blob);
            start[(size_t) j] = j;
            dst[(size_t) j] = j;
        }
        start[(size_t) k] = k;
        const int32_t ng = k;
        if (cudaMemcpy(grp_ptr_.p, ptrs.data(), ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(grp_start_.p, start.data(), start.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(n_groups_.p, &ng, sizeof(ng), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ent_dst_.p, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(ent_tok_.p, tok.data(), tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = cuda_err("uploading the expert group plan");
            return false;
        }
    }

    // ---- caches: one fp16 K/V pair per attention layer, conv + SSM state per Mamba2 layer.
    const size_t kv_floats = (size_t) cap_ * (size_t) g_.n_head_kv * (size_t) g_.head_dim;
    kv_k_.resize((size_t) g_.n_attn());
    kv_v_.resize((size_t) g_.n_attn());
    for (int a = 0; a < g_.n_attn(); ++a) {
        if (!alloc_bytes(kv_k_[(size_t) a], kv_floats * sizeof(uint16_t), "fp16 K cache", err) ||
            !alloc_bytes(kv_v_[(size_t) a], kv_floats * sizeof(uint16_t), "fp16 V cache", err))
            return false;
    }
    conv_states_.resize((size_t) g_.n_mamba());
    ssm_states_.resize((size_t) g_.n_mamba());
    for (int m = 0; m < g_.n_mamba(); ++m) {
        if (!alloc_bytes(conv_states_[(size_t) m], (size_t) g_.ssm_conv_dim * (size_t) g_.conv_kernel * sizeof(float),
                         "Mamba2 conv state", err) ||
            !alloc_bytes(ssm_states_[(size_t) m], (size_t) g_.ssm_heads * (size_t) g_.ssm_head_dim * (size_t) g_.ssm_state *
                                                    sizeof(float), "Mamba2 SSM state", err))
            return false;
    }
    reset_caches();
    // A pack with a DFlash2 section records the target layers whose residual outputs the drafter reads and owns the
    // Mamba2 snapshot it restores when a speculative window is rejected.  Plain packs pay nothing for this.
    if (model_.has_dflash2()) {
        tap_layers_ = model_.dflash2_targets();
        if (tap_layers_.empty()) {
            err = "nemotron_h: the pack has a dflash2 section without target layers";
            return false;
        }
        if (!f(taps_, (size_t) tap_layers_.size() * (size_t) E, "DFlash2 target taps")) return false;
        // One snapshot before the window and one after each of its rows: the accepted prefix's state is then a
        // direct restore, with no target replay (a replay would give back most of the draft's saving).
        snapshot_slots_ = 9;
        snap_conv_.resize((size_t) snapshot_slots_);
        snap_ssm_.resize((size_t) snapshot_slots_);
        for (int s = 0; s < snapshot_slots_; ++s) {
            snap_conv_[(size_t) s].resize(conv_states_.size());
            snap_ssm_[(size_t) s].resize(ssm_states_.size());
            for (size_t m = 0; m < conv_states_.size(); ++m) {
                if (!alloc_bytes(snap_conv_[(size_t) s][m], conv_states_[m].bytes, "Mamba2 conv snapshot", err) ||
                    !alloc_bytes(snap_ssm_[(size_t) s][m], ssm_states_[m].bytes, "Mamba2 SSM snapshot", err))
                    return false;
            }
        }
#ifdef STRALITH_NEMOTRON_DFLASH2
        // The target's BF16 embedding and output tables are already on the card: the drafter borrows them through the
        // same NativeEmbed / NativeHead readers qwen4exp uses.  The block drafter's weights come from the pack's
        // dflash2 section; its rings hold the target taps in a sliding window.
        dflash2_ = std::make_unique<core::Dflash2Drafter>();
        core::ModelGeometry qg;
        qg.n_embd = E;
        qg.n_layers = g_.n_layers;
        std::string derr;
        if (!dflash2_->load(model_.pack().file.range("dflash2"), core::FileRange{}, model_.pack().file.meta(), qg, 1,
                            16, derr)) {
            err = "nemotron_h: loading the DFlash2 drafter: " + derr;
            return false;
        }
        draft_head_.bind_bf16(model_.output_weight(), E, g_.n_vocab);
        draft_embed_.bind_bf16(model_.token_embd(), E, g_.n_vocab);
        core::set_native_embed(&draft_embed_);
        if (!dflash2_->bind(&draft_head_, g_.n_vocab, derr)) {
            err = "nemotron_h: binding the DFlash2 drafter: " + derr;
            return false;
        }
        stralith::log::info("stralith nemotron_h", "DFlash2 drafter ready: spec rows %d, taps %zu", model_.spec(),
                            tap_layers_.size());
#endif
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = cuda_err("zeroing the caches");
        return false;
    }
    return true;
}

void NemoSession::reset_caches() {
    for (DevAlloc& a : conv_states_) cudaMemsetAsync(a.p, 0, a.bytes, stream_);
    for (DevAlloc& a : ssm_states_) cudaMemsetAsync(a.p, 0, a.bytes, stream_);
}

model::Result NemoSession::forward(int32_t token, int64_t pos, bool head) {
    const int E = g_.n_embd;
    const int n_head = g_.n_head, n_kv = g_.n_head_kv, hd = g_.head_dim;
    const int q_dim = n_head * hd;
    const int k_dim = n_kv * hd;
    const int k = g_.expert_used;

    // The embedding is a device table of n_vocab rows: an id outside it would read past the allocation.  Refuse before
    // any kernel runs (the serve path checks its requests too; this covers the CLI and a direct session caller).
    if (token < 0 || token >= g_.n_vocab)
        return {model::Status::Refused, "nemotron_h: token id " + std::to_string((long long) token) +
                                            " is outside the vocabulary (0.." + std::to_string(g_.n_vocab - 1) + ")"};
    if (glue::embed_bf16_row(model_.token_embd(), token, E, hidden_.as<float>(), stream_) != cudaSuccess)
        return {model::Status::Error, cuda_err("embedding gather")};

    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = model_.layers()[(size_t) l];
        kernels::rms_norm_rows(hidden_.as<float>(), w.norm, 1, E, g_.eps, normed_.as<float>(), stream_);
        if (w.kind == 'M') {
            kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), w.ssm_in, mamba_proj_.as<float>(), E, g_.ssm_in_proj, stream_);
            mamba2::MixerParams mp;
            mp.conv_weight = w.conv_w;
            mp.conv_bias = w.conv_b;
            mp.dt_bias = w.dt_bias;
            mp.a_log = w.a_log;
            mp.d = w.d;
            mp.norm_weight = w.ssm_norm;
            mp.eps = g_.eps;
            mamba2::MixerArgs ma;
            ma.projected = mamba_proj_.as<float>();
            ma.projected_stride = g_.ssm_in_proj;
            ma.conv_workspace = mamba_conv_ws_.as<float>();
            ma.out_norm = mamba_out_norm_.as<float>();
            ma.out_stride = g_.ssm_inner;
            ma.conv_state = conv_states_[(size_t) w.mamba_index].as<float>();
            ma.ssm_state = ssm_states_[(size_t) w.mamba_index].as<float>();
            ma.batch = 1;
            ma.seq = 1;
            if (const cudaError_t e = mamba2::mixer_cuda(ma, mamba_dims_, mp, stream_); e != cudaSuccess)
                return {model::Status::Error, std::string("nemotron_h: mamba2 layer ") + std::to_string(l) + ": " + cudaGetErrorString(e)};
            kernels::bf16_gemv_fp32_mmvf(mamba_out_norm_.as<float>(), w.ssm_out, mamba_out_.as<float>(), g_.ssm_inner, E, stream_);
            if (glue::add_inplace(hidden_.as<float>(), mamba_out_.as<float>(), E, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("mamba residual add")};
        } else if (w.kind == '*') {
            kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), w.attn_q, attn_q_.as<float>(), E, q_dim, stream_);
            kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), w.attn_k, attn_k_.as<float>(), E, k_dim, stream_);
            kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), w.attn_v, attn_v_.as<float>(), E, k_dim, stream_);
            uint16_t* kc = kv_k_[(size_t) w.attn_index].as<uint16_t>();
            uint16_t* vc = kv_v_[(size_t) w.attn_index].as<uint16_t>();
            if (glue::nope_kv_store(attn_k_.as<float>(), attn_v_.as<float>(), kc, vc, pos, n_kv, hd, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("NoPE KV append")};
            kernels::GqaWindowSeg seg;
            seg.k_cache = kc;
            seg.v_cache = vc;
            seg.pos0 = pos;
            seg.T = 1;
            seg.hi = pos + 1;
            seg.window = cap_;
            seg.cap = cap_;
            seg.causal = true;
            seg.min_pos = 0;
            kernels::gqa_window_attn_segs(attn_q_.as<float>(), n_head, n_kv, hd, &seg, 1, attn_scratch_.as<float>(), cap_,
                                          attn_out_.as<float>(), stream_, false, nullptr);
            kernels::bf16_gemv_fp32_mmvf(attn_out_.as<float>(), w.attn_o, attn_o_.as<float>(), q_dim, E, stream_);
            if (glue::add_inplace(hidden_.as<float>(), attn_o_.as<float>(), E, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("attention residual add")};
        } else {
            // ---- router: plain top-k of sigmoid(logits) + e_score_correction_bias, weights unbiased, normalised, x2.5.
            kernels::RouterArgs ra;
            ra.n_expert = g_.expert_count;
            ra.n_embd = E;
            ra.k = k;
            ra.weight_scale = g_.expert_scale;
            ra.gate = kernels::RouterGate::Sigmoid;
            kernels::router_bf16(normed_.as<float>(), w.gate_inp, w.exp_bias, 1, ra, router_logits_.as<float>(),
                                 router_ids_.as<int32_t>(), router_weights_.as<float>(), stream_);
            // The selected expert ids must reach the host to choose the blobs to stage.
            if (cudaMemcpyAsync(host_ids_.data(), router_ids_.p, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaMemcpyAsync(host_weights_.data(), router_weights_.p, (size_t) k * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("reading the router's choices")};
            for (int j = 0; j < k; ++j) {
                const int id = host_ids_[(size_t) j];
                if (id < 0 || id >= g_.expert_count)
                    return {model::Status::Error, "nemotron_h: router picked expert " + std::to_string(id)};
                const uint8_t* src = model_.expert_ptr(w.expert_group, id);
                if (src == nullptr)
                    return {model::Status::Error, "nemotron_h: layer " + std::to_string(l) + " has no mapped expert blob for " +
                                                  "expert " + std::to_string(id) + " (the experts.layout does not cover it)"};
                uint8_t* dst = (uint8_t*) expert_stage_.p + (size_t) j * (size_t) model_.blob_bytes();
                if (cudaMemcpyAsync(dst, src, (size_t) model_.blob_bytes(), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return {model::Status::Error, cuda_err("staging an expert blob")};
            }
            kernels::quantize_q8_1_rows(normed_.as<float>(), 1, E, act_q8_.p, stream_);
            if (cudaGetLastError() != cudaSuccess) return {model::Status::Error, cuda_err("quantizing the MoE input")};
            kernels::native_expert_grouped(expert_layout_, grp_ptr_.as<unsigned long long>(), grp_start_.as<int32_t>(),
                                           n_groups_.as<int32_t>(), ent_dst_.as<int32_t>(), ent_tok_.as<int32_t>(), k, k,
                                           act_q8_.p, expert_scratch_.p, expert_out_.as<float>(), stream_, 0);
            // ---- shared expert: down(relu(up(x))^2), ungated.
            kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), w.shexp_up, shared_up_.as<float>(), E, g_.shared_ff, stream_);
            if (glue::relu2_inplace(shared_up_.as<float>(), g_.shared_ff, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("shared expert relu2")};
            kernels::bf16_gemv_fp32_mmvf(shared_up_.as<float>(), w.shexp_down, shared_out_.as<float>(), g_.shared_ff, E, stream_);
            if (glue::moe_residual_add(hidden_.as<float>(), expert_out_.as<float>(), router_weights_.as<float>(), k,
                                       shared_out_.as<float>(), E, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("MoE residual add")};
        }
        for (size_t j = 0; j < tap_layers_.size(); ++j) {
            if (tap_layers_[j] != l) continue;
            if (cudaMemcpyAsync((uint8_t*) taps_.p + j * (size_t) E * sizeof(float), hidden_.p, (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("copying a DFlash2 target tap")};
        }
    }

#ifdef STRALITH_NEMOTRON_DFLASH2
    if (dflash2_) {
        const size_t tap_floats = tap_layers_.size() * (size_t) E;
        if (cudaMemcpyAsync(dflash2_->taps(0), taps_.p, tap_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, cuda_err("copying the DFlash2 target taps")};
        std::string derr;
        if (!dflash2_->commit(0, 0, 0, 1, pos, stream_, derr))
            return {model::Status::Error, "nemotron_h: DFlash2 target tap commit: " + derr};
    }
#endif
    if (head) {
        kernels::rms_norm_rows(hidden_.as<float>(), model_.output_norm(), 1, E, g_.eps, normed_.as<float>(), stream_);
        kernels::bf16_gemv_fp32_mmvf(normed_.as<float>(), model_.output_weight(), logits_.as<float>(), E, g_.n_vocab, stream_);
    }
    return {};
}

bool NemoSession::snapshot_recurrent(int slot) {
    if (tap_layers_.empty()) return true;
    if (slot < 0 || slot >= snapshot_slots_) return false;
    for (size_t m = 0; m < conv_states_.size(); ++m) {
        if (cudaMemcpyAsync(snap_conv_[(size_t) slot][m].p, conv_states_[m].p, conv_states_[m].bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(snap_ssm_[(size_t) slot][m].p, ssm_states_[m].p, ssm_states_[m].bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return false;
    }
    return true;
}

bool NemoSession::restore_recurrent(int slot) {
    if (tap_layers_.empty()) return true;
    if (slot < 0 || slot >= snapshot_slots_) return false;
    for (size_t m = 0; m < conv_states_.size(); ++m) {
        if (cudaMemcpyAsync(conv_states_[m].p, snap_conv_[(size_t) slot][m].p, conv_states_[m].bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
            cudaMemcpyAsync(ssm_states_[m].p, snap_ssm_[(size_t) slot][m].p, ssm_states_[m].bytes, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
            return false;
    }
    return true;
}

model::Result NemoSession::sample_and_emit(const model::DecodeRequest& r, int64_t pos, int rows) {
    (void) pos;
    if (rows != 1) return {model::Status::Refused, "nemotron_h: one token per window"};
    kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling || r.sampling->greedy || r.sampling->temperature <= 0.0f) sp.greedy = true;
    sp.logit_bias = bias_on_ ? bias_.as<float>() : nullptr;
    sp.allow_mask = nullptr;
    sp.counter = draws_++;
    sampling_ = sp;
    kernels::sample_tokens(logits_.as<float>(), 1, g_.n_vocab, nullptr, 0, sp, pick_.as<int32_t>(), stream_);
    if (cudaGetLastError() != cudaSuccess) return {model::Status::Error, cuda_err("sampling")};
    int32_t got = -1;
    if (r.logits) {
        if (cudaMemcpyAsync(r.logits, logits_.p, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
            return {model::Status::Error, cuda_err("copying the logits")};
    }
    if (cudaMemcpyAsync(&got, pick_.p, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, cuda_err("waiting for the pick")};
    if (r.next_token) *r.next_token = got;
    if (r.row_tokens) r.row_tokens[0] = got;
    if (r.tree_accepted) *r.tree_accepted = 0;
    have_logits_ = true;
    return {};
}

model::Result NemoSession::decode_window(const model::DecodeRequest& r) {
    if (!ready_) return {model::Status::Error, init_error_};
    if (r.n_tokens < 1) return {model::Status::Refused, "nemotron_h: an empty decode window"};
    if (r.tokens == nullptr) return {model::Status::Refused, "nemotron_h: the decode window carries no token"};
    if (r.n_tokens > max_window())
        return {model::Status::Refused, "nemotron_h: a decode window holds at most " + std::to_string(max_window()) + " rows"};
    for (int t = 0; t < r.n_tokens; ++t)
        if (r.tokens[t] < 0 || r.tokens[t] >= g_.n_vocab)
            return {model::Status::Refused, "nemotron_h: token id " + std::to_string((long long) r.tokens[t]) +
                                                " at row " + std::to_string(t) + " is outside the vocabulary (0.." +
                                                std::to_string(g_.n_vocab - 1) + ")"};
    if (r.sampling && r.sampling->penalty_last_n > 0)
        return {model::Status::NotImplemented, "nemotron_h: repetition penalties are not kept by this session"};
    if (r.pos < 0 || r.pos + r.n_tokens > cap_)
        return {model::Status::Refused, "nemotron_h: window at position " + std::to_string((long long) r.pos) + " of " +
                                          std::to_string(r.n_tokens) + " rows is past the context " +
                                          std::to_string((long long) cap_)};
    if (r.pos == 0) {
        reset_caches();
#ifdef STRALITH_NEMOTRON_DFLASH2
        if (dflash2_) {
            dflash2_->forget_before(0, 0);
            draft_n_ = 0;
        }
#endif
    }
    if (r.n_tokens > 1) {
#ifdef STRALITH_NEMOTRON_DFLASH2
        if (!dflash2_) return {model::Status::Refused, "nemotron_h: this pack has no drafter"};
        if (r.row_tokens == nullptr) return {model::Status::Refused, "nemotron_h: a drafted window needs its row picks"};
        const bool greedy = !r.sampling || r.sampling->greedy || r.sampling->temperature <= 0.0f;
        if (!greedy)
            return {model::Status::NotImplemented, "nemotron_h: DFlash2 verification is greedy-only so far"};
        const int T = r.n_tokens;
        if (!snapshot_recurrent(0)) return {model::Status::Error, cuda_err("snapshotting the Mamba2 state")};
        std::vector<int32_t> rows((size_t) T, 0);
        for (int t = 0; t < T; ++t) {
            if (model::Result fr = forward(r.tokens[t], r.pos + t, true); !fr.ok()) return fr;
            if (!snapshot_recurrent(t + 1)) return {model::Status::Error, cuda_err("snapshotting the Mamba2 state")};
            kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
            sp.greedy = true;
            sp.logit_bias = bias_on_ ? bias_.as<float>() : nullptr;
            sp.allow_mask = nullptr;
            sp.counter = draws_++;
            sampling_ = sp;
            kernels::sample_tokens(logits_.as<float>(), 1, g_.n_vocab, nullptr, 0, sp, pick_.as<int32_t>(), stream_);
            if (cudaGetLastError() != cudaSuccess) return {model::Status::Error, cuda_err("sampling the verify window")};
            int32_t got = -1;
            if (cudaMemcpyAsync(&got, pick_.p, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return {model::Status::Error, cuda_err("reading the verify pick")};
            rows[(size_t) t] = got;
        }
        int accepted = 0;
        while (accepted < T - 1 && r.tokens[accepted + 1] == rows[(size_t) accepted]) ++accepted;
        for (int t = 0; t < T; ++t) r.row_tokens[t] = rows[(size_t) t];
        if (r.next_token) *r.next_token = rows[(size_t) T - 1];
        if (r.tree_accepted) *r.tree_accepted = accepted;
        // The rejected rows' KV cells are past the kept prefix and are never read again (attention stops at hi); only
        // the recurrent Mamba2 state has to move back to the state after the accepted path.
        if (!restore_recurrent(accepted + 1)) return {model::Status::Error, cuda_err("restoring the Mamba2 state")};
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, cuda_err("waiting for the verify window")};
        have_logits_ = false;   // logits_ holds the window's last row, not the kept row
        return {};
#else
        return {model::Status::Refused, "nemotron_h: this build has no DFlash2 support"};
#endif
    }
    if (model::Result fr = forward(r.tokens[0], r.pos, true); !fr.ok()) return fr;
    return sample_and_emit(r, r.pos, 1);
}

model::Result NemoSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (!ready_) return {model::Status::Error, init_error_};
#ifdef STRALITH_NEMOTRON_DFLASH2
    if (!dflash2_) return {model::Status::NotImplemented, "nemotron_h: the pack has no drafter"};
    if (n < 1 || n > max_window() - 1) return {model::Status::Refused, "nemotron_h: bad draft count"};
    if (anchor < 0 || anchor >= g_.n_vocab) return {model::Status::Refused, "nemotron_h: anchor token id outside the vocabulary"};
    if (pos < 0 || pos >= cap_) return {model::Status::Refused, "nemotron_h: draft position past the context"};
    if (!snapshot_recurrent(0)) return {model::Status::Error, cuda_err("snapshotting the Mamba2 state")};
    std::string err;
    if (!dflash2_->draft(0, anchor, pos, stream_, err, nullptr))
        return {model::Status::Error, "nemotron_h: DFlash2 draft: " + err};
    int got = 0;
    if (!dflash2_->take(stream_, draft_ids_, draft_conf_, n, got, err))
        return {model::Status::Error, "nemotron_h: DFlash2 draft take: " + err};
    draft_n_ = got;
    return {};
#else
    (void) anchor; (void) pos; (void) n;
    return {model::Status::NotImplemented, "nemotron_h: this build has no DFlash2 support"};
#endif
}

model::Result NemoSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (!ready_) return {model::Status::Error, init_error_};
#ifdef STRALITH_NEMOTRON_DFLASH2
    if (!dflash2_) return {model::Status::NotImplemented, "nemotron_h: the pack has no drafter"};
    const int got = std::max(0, std::min(draft_n_, max_n));
    if (got > 0) {
        if (ids == nullptr) return {model::Status::Error, "nemotron_h: no buffer for the drafts"};
        std::copy(draft_ids_, draft_ids_ + got, ids);
        if (conf != nullptr) std::copy(draft_conf_, draft_conf_ + got, conf);
    }
    n = got;
    draft_n_ = 0;
    return {};
#else
    (void) ids; (void) conf; (void) max_n; (void) n;
    return {model::Status::NotImplemented, "nemotron_h: this build has no DFlash2 support"};
#endif
}

model::Result NemoSession::prefill_chunk(const model::PrefillRequest& r) {
    if (!ready_) return {model::Status::Error, init_error_};
    if (r.n_tokens <= 0) return {model::Status::Refused, "nemotron_h: an empty prompt chunk"};
    if (r.tokens == nullptr) return {model::Status::Refused, "nemotron_h: the prompt chunk carries no tokens"};
    // Validate the whole part before any position or state moves: a bad id must not leave the session half-read.
    for (int t = 0; t < r.n_tokens; ++t) {
        if (r.tokens[t] < 0 || r.tokens[t] >= g_.n_vocab)
            return {model::Status::Refused, "nemotron_h: prompt token id " + std::to_string((long long) r.tokens[t]) +
                                                " at position " + std::to_string((long long) (r.pos + t)) +
                                                " is outside the vocabulary (0.." + std::to_string(g_.n_vocab - 1) + ")"};
    }
    if (r.pos < 0 || r.pos + r.n_tokens > cap_)
        return {model::Status::Refused, "nemotron_h: a prompt part at " + std::to_string((long long) r.pos) + " of " +
                                          std::to_string(r.n_tokens) + " tokens is past the context " + std::to_string((long long) cap_)};
    if (r.pos == 0) {
        reset_caches();
#ifdef STRALITH_NEMOTRON_DFLASH2
        if (dflash2_) {
            dflash2_->forget_before(0, 0);
            draft_n_ = 0;
        }
#endif
    }
    for (int t = 0; t < r.n_tokens; ++t) {
        if (model::Result fr = forward(r.tokens[t], r.pos + t, false); !fr.ok()) return fr;
        if (r.progress) r.progress(t + 1);
        if (r.stop && r.stop()) break;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, cuda_err("waiting for the prompt")};
    return {};
}

model::Result NemoSession::copy_logits(int row, float* out) {
    if (!ready_) return {model::Status::Error, init_error_};
    if (!have_logits_) return {model::Status::Error, "nemotron_h: no window has run, so there are no logits to read"};
    if (row != 0) return {model::Status::Error, "nemotron_h: row " + std::to_string(row) + " is outside the window's 1 rows of logits"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, cuda_err("waiting for the logits")};
    if (cudaMemcpy(out, logits_.p, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, cuda_err("copying the logits")};
    return {};
}

model::Result NemoSession::set_logit_bias(const float* bias) {
    if (!ready_) return {model::Status::Error, init_error_};
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
    if (!bias_.p && !bias_.allocate(bytes))
        return {model::Status::Error, std::string("nemotron_h: allocating a logit bias: ") + cudaGetErrorString(bias_.last_error)};
    if (cudaMemcpyAsync(bias_.p, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, cuda_err("uploading the logit bias")};
    host_bias_.assign(bias, bias + g_.n_vocab);
    return {};
}

model::Result NemoSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ready_) return {model::Status::Error, init_error_};
    if (!have_logits_) return {model::Status::Error, "nemotron_h: no window has run, so there is nothing to draw again"};
    if (row != 0) return {model::Status::Error, "nemotron_h: row " + std::to_string(row) + " is outside the last window's 1 rows"};
    if (allow_mask) {
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (!mask_.p && !mask_.allocate(bytes))
            return {model::Status::Error, std::string("nemotron_h: allocating a grammar mask: ") + cudaGetErrorString(mask_.last_error)};
        if (cudaMemcpyAsync(mask_.p, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, cuda_err("uploading the grammar mask")};
    }
    if (bias) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (!resample_bias_.p && !resample_bias_.allocate(bytes))
            return {model::Status::Error,
                    std::string("nemotron_h: allocating a resample bias: ") + cudaGetErrorString(resample_bias_.last_error)};
        if (cudaMemcpyAsync(resample_bias_.p, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, cuda_err("uploading the resample bias")};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? resample_bias_.as<float>() : (bias_on_ ? bias_.as<float>() : nullptr);
    sp.allow_mask = allow_mask ? mask_.as<uint32_t>() : nullptr;
    sp.counter = draws_++;
    kernels::sample_tokens(logits_.as<float>(), 1, g_.n_vocab, nullptr, 0, sp, pick_.as<int32_t>(), stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_.p, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, cuda_err("the masked draw failed")};
    token = got;
    return {};
}

}  // namespace

uint64_t session_state_bytes(const Geometry& g) noexcept {
    uint64_t b = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (g.kind[(size_t) l] == 'M')
            b += (uint64_t) g.ssm_conv_dim * (uint64_t) g.conv_kernel * sizeof(float) +
                 (uint64_t) g.ssm_heads * (uint64_t) g.ssm_head_dim * (uint64_t) g.ssm_state * sizeof(float);
    return b;
}

uint64_t kv_bytes_per_token(const Geometry& g) noexcept {
    return (uint64_t) g.n_attn() * 2ull * (uint64_t) g.n_head_kv * (uint64_t) g.head_dim * sizeof(uint16_t);
}

uint64_t session_workspace_bytes(const Geometry& g, int64_t cap) noexcept {
    const uint64_t E = (uint64_t) g.n_embd, k = (uint64_t) g.expert_used;
    const uint64_t q_dim = (uint64_t) g.n_head * (uint64_t) g.head_dim, kv_dim = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
    auto floats = [](uint64_t n) { return n * sizeof(float); };
    uint64_t b = 0;
    b += floats(E) * 2;                                   // hidden, normed
    b += floats((uint64_t) g.ssm_in_proj) + floats((uint64_t) g.ssm_conv_dim) + floats((uint64_t) g.ssm_inner) + floats(E);
    b += floats(q_dim) + floats(kv_dim) * 2 + floats(q_dim) + floats(E);
    b += (uint64_t) kernels::gqa_decode_scratch_floats(cap, 1, g.n_head, g.head_dim) * sizeof(float);
    b += floats((uint64_t) g.expert_count) + floats(k) + floats((uint64_t) g.shared_ff) + floats(E);
    b += floats((uint64_t) g.n_vocab) + floats(k * E);
    b += (uint64_t) kernels::native_q8_1_bytes(g.n_embd);
    kernels::NativeExpertLayout L = kernels::native_expert_layout(kNvfp4, kNvfp4, g.n_embd, g.expert_ff);
    kernels::native_expert_gateless(L, kRelu2Cap);
    b += (uint64_t) kernels::native_expert_scratch_bytes(L, (int64_t) k) + 256;
    b += k * (uint64_t) g.expert_blob_bytes;              // staged expert blobs
    b += k * sizeof(unsigned long long) + (k + 1) * sizeof(int32_t) + sizeof(int32_t) + k * sizeof(int32_t) * 2;
    return b;
}

std::unique_ptr<model::ModelSession> make_session(NemoModel& model, int64_t context, std::string& err) {
    auto s = std::make_unique<NemoSession>(model, context);
    if (!s->init_error().empty()) {
        err = s->init_error();
        return nullptr;
    }
    return s;
}

}  // namespace stralith::models::nemotron_h
