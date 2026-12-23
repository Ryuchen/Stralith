// src/models/nemotron_h/meta.hpp - what a nemotron_h pack's metadata says about the model: geometry, the layer table
// and the checks every tensor the loader reads is held to.  Free of the runtime, so the adapter and a CPU test can check
// a pack's header without loading a weight.
//
// The rules are the ones tools/convert/arch/nemotron_h.py applies to the source checkpoint (the single source of truth
// for the contract, tools/convert/NEMOTRON_H_PACK.md): the values are geometry, not hard-coded to the shipped release, so
// a small synthetic pack with the same keys runs the same code path as the 52-layer model.
#pragma once

#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/model/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stralith::models::nemotron_h {

inline constexpr const char* kArch = "nemotron_h";
inline constexpr const char* kPrefix = "nemotron_h.";
inline constexpr int kNvfp4 = 40;       ///< ggml type id of the routed experts' NVFP4 rows

struct Geometry {
    int n_layers = 0;
    int n_embd = 0;
    int n_vocab = 0;
    int64_t context = 0;
    std::vector<char> kind;              ///< per layer: 'M' mamba, 'E' moe, '*' attention
    std::string pattern;

    int n_head = 0, n_head_kv = 0, head_dim = 0;
    float eps = 1e-5f;

    int ssm_state = 0, ssm_heads = 0, ssm_head_dim = 0, ssm_groups = 0, conv_kernel = 0;
    int ssm_inner = 0;                   ///< ssm_heads * ssm_head_dim (4096)
    int ssm_conv_dim = 0;                ///< inner + 2 * groups * state (6144)
    int ssm_in_proj = 0;                 ///< inner + conv_dim + ssm_heads (10304)
    int ssm_norm_group = 0;              ///< inner / groups (512)

    int expert_count = 0, expert_used = 0, expert_ff = 0;
    int shared_ff = 0, shared_count = 0;
    float expert_scale = 2.5f;
    int64_t expert_blob_bytes = 0;       ///< one expert blob, padded to 144 bytes

    int n_mamba() const {
        int n = 0;
        for (char c : kind) n += c == 'M';
        return n;
    }
    int n_moe() const {
        int n = 0;
        for (char c : kind) n += c == 'E';
        return n;
    }
    int n_attn() const {
        int n = 0;
        for (char c : kind) n += c == '*';
        return n;
    }
    /// byte offset of layer `layer`'s experts inside the `experts` section (0 for a non-MoE layer).
    int64_t expert_layer_offset(int layer) const {
        int seen = 0;
        for (int l = 0; l < layer; ++l) seen += kind[(size_t) l] == 'E';
        return (int64_t) seen * (int64_t) expert_count * expert_blob_bytes;
    }
};

namespace detail {

inline const MetaValue* key(const GgufFile& g, const char* suffix) { return g.get(std::string(kPrefix) + suffix); }

inline bool number(const GgufFile& g, const char* suffix, double& out) {
    const MetaValue* v = key(g, suffix);
    if (v == nullptr || !v->is_num()) return false;
    out = v->num();
    return true;
}

inline std::string string_of(const MetaValue* v) { return v != nullptr && v->type == MetaType::STRING ? v->s : std::string(); }

}  // namespace detail

/// Parse and validate the `nemotron_h.*` metadata.  Returns the geometry and sets `err` on the first rule broken.
inline bool read_geometry(const GgufFile& g, Geometry& geo, std::string& err) {
    std::vector<std::string> missing;
    auto u = [&](const char* suffix) {
        double d = 0;
        if (!detail::number(g, suffix, d)) {
            missing.emplace_back(suffix);
            return (int) 0;
        }
        return (int) d;
    };
    auto i64 = [&](const char* suffix) {
        double d = 0;
        if (!detail::number(g, suffix, d)) {
            missing.emplace_back(suffix);
            return (int64_t) 0;
        }
        return (int64_t) d;
    };
    auto f = [&](const char* suffix) {
        double d = 0;
        if (!detail::number(g, suffix, d)) {
            missing.emplace_back(suffix);
            return 0.0f;
        }
        return (float) d;
    };

    Geometry out;
    out.n_layers = u("block_count");
    out.context = i64("context_length");
    out.n_embd = u("embedding_length");
    out.n_vocab = u("vocab_size");
    out.pattern = detail::string_of(detail::key(g, "hybrid_override_pattern"));
    out.n_head = u("attention.head_count");
    out.n_head_kv = u("attention.head_count_kv");
    out.head_dim = u("attention.key_length");
    const int value_length = u("attention.value_length");
    out.eps = f("attention.layer_norm_rms_epsilon");
    out.conv_kernel = u("ssm.conv_kernel");
    out.ssm_state = u("ssm.state_size");
    out.ssm_heads = u("ssm.head_count");
    out.ssm_head_dim = u("ssm.head_dim");
    out.ssm_groups = u("ssm.group_count");
    const int rank = u("ssm.time_step_rank");
    const int inner = u("ssm.inner_size");
    const int conv_dim = u("ssm.conv_channels");
    const int in_proj = u("ssm.in_proj_width");
    const int norm_group = u("ssm.norm_group_size");
    out.expert_count = u("expert_count");
    out.expert_used = u("expert_used_count");
    out.expert_ff = u("expert_feed_forward_length");
    out.shared_ff = u("expert_shared_feed_forward_length");
    out.shared_count = u("expert_shared_count");
    out.expert_scale = f("expert_weights_scale");

    if (!missing.empty()) {
        err = "meta.gguf_kv lacks nemotron_h." + missing.front();
        return false;
    }
    if (out.n_layers <= 0 || out.n_embd <= 0 || out.n_vocab <= 0) {
        err = "meta.gguf_kv: block_count / embedding_length / vocab_size must be positive";
        return false;
    }
    if (out.n_embd % 128 != 0) {
        err = "embedding_length " + std::to_string(out.n_embd) + " is not a multiple of 128 (the router's check)";
        return false;
    }
    // ---- the layer table: pattern and layer.kind must agree, character for character.
    if ((int) out.pattern.size() != out.n_layers) {
        err = "hybrid_override_pattern holds " + std::to_string(out.pattern.size()) + " characters for " +
              std::to_string(out.n_layers) + " layers";
        return false;
    }
    const MetaValue* kinds = detail::key(g, "layer.kind");
    if (kinds == nullptr || kinds->type != MetaType::ARRAY || kinds->count != (uint64_t) out.n_layers ||
        kinds->items.size() != kinds->count) {
        err = "layer.kind must list exactly " + std::to_string(out.n_layers) + " mixer kinds";
        return false;
    }
    out.kind.reserve((size_t) out.n_layers);
    for (int l = 0; l < out.n_layers; ++l) {
        const char c = out.pattern[(size_t) l];
        if (c != 'M' && c != 'E' && c != '*') {
            err = "hybrid_override_pattern holds '" + std::string(1, c) + "' at layer " + std::to_string(l) +
                  "; the alphabet is M (mamba), E (moe), * (attention)";
            return false;
        }
        const std::string want = c == 'M' ? "mamba" : c == 'E' ? "moe" : "attention";
        if (kinds->items[(size_t) l].s != want) {
            err = "layer.kind[" + std::to_string(l) + "] is '" + kinds->items[(size_t) l].s + "', the pattern says " +
                  want;
            return false;
        }
        out.kind.push_back(c);
    }
    if (out.n_mamba() == 0 || out.n_moe() == 0 || out.n_attn() == 0) {
        err = "the layer table has no mamba / moe / attention layer";
        return false;
    }

    // ---- the switches whose misreading silently changes logits.
    if (detail::string_of(detail::key(g, "attention.position_encoding")) != "none") {
        err = "attention.position_encoding is not 'none': nemotron_h applies no rotary positional encoding";
        return false;
    }
    if (const MetaValue* v = detail::key(g, "attention.sliding_window"); v != nullptr && v->is_num() && v->num() != 0) {
        err = "attention.sliding_window is " + std::to_string((int) v->num()) + "; attention is causal and full";
        return false;
    }
    if (detail::string_of(detail::key(g, "ssm.hidden_act")) != "silu") {
        err = "ssm.hidden_act is not 'silu'";
        return false;
    }
    if (const MetaValue* v = detail::key(g, "ssm.norm_before_gate"); v != nullptr && v->is_num() && v->num() != 0) {
        err = "ssm.norm_before_gate is true; nemotron_h gates before the group RMSNorm";
        return false;
    }
    if (const MetaValue* v = detail::key(g, "expert_weights_norm"); v != nullptr && v->is_num() && v->num() == 0) {
        err = "expert_weights_norm is false; the routed weights are renormalised before the scale";
        return false;
    }
    if (detail::string_of(detail::key(g, "expert_activation")) != "relu2") {
        err = "expert_activation is not 'relu2'";
        return false;
    }
    if (const MetaValue* v = detail::key(g, "expert_group_count"); v != nullptr && v->is_num() && v->num() != 1) {
        err = "expert_group_count is " + std::to_string((int) v->num()) + "; only plain top-k (n_group 1) is built";
        return false;
    }
    if (const MetaValue* v = detail::key(g, "expert_group_used_count"); v != nullptr && v->is_num() && v->num() != 1) {
        err = "expert_group_used_count is " + std::to_string((int) v->num()) + "; only plain top-k (topk_group 1) is built";
        return false;
    }

    // ---- the geometry relations the kernels rely on.
    if (out.n_head <= 0 || out.n_head_kv <= 0 || out.n_head % out.n_head_kv != 0) {
        err = "attention heads " + std::to_string(out.n_head) + " / kv " + std::to_string(out.n_head_kv) +
              " cannot be a GQA group";
        return false;
    }
    if (out.n_head / out.n_head_kv > 16) {
        err = "attention GQA group " + std::to_string(out.n_head / out.n_head_kv) + " exceeds the shared kernel's 16";
        return false;
    }
    if (out.head_dim != 128 || value_length != out.head_dim) {
        err = "attention key_length/value_length must both be 128 (the shared GQA kernel's width), got " +
              std::to_string(out.head_dim) + "/" + std::to_string(value_length);
        return false;
    }
    if (out.ssm_heads <= 0 || out.ssm_head_dim <= 0 || out.ssm_state <= 0 || out.ssm_groups <= 0 ||
        out.ssm_heads % out.ssm_groups != 0 || out.ssm_state > 1024 || out.ssm_groups > out.ssm_heads) {
        err = "ssm geometry (heads " + std::to_string(out.ssm_heads) + ", head_dim " + std::to_string(out.ssm_head_dim) +
              ", state " + std::to_string(out.ssm_state) + ", groups " + std::to_string(out.ssm_groups) + ") is not valid";
        return false;
    }
    if (out.conv_kernel < 1 || out.conv_kernel > 8) {
        err = "ssm.conv_kernel " + std::to_string(out.conv_kernel) + " is outside 1..8";
        return false;
    }
    out.ssm_inner = out.ssm_heads * out.ssm_head_dim;
    out.ssm_conv_dim = out.ssm_inner + 2 * out.ssm_groups * out.ssm_state;
    out.ssm_in_proj = out.ssm_inner + out.ssm_conv_dim + out.ssm_heads;
    out.ssm_norm_group = out.ssm_inner / out.ssm_groups;
    if (inner != out.ssm_inner || conv_dim != out.ssm_conv_dim || in_proj != out.ssm_in_proj ||
        rank != out.ssm_heads || norm_group != out.ssm_norm_group) {
        err = "ssm derived widths disagree with the geometry: inner " + std::to_string(inner) + "/" +
              std::to_string(out.ssm_inner) + ", conv " + std::to_string(conv_dim) + "/" + std::to_string(out.ssm_conv_dim) +
              ", in_proj " + std::to_string(in_proj) + "/" + std::to_string(out.ssm_in_proj) + ", rank " +
              std::to_string(rank) + "/" + std::to_string(out.ssm_heads) + ", norm group " + std::to_string(norm_group) +
              "/" + std::to_string(out.ssm_norm_group);
        return false;
    }
    if (out.ssm_norm_group % 4 != 0 || out.ssm_norm_group > 8192) {
        err = "ssm.norm_group_size " + std::to_string(out.ssm_norm_group) + " is not supported by the gated RMSNorm";
        return false;
    }
    if (out.expert_count <= 0 || out.expert_used <= 0 || out.expert_used > out.expert_count || out.expert_ff <= 0 ||
        out.shared_ff <= 0 || out.shared_count != 1) {
        err = "expert geometry (count " + std::to_string(out.expert_count) + ", used " + std::to_string(out.expert_used) +
              ", ff " + std::to_string(out.expert_ff) + ", shared " + std::to_string(out.shared_count) + " x " +
              std::to_string(out.shared_ff) + ") is not valid";
        return false;
    }
    if (out.expert_count > 512 || out.expert_used > 16) {
        err = "expert geometry exceeds the shared router's bounds (<= 512 experts, top-k <= 16)";
        return false;
    }
    if (out.expert_ff % 64 != 0) {
        err = "expert_feed_forward_length " + std::to_string(out.expert_ff) + " is not a multiple of 64 (NVFP4 rows)";
        return false;
    }
    // NVFP4 rows are 64 values; the ReLU2 path splits the up rows in two and the down's input must be a q8_1 width.
    {
        const int64_t up_row = (int64_t) (out.n_embd / 64) * 36;
        const int64_t down_row = (int64_t) (out.expert_ff / 64) * 36;
        const int64_t raw = (int64_t) out.expert_ff * up_row + (int64_t) out.n_embd * down_row + 16;
        out.expert_blob_bytes = (raw + 143) / 144 * 144;
    }
    if (out.expert_scale <= 0.0f) {
        err = "expert_weights_scale must be positive";
        return false;
    }
    // The vocabulary must match the token array's declared length when the pack carries one.
    if (const MetaValue* tokens = g.get("tokenizer.ggml.tokens");
        tokens != nullptr && tokens->type == MetaType::ARRAY && (int64_t) tokens->count != out.n_vocab) {
        err = "vocab_size " + std::to_string(out.n_vocab) + " disagrees with the vocabulary's " +
              std::to_string(tokens->count) + " tokens";
        return false;
    }
    geo = out;
    return true;
}

/// Validate a pack's metadata; empty string when it is this model.
inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (arch == nullptr || arch->type != MetaType::STRING)
        return "missing general.architecture";
    if (arch->s != kArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + std::string(kArch) + "'";
    Geometry geo;
    std::string err;
    if (!read_geometry(g, geo, err)) return err;
    return {};
}

/// The geometry the shared engine reads from the header.
inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    Geometry geo;
    std::string err;
    if (!read_geometry(g, geo, err)) return d;
    d.n_layers = geo.n_layers;
    d.n_embd = geo.n_embd;
    d.n_vocab = geo.n_vocab;
    d.n_expert = geo.expert_count;
    d.n_expert_used = geo.expert_used;
    d.n_ff_exp = geo.expert_ff;
    d.n_expert_shared = geo.shared_count;
    d.context_length = geo.context;
    // Routed expert type per model layer: the loader reads experts.layout, so the header does not guess.
    return d;
}

}  // namespace stralith::models::nemotron_h
