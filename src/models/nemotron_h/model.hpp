// src/models/nemotron_h/model.hpp - a loaded Nemotron-H pack: every dense tensor on the card (BF16 matrices and F32
// norms / Mamba2 parameters), the routed expert blobs left in the pack (mapped read-only), and one session's caches.
#pragma once

#include "stralith/model/adapter.hpp"
#include "stralith/platform/mapped_file.hpp"
#include "models/nemotron_h/pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace stralith::models::nemotron_h {

/// One layer's weights: device pointers into the loaded dense tensors (all F32 unless noted BF16).
struct LayerWeights {
    char kind = 0;
    const float* norm = nullptr;              ///< blk.N.attn_norm.weight [n_embd]
    // Mamba2
    const uint16_t* ssm_in = nullptr;         ///< BF16 [in_proj_width][n_embd]
    const uint16_t* ssm_out = nullptr;        ///< BF16 [n_embd][ssm_inner]
    const float* conv_w = nullptr;            ///< [conv_dim * conv_kernel], row [channel][tap]
    const float* conv_b = nullptr;            ///< [conv_dim]
    const float* a_log = nullptr;             ///< [ssm_heads]; attach() replaces the pack's ssm_a (-exp(A_log)) with A_log
    const float* dt_bias = nullptr;           ///< [ssm_heads]
    const float* d = nullptr;                 ///< [ssm_heads]
    const float* ssm_norm = nullptr;          ///< [ssm_inner]
    // NoPE attention
    const uint16_t* attn_q = nullptr;         ///< BF16 [n_head * head_dim][n_embd]
    const uint16_t* attn_k = nullptr;         ///< BF16 [n_head_kv * head_dim][n_embd]
    const uint16_t* attn_v = nullptr;
    const uint16_t* attn_o = nullptr;         ///< BF16 [n_embd][n_head * head_dim]
    // ReLU^2 MoE
    const uint16_t* gate_inp = nullptr;       ///< BF16 [n_expert][n_embd]
    const float* exp_bias = nullptr;          ///< [n_expert] e_score_correction_bias
    const uint16_t* shexp_up = nullptr;       ///< BF16 [shared_ff][n_embd]
    const uint16_t* shexp_down = nullptr;     ///< BF16 [n_embd][shared_ff]
    int expert_group = -1;                    ///< index into Pack::experts (MoE layers)
    int mamba_index = -1;                     ///< index among the Mamba2 layers (state slot)
    int attn_index = -1;                      ///< index among the attention layers (KV slot)
};

class NemoModel final : public model::LoadedModel {
public:
    ~NemoModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    const Geometry& geo() const { return pack_.geo; }
    const Pack& pack() const { return pack_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    int device() const { return device_; }
    const uint16_t* token_embd() const { return (const uint16_t*) dev_.at("token_embd.weight").ptr; }
    const uint16_t* output_weight() const { return (const uint16_t*) dev_.at("output.weight").ptr; }
    const float* output_norm() const { return (const float*) dev_.at("output_norm.weight").ptr; }
    bool has_dflash2() const { return pack_.has_dflash2; }
    const std::vector<int>& dflash2_targets() const { return pack_.dflash2_targets; }
    int spec() const { return spec_; }
    /// A routed expert's blob in the mapped pack: `group` is LayerWeights::expert_group, `expert` 0..n_expert-1.
    const uint8_t* expert_ptr(int group, int expert) const {
        // A malformed layout must be refused by the loader; this guard keeps a caller that skipped it from indexing
        // the expert table out of bounds (null: no such blob, the session reports an error).
        if (group < 0 || group >= (int) pack_.experts.size() || expert < 0 || expert >= pack_.geo.expert_count) return nullptr;
        const ExpertLayerRef& e = pack_.experts[(size_t) group];
        return experts_.data() + e.offset + (uint64_t) expert * e.blob_bytes;
    }
    uint64_t blob_bytes() const { return pack_.geo.expert_blob_bytes; }

    struct DevTensor {
        void* ptr = nullptr;
        int type = 0;
        uint64_t bytes = 0;
    };

private:
    bool load(const std::string& path, core::LoadPlan& reads, std::string& err);
    void build_layers();

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::vector<LayerWeights> layers_;
    platform::MappedFile experts_;
    int device_ = 0;
    int64_t context_ = 0;
    int spec_ = 1;                         ///< rows per window when the DFlash2 drafter runs (1: plain decode)
};

}  // namespace stralith::models::nemotron_h
