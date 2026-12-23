// src/models/nemotron_h/pack.hpp - the Nemotron-H pack read from its header: the non-expert tensors of `gguf` (by name,
// with their absolute file offsets) and the routed experts' layout in `experts`.
#pragma once

#include "stralith/core/model_file.hpp"
#include "models/nemotron_h/meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace stralith::models::nemotron_h {

struct TensorRef {
    std::string name;
    int type_id = 0;
    uint64_t ne0 = 0, ne1 = 0;   ///< engine shape [ne0, ne1]; ne0 is the contiguous row width
    uint64_t offset = 0;         ///< absolute offset in the pack file
    uint64_t bytes = 0;
};

struct ExpertLayerRef {
    int layer = 0;
    int gu_type = kNvfp4, d_type = kNvfp4;
    uint64_t offset = 0;         ///< relative to the `experts` section
    uint64_t blob_bytes = 0;     ///< one expert's padded blob (native_expert_stride)
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;   ///< every entry of meta.tensors
    std::vector<ExpertLayerRef> experts;        ///< the MoE layers, in layer order
    std::map<int, int> layer_expert;            ///< model layer -> index into `experts`
    uint64_t gguf_offset = 0;
    uint64_t experts_offset = 0;
    uint64_t experts_bytes = 0;
    bool has_dflash2 = false;
    uint64_t dflash2_offset = 0;
    uint64_t dflash2_bytes = 0;
    std::vector<int> dflash2_targets;   ///< target layer ids whose residual outputs the drafter reads
    std::string path;

    const TensorRef* find(const std::string& name) const {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* layer_tensor(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// One tensor the pack must carry, with its engine shape.
struct TensorSpec {
    std::string name;
    int type_id = 0;   ///< 30 BF16, 0 F32
    uint64_t ne0 = 0, ne1 = 0;
    uint64_t bytes() const { return ne1 ? ne0 * ne1 * (type_id == 30 ? 2u : 4u) : ne0 * (type_id == 30 ? 2u : 4u); }
};

/// Every non-expert tensor of the contract, in a stable order (globals, then layer by layer).
std::vector<TensorSpec> expected_tensors(const Geometry& g);

/// Opens and validates a `.basalt` nemotron_h pack: metadata, tensor table, experts layout.  `err` says what is wrong.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// Parses and validates the `experts.layout` text against `g`: the `# experts nemotron_h v1` header, then one
/// `layer up_type down_type offset blob_bytes` line per MoE layer, in layer order with contiguous offsets.  Rejects a
/// duplicate or missing MoE layer, a non-MoE layer, a non-NVFP4 type, a wrong blob size/offset and a missing header.
/// `where` prefixes the error text ("<pack>: ...").
bool parse_expert_layout(const std::string& text, const Geometry& g, const std::string& where,
                         std::vector<ExpertLayerRef>& experts, std::map<int, int>& layer_expert, std::string& err);

}  // namespace stralith::models::nemotron_h
