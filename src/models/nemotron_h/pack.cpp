// src/models/nemotron_h/pack.cpp - reads and validates the header of a nemotron_h `.basalt` pack.
#include "models/nemotron_h/pack.hpp"

#include "stralith/artifact/gguf_reader.hpp"   // GgufFile, ggml_type_name
#include "stralith/log.hpp"

#include <cstdlib>
#include <sstream>

namespace stralith::models::nemotron_h {
namespace {

using core::Json;

int type_of(const Json* t) {
    if (t == nullptr) return -1;
    if (t->type == Json::Type::Int) return (int) t->u64();
    if (t->type == Json::Type::String) return t->s == "BF16" ? 30 : t->s == "F32" ? 0 : -2;
    return -1;
}

}  // namespace

std::vector<TensorSpec> expected_tensors(const Geometry& g) {
    std::vector<TensorSpec> out;
    auto add = [&](std::string name, int type, uint64_t ne0, uint64_t ne1 = 0) {
        out.push_back({std::move(name), type, ne0, ne1});
    };
    const uint64_t E = (uint64_t) g.n_embd, V = (uint64_t) g.n_vocab;
    add("token_embd.weight", 30, E, V);
    add("output.weight", 30, E, V);
    add("output_norm.weight", 0, E);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", 0, E);
        switch (g.kind[(size_t) l]) {
            case 'M':
                add(p + "ssm_in.weight", 30, E, (uint64_t) g.ssm_in_proj);
                add(p + "ssm_out.weight", 30, (uint64_t) g.ssm_inner, E);
                add(p + "ssm_conv1d.weight", 0, (uint64_t) g.conv_kernel, (uint64_t) g.ssm_conv_dim);
                add(p + "ssm_conv1d.bias", 0, (uint64_t) g.ssm_conv_dim);
                add(p + "ssm_a", 0, (uint64_t) g.ssm_heads);
                add(p + "ssm_dt.bias", 0, (uint64_t) g.ssm_heads);
                add(p + "ssm_d", 0, (uint64_t) g.ssm_heads);
                add(p + "ssm_norm.weight", 0, (uint64_t) g.ssm_inner);
                break;
            case '*': {
                const uint64_t Q = (uint64_t) g.n_head * (uint64_t) g.head_dim;
                const uint64_t KV = (uint64_t) g.n_head_kv * (uint64_t) g.head_dim;
                add(p + "attn_q.weight", 30, E, Q);
                add(p + "attn_k.weight", 30, E, KV);
                add(p + "attn_v.weight", 30, E, KV);
                add(p + "attn_output.weight", 30, Q, E);
                break;
            }
            case 'E':
                add(p + "ffn_gate_inp.weight", 30, E, (uint64_t) g.expert_count);
                add(p + "exp_probs_b.bias", 0, (uint64_t) g.expert_count);
                add(p + "ffn_up_shexp.weight", 30, E, (uint64_t) g.shared_ff);
                add(p + "ffn_down_shexp.weight", 30, (uint64_t) g.shared_ff, E);
                break;
        }
    }
    return out;
}

bool parse_expert_layout(const std::string& text, const Geometry& g, const std::string& where,
                         std::vector<ExpertLayerRef>& experts, std::map<int, int>& layer_expert, std::string& err) {
    experts.clear();
    layer_expert.clear();
    std::istringstream in(text);
    std::string line;
    bool header = false;
    int index = 0;
    std::vector<bool> seen((size_t) g.n_layers, false);
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '#') {
            if (line.rfind("# experts nemotron_h v1", 0) == 0) header = true;
            continue;
        }
        std::istringstream ls(line);
        long long layer = -1, gu = 0, dn = 0, blob = 0;
        unsigned long long off = 0;
        if (!(ls >> layer >> gu >> dn >> off >> blob)) {
            err = where + ": experts.layout: bad line '" + line + "'";
            return false;
        }
        if (layer < 0 || layer >= g.n_layers || g.kind[(size_t) layer] != 'E') {
            err = where + ": experts.layout names layer " + std::to_string(layer) + ", which is not a MoE layer";
            return false;
        }
        if (seen[(size_t) layer]) {
            err = where + ": experts.layout layer " + std::to_string(layer) +
                  " appears more than once; each MoE layer needs exactly one line";
            return false;
        }
        if (!experts.empty() && (int) layer <= experts.back().layer) {
            err = where + ": experts.layout layers must be listed in increasing order (layer " + std::to_string(layer) +
                  " follows layer " + std::to_string(experts.back().layer) + ")";
            return false;
        }
        if (gu != kNvfp4 || dn != kNvfp4) {
            err = where + ": experts.layout layer " + std::to_string(layer) + " is type " + std::to_string(gu) + "/" +
                  std::to_string(dn) + "; the pack contract is NVFP4 (40) for both";
            return false;
        }
        if (blob != (long long) g.expert_blob_bytes) {
            err = where + ": experts.layout layer " + std::to_string(layer) + " blob " + std::to_string(blob) +
                  " B; this geometry's NVFP4 [up | down] blob is " + std::to_string(g.expert_blob_bytes) + " B";
            return false;
        }
        const uint64_t want_off = (uint64_t) index * (uint64_t) g.expert_count * (uint64_t) g.expert_blob_bytes;
        if ((uint64_t) off != want_off) {
            err = where + ": experts.layout layer " + std::to_string(layer) + " offset " + std::to_string(off) +
                  "; the layer order gives " + std::to_string(want_off);
            return false;
        }
        seen[(size_t) layer] = true;
        experts.push_back({(int) layer, (int) gu, (int) dn, (uint64_t) off, (uint64_t) blob});
        layer_expert[(int) layer] = index;
        ++index;
    }
    if (!header) {
        err = where + ": experts.layout has no '# experts nemotron_h v1' header (the v8 header is another layout)";
        return false;
    }
    std::string missing;
    for (int l = 0; l < g.n_layers; ++l)
        if (g.kind[(size_t) l] == 'E' && !seen[(size_t) l]) missing += (missing.empty() ? "" : ", ") + std::to_string(l);
    if (index != g.n_moe() || !missing.empty()) {
        err = where + ": experts.layout lists " + std::to_string(index) + " MoE layers; the pattern has " +
              std::to_string(g.n_moe());
        if (!missing.empty()) err += " (missing layer " + missing + ")";
        else if (index > g.n_moe()) err += " (too many lines)";
        return false;
    }
    if (layer_expert.size() != (size_t) g.n_moe()) {
        err = where + ": experts.layout maps " + std::to_string(layer_expert.size()) + " of the " + std::to_string(g.n_moe()) +
              " MoE layers";
        return false;
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    p.path = path;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (arch == nullptr || !arch->is_string() || arch->s != kArch) {
        err = path + ": not a nemotron_h pack (meta.arch is " +
              (arch && arch->is_string() ? "'" + arch->s + "'" : std::string("missing")) + ")";
        return false;
    }
    const core::ModelFile::Section* gg = p.file.find("gguf");
    const core::ModelFile::Section* ex = p.file.find("experts");
    const core::ModelFile::Section* el = p.file.find("experts.layout");
    if (gg == nullptr || ex == nullptr || el == nullptr) {
        err = path + ": a nemotron_h pack needs the gguf, experts and experts.layout sections";
        return false;
    }
    p.gguf_offset = gg->offset;
    p.experts_offset = ex->offset;
    p.experts_bytes = ex->bytes;
    if (const core::ModelFile::Section* df = p.file.find("dflash2")) {
        const Json* d = meta.get("dflash2");
        const Json* tl = d != nullptr && d->is_object() ? d->get("target_layers") : nullptr;
        if (tl == nullptr || !tl->is_array()) {
            err = path + ": dflash2 section without meta.dflash2.target_layers";
            return false;
        }
        p.has_dflash2 = true;
        p.dflash2_offset = df->offset;
        p.dflash2_bytes = df->bytes;
        for (const Json& x : tl->items) {
            if (!x.is_number()) {
                err = path + ": meta.dflash2.target_layers is not a list of layer ids";
                return false;
            }
            p.dflash2_targets.push_back((int) x.u64());
        }
        for (int t : p.dflash2_targets) {
            if (t < 0 || t >= (int) p.geo.n_layers) {
                err = path + ": meta.dflash2.target_layers names layer " + std::to_string(t) + " outside the model";
                return false;
            }
        }
    }

    // Geometry and the metadata rules, from the same gguf_kv the adapter validates (the virtual GGUF view).
    {
        if (!p.file.register_gguf_view(err)) return false;
        try {
            const GgufFile g(path);
            if (!read_geometry(g, p.geo, err)) {
                err = path + ": " + err;
                return false;
            }
        } catch (const std::exception& e) {
            err = path + ": " + e.what();
            return false;
        }
    }
    const Geometry& g = p.geo;

    // ---- the tensor table.
    const Json* tj = meta.get("tensors");
    if (tj == nullptr || !tj->is_object()) {
        err = path + ": meta.tensors is missing";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type_id = type_of(t.get("type_id"));
        if (r.type_id != 30 && r.type_id != 0) {
            const Json* ts = t.get("type");
            r.type_id = type_of(ts);
            if (r.type_id != 30 && r.type_id != 0) {
                err = path + ": tensor " + name + " is not BF16 or F32";
                return false;
            }
        }
        const Json* sh = t.get("shape");
        const Json* off = t.get("offset");
        const Json* by = t.get("bytes");
        if (sh == nullptr || !sh->is_array() || sh->items.empty() || sh->items.size() > 2 || off == nullptr ||
            !off->is_number() || by == nullptr || !by->is_number()) {
            err = path + ": tensor " + name + " has a malformed record";
            return false;
        }
        r.ne0 = sh->items[0].u64();
        r.ne1 = sh->items.size() > 1 ? sh->items[1].u64() : 0;
        r.bytes = by->u64();
        r.offset = gg->offset + off->u64();
        if (off->u64() + r.bytes > gg->bytes) {
            err = path + ": tensor " + name + " lies past the gguf section";
            return false;
        }
        p.tensors.emplace(name, std::move(r));
    }

    // ---- every tensor the contract names, with its type and shape.
    for (const TensorSpec& want : expected_tensors(g)) {
        const TensorRef* got = p.find(want.name);
        if (got == nullptr) {
            err = path + ": the pack has no tensor " + want.name;
            return false;
        }
        if (got->type_id != want.type_id || got->ne0 != want.ne0 || got->ne1 != want.ne1 || got->bytes != want.bytes()) {
            const auto name_of = [](int t) { return t == 30 ? "BF16" : t == 0 ? "F32" : "other"; };
            err = path + ": tensor " + want.name + " is " + name_of(got->type_id) + " [" + std::to_string(got->ne0) + "," +
                  std::to_string(got->ne1) + "] " + std::to_string(got->bytes) + " B; this geometry wants " +
                  name_of(want.type_id) + " [" + std::to_string(want.ne0) + "," + std::to_string(want.ne1) + "] " +
                  std::to_string(want.bytes()) + " B";
            return false;
        }
    }

    // ---- the experts layout: header `# experts nemotron_h v1`, then one line per MoE layer.
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    if (!parse_expert_layout(std::string(text.begin(), text.end()), g, path, p.experts, p.layer_expert, err)) return false;
    const uint64_t total = (uint64_t) g.n_moe() * (uint64_t) g.expert_count * (uint64_t) g.expert_blob_bytes;
    if (ex->bytes != total) {
        err = path + ": experts section holds " + std::to_string(ex->bytes) + " B; the layout comes to " + std::to_string(total);
        return false;
    }
    stralith::log::info("stralith nemotron_h", "%s: %d layers (%d mamba, %d moe, %d attention), hidden %d, vocab %d, %d experts x %d NVFP4",
                      path.c_str(), g.n_layers, g.n_mamba(), g.n_moe(), g.n_attn(), g.n_embd, g.n_vocab, g.expert_count, g.expert_ff);
    return true;
}

}  // namespace stralith::models::nemotron_h
