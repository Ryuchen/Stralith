// src/models/nemotron_h/model.cpp - loads a Nemotron-H pack: dense tensors to the card through the shared LoadPlan,
// the routed experts left in the mapped pack, one session's caches sized from the context.
#include "models/nemotron_h/model.hpp"

#include "stralith/core/loader.hpp"
#include "stralith/log.hpp"
#include "models/nemotron_h/meta.hpp"
#include "models/nemotron_h/session.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace stralith::models::nemotron_h {
namespace {

std::string cuda_error(const char* what) {
    return std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
}

}  // namespace

NemoModel::~NemoModel() {
    for (auto& [name, t] : dev_)
        if (t.ptr) cudaFree(t.ptr);
    dev_.clear();
    layers_.clear();
    experts_.reset();
}

bool NemoModel::load(const std::string& path, core::LoadPlan& reads, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;
    const Geometry& g = pack_.geo;

    desc_ = model::ModelDesc{};
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.expert_count;
    desc_.n_expert_used = g.expert_used;
    desc_.n_ff_exp = g.expert_ff;
    desc_.n_expert_shared = g.shared_count;
    desc_.context_length = g.context;

    // Routed experts stay in the pack: map the experts section read-only and copy the selected blobs to a staging buffer
    // on the card per MoE layer.
    {
        std::string why;
        auto m = platform::MappedFile::open_ro(path, &why, platform::MapOptions{pack_.experts_offset, pack_.experts_bytes});
        if (!m) {
            err = "cannot map the experts section of " + path + ": " + why;
            return false;
        }
        experts_ = std::move(*m);
    }

    // Every non-expert tensor is copied to the card as it is stored (BF16 matrices, F32 norms/parameters).
    const int file = reads.file(path);
    uint64_t total = 0;
    for (const auto& [name, t] : pack_.tensors) {
        DevTensor d;
        d.type = t.type_id;
        d.bytes = t.bytes;
        if (cudaMalloc(&d.ptr, (size_t) t.bytes) != cudaSuccess) {
            err = cuda_error(("out of device memory loading " + name + " (" + std::to_string(t.bytes) + " B)").c_str());
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        reads.add(it);
        total += t.bytes;
        dev_.emplace(name, std::move(d));
    }
    build_layers();
    stralith::log::info("stralith nemotron_h", "%s: %zu dense tensors, %.2f GiB on cuda%d; %zu expert layers in the mapped pack (%.2f GiB)",
                      path.c_str(), dev_.size(), (double) total / (1024.0 * 1024.0 * 1024.0), device_, pack_.experts.size(),
                      (double) pack_.experts_bytes / (1024.0 * 1024.0 * 1024.0));
    return true;
}

void NemoModel::build_layers() {
    const Geometry& g = pack_.geo;
    layers_.assign((size_t) g.n_layers, {});
    int mamba = 0, attn = 0;
    auto ptr = [&](int layer, const char* suffix) { return dev_.at("blk." + std::to_string(layer) + "." + suffix).ptr; };
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        w.kind = g.kind[(size_t) l];
        w.norm = (const float*) ptr(l, "attn_norm.weight");
        if (w.kind == 'M') {
            w.ssm_in = (const uint16_t*) ptr(l, "ssm_in.weight");
            w.ssm_out = (const uint16_t*) ptr(l, "ssm_out.weight");
            w.conv_w = (const float*) ptr(l, "ssm_conv1d.weight");
            w.conv_b = (const float*) ptr(l, "ssm_conv1d.bias");
            w.a_log = (const float*) ptr(l, "ssm_a");
            w.dt_bias = (const float*) ptr(l, "ssm_dt.bias");
            w.d = (const float*) ptr(l, "ssm_d");
            w.ssm_norm = (const float*) ptr(l, "ssm_norm.weight");
            w.mamba_index = mamba++;
        } else if (w.kind == '*') {
            w.attn_q = (const uint16_t*) ptr(l, "attn_q.weight");
            w.attn_k = (const uint16_t*) ptr(l, "attn_k.weight");
            w.attn_v = (const uint16_t*) ptr(l, "attn_v.weight");
            w.attn_o = (const uint16_t*) ptr(l, "attn_output.weight");
            w.attn_index = attn++;
        } else {
            w.gate_inp = (const uint16_t*) ptr(l, "ffn_gate_inp.weight");
            w.exp_bias = (const float*) ptr(l, "exp_probs_b.bias");
            w.shexp_up = (const uint16_t*) ptr(l, "ffn_up_shexp.weight");
            w.shexp_down = (const uint16_t*) ptr(l, "ffn_down_shexp.weight");
            const auto it = pack_.layer_expert.find(l);
            w.expert_group = it == pack_.layer_expert.end() ? -1 : it->second;
        }
    }
}

model::Result NemoModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "nemotron_h: no model path"};
    spec_ = req.spec >= 2 ? req.spec : 1;
    std::string err;
    if (!load(req.paths.front(), reads, err)) return {model::Status::Error, "nemotron_h: " + err};

    const Geometry& g = pack_.geo;
    int64_t context = req.max_context > 0 ? req.max_context : g.context;
    if (g.context > 0 && context > g.context) context = g.context;
    if (context <= 0) context = 1024;
    context_ = context;

    std::unique_ptr<model::ModelSession> s = make_session(*this, context_, err);
    if (!s) return {model::Status::Error, "nemotron_h: " + err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result NemoModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>&) {
    spec_ = req.spec >= 2 ? req.spec : 1;
    // The pack stores ssm_a = -exp(A_log) already evaluated; the Mamba2 mixer core takes A_log and computes -exp itself.
    // Invert the map once here (fp32, 64 values per layer): a round trip of ~1 ulp, well inside the forward's noise.
    for (const LayerWeights& w : layers_) {
        if (w.kind != 'M') continue;
        const int n = pack_.geo.ssm_heads;
        std::vector<float> a((size_t) n);
        if (cudaMemcpy(a.data(), w.a_log, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: " + cuda_error("reading ssm_a")};
        for (int h = 0; h < n; ++h) {
            if (!(a[(size_t) h] < 0.0f) || !std::isfinite(a[(size_t) h]))
                return {model::Status::Error, "nemotron_h: ssm_a[" + std::to_string(h) + "] is " + std::to_string(a[(size_t) h]) +
                                               "; the pack contract stores -exp(A_log), which must be finite and negative"};
            a[(size_t) h] = std::log(-a[(size_t) h]);
        }
        float* dst = const_cast<float*>(w.a_log);
        if (cudaMemcpy(dst, a.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return {model::Status::Error, "nemotron_h: " + cuda_error("writing A_log")};
    }
    if (cudaDeviceSynchronize() != cudaSuccess)
        return {model::Status::Error, "nemotron_h: " + cuda_error("after the load")};
    return {};
}

}  // namespace stralith::models::nemotron_h
