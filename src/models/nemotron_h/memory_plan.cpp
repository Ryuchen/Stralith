// src/models/nemotron_h/memory_plan.cpp - the dry run of a Nemotron-H start for --gpu-plan's "memory" section: the
// dense tensors, one session's fp16 KV + Mamba2 state + scratch, and the routed experts left in the mapped pack (none
// resident on the card at start).  It reads only the pack's header and section table.
#include "stralith/model/memory_plan.hpp"

#include "models/nemotron_h/meta.hpp"
#include "models/nemotron_h/session.hpp"
#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/core/model_file.hpp"
#include "stralith/program/gpu_select.hpp"

#include <algorithm>
#include <memory>
#include <string>

namespace stralith::models::nemotron_h {
namespace {

struct Header {
    Geometry geo;
    std::string err;
    uint64_t gguf_bytes = 0;
    uint64_t experts_bytes = 0;
    bool ok = false;
};

void read_header(const model::MemoryAsk& ask, Header& h) {
    if (ask.file == nullptr) {
        h.err = "nemotron_h: the pack's metadata is not open";
        return;
    }
    std::string err;
    if (!ask.file->register_gguf_view(err)) {
        h.err = "nemotron_h: " + err;
        return;
    }
    try {
        const GgufFile gg(ask.file->path());
        if (!read_geometry(gg, h.geo, err)) {
            h.err = "nemotron_h: " + err;
            return;
        }
    } catch (const std::exception& e) {
        h.err = std::string("nemotron_h: ") + e.what();
        return;
    }
    const core::ModelFile::Section* g = ask.file->find("gguf");
    const core::ModelFile::Section* e = ask.file->find("experts");
    h.gguf_bytes = g != nullptr ? g->bytes : 0;
    h.experts_bytes = e != nullptr ? e->bytes : 0;
    h.ok = true;
}

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1 || req.gpus.mode != program::GpuMode::One) {
        p.reason = "nemotron_h: the dry run covers one card with no gpu-mode";
        return;
    }
    if (!ask.kv.empty() && ask.kv != "fp16") {
        p.reason = "nemotron_h: --kv " + ask.kv + " is not supported; fp16 only";
        return;
    }
    const Header& h = ask.reads->get<Header>([&](Header& r) { read_header(ask, r); });
    if (!h.ok) {
        p.reason = h.err;
        return;
    }
    const Geometry& g = h.geo;
    int64_t context = ask.context > 0 ? ask.context : g.context;
    if (g.context > 0 && context > g.context) context = g.context;
    if (context <= 0) context = 1024;

    p.kv = "fp16";
    p.context = context;
    p.longest = g.context;
    p.experts_total = (int64_t) g.n_moe() * (int64_t) g.expert_count;
    p.experts_total_bytes = h.experts_bytes;

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.visible = ask.cards[0].visible;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) req.vram_reserve_mib << 20;
    // every gguf tensor is copied to the card through cudaMalloc; the section's bytes are the dense tensors plus their
    // 4096-byte alignment padding, so this overcounts by the padding only.
    c.weights = h.gguf_bytes;
    c.kv_per_token = kv_bytes_per_token(g);
    c.kv = (uint64_t) context * c.kv_per_token + session_state_bytes(g);
    c.kv_full = c.kv;
    c.workspace = session_workspace_bytes(g, context);
    c.runtime = 0;
    c.vision = 0;
    c.experts = 0;
    c.experts_full = 0;
    c.expert_bytes = 0;

    p.host.experts = p.experts_total;   // off the card: read from the mapped pack and staged per MoE layer
    p.host.expert_bytes = 0;            // not pinned RAM: the pack's own mapping
    p.host.available = ask.host_available;

    const uint64_t need = c.weights + c.kv + c.workspace + c.reserve;
    if (need > c.free) {
        p.why = "nemotron_h: out of device memory: " + std::to_string((unsigned long long) (need >> 20)) + " MiB needed (dense " +
                std::to_string((unsigned long long) (c.weights >> 20)) + " + KV/state " +
                std::to_string((unsigned long long) (c.kv >> 20)) + " + scratch " +
                std::to_string((unsigned long long) (c.workspace >> 20)) + " + reserve " +
                std::to_string((unsigned long long) (c.reserve >> 20)) + "), " + std::to_string((unsigned long long) (c.free >> 20)) +
                " MiB free";
        return;
    }
    p.cards.push_back(c);
}

}  // namespace stralith::models::nemotron_h
