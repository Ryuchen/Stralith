// src/models/nemotron_h/session.hpp - the Nemotron-H session factory.
#pragma once

#include "stralith/model/adapter.hpp"
#include "models/nemotron_h/meta.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace stralith::models::nemotron_h {

class NemoModel;

/// One single-slot session over `model` with a cache for `context` positions; null with `err` when a buffer cannot be
/// allocated.  Owns its stream, caches and scratch.
std::unique_ptr<model::ModelSession> make_session(NemoModel& model, int64_t context, std::string& err);

/// The recurrent state one session holds on the card: the 23 Mamba2 layers' conv windows and SSM states (fp32).
uint64_t session_state_bytes(const Geometry& g) noexcept;
/// The per-session scratch the forward pass holds besides the KV cache and recurrent state, for `cap` positions:
/// activations, the MoE scratch and staged expert blobs, attention scratch and the router/group tables.
uint64_t session_workspace_bytes(const Geometry& g, int64_t cap) noexcept;
/// One more position's fp16 K/V for the attention layers (both K and V).
uint64_t kv_bytes_per_token(const Geometry& g) noexcept;

}  // namespace stralith::models::nemotron_h
