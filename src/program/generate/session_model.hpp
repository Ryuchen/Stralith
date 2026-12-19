#pragma once

#include "stralith/core/model_file.hpp"
#include "stralith/model/adapter.hpp"
#include "stralith/program/options.hpp"

namespace stralith::program::generate {

/// The request a session model's start is handed for the flags `o` (its paths are o.native_shards): false with `err`
/// when a profile the engine ships for this pack is missing.
bool load_request(const stralith::program::CommonOptions& o, const stralith::core::ModelFile& model_file,
                  const stralith::model::ModelAdapter& adapter, stralith::model::LoadRequest& lreq, std::string& err);

/// --gpu-plan's "memory" value: the start's dry run on the cards in o.gpus (each read for its free memory here).
std::string memory_plan_json(stralith::program::CommonOptions& o, const stralith::model::ModelAdapter& adapter);

/// A model served through its sessions, to its exit code.
int run_session_model(stralith::program::CommonOptions& o, const stralith::model::ModelAdapter& adapter);

}  // namespace stralith::program::generate
