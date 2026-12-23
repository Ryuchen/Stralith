// src/models/registry_table.cpp - the list of every supported model: its name, architecture and shape fingerprint (see
// stralith/program/model_registry.hpp for what matches against it).
#include "stralith/models/builtin.hpp"
#include "stralith/program/model_registry.hpp"

#include <cstddef>

namespace stralith::models {

namespace {

using program::ModelShape;

// registry:begin
// One entry per supported model: the shape is the release's, as its adapter and loader check it.
const ModelShape kShapes[] = {
    {"Qwen4-35B-A3B", "qwen4exp", "qwen4exp", 40, 2048, 256, "", nullptr},
    {"Qwen3.8-Flash-Next", "qwen4exp", "qwen4exp", 48, 2560, 512, "", nullptr},
    {"Nemotron-Labs-Cascade-3-30B-A3B", "nemotron_h", "nemotron_h", 52, 2688, 128, "fp16", nullptr},
    {"Muse-Glimmer-1.5-30B", "museglimmer", "museglimmer", 52, 6656, 0, "", nullptr},
};
// registry:end

}  // namespace

void register_model_table() { program::register_model_shapes(kShapes, sizeof(kShapes) / sizeof(kShapes[0])); }

}  // namespace stralith::models
