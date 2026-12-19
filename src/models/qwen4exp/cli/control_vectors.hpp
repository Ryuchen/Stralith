// Load the control-vector files selected by the CLI.
#pragma once

#include "stralith/models/qwen4exp/shared_names.hpp"
#include <string>

namespace stralith::core {
struct ModelGeometry;
}

namespace stralith::models::qwen4exp {
struct Options;
}

namespace stralith::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const stralith::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace stralith::models::qwen4exp::cli
