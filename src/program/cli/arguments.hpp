#pragma once

#include <optional>
#include <string>

namespace stralith::program { struct CommonOptions; }
namespace stralith::model { class ModelAdapter; }

namespace stralith::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace stralith::program::cli
