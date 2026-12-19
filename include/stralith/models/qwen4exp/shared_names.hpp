// include/stralith/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace stralith::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace stralith::program

namespace stralith::models::qwen4exp {
using namespace stralith::program;
namespace cli { using namespace stralith::program::cli; }
namespace serve { using namespace stralith::program::serve; }
namespace tokenizer { using namespace stralith::program::tokenizer; }
}  // namespace stralith::models::qwen4exp
