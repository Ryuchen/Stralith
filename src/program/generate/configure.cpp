#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "stralith/log.hpp"
#include "stralith/model/adapter.hpp"
#include "stralith/models/builtin.hpp"
#include "stralith/program/gpu_select.hpp"
#include "stralith/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace stralith::program::generate {

namespace cli = stralith::program::cli;

int run(int argc, char** argv) {
    stralith::models::register_builtin_models();
    std::unique_ptr<stralith::program::CommonOptions> options;
    const stralith::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    stralith::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<stralith::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        stralith::log::error("stralith generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
