// src/models/nemotron_h/adapter.cpp - registers the nemotron_h architecture: validates and describes the pack from its
// `nemotron_h.*` metadata, and loads it into a NemoModel (dense BF16/F32 tensors on the card, NVFP4 experts in the mapped
// pack) whose single-slot session the shared engine drives for the CLI, --serve and the Python server.
#include "stralith/model/kv_formats.hpp"
#include "stralith/model/adapter.hpp"
#include "stralith/program/flag_rules.hpp"
#include "stralith/program/nemotron_forms.hpp"
#include "stralith/program/options.hpp"
#include "stralith/models/nemotron_h/adapter.hpp"

#include "models/nemotron_h/meta.hpp"
#include "models/nemotron_h/model.hpp"

#include <cstdlib>
#include <memory>
#include <optional>

namespace stralith::models::nemotron_h {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "nemotron_h"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemoModel>(); }

    // One sequence: the Mamba2 state and the attention K/V are per conversation and there is no batch window.
    int max_slots() const override { return 1; }

    // The whole --max-context of fp16 KV and Mamba2 state is allocated at start and held.
    model::KvFormats kv_formats() const override { return {{"fp16", false}}; }

    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { nemotron_h::plan_memory(ask, out); }

    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotron"}; }

    model::TokenNames token_names() const override { return program::nemotron_token_names(); }

    PreTokenizer pretokenizer() const override { return program::nemotron_pretokenizers().front(); }

    std::vector<PreTokenizer> pretokenizers() const override { return program::nemotron_pretokenizers(); }

    program::grammar::ToolForm tool_form() const override { return program::nemotron_tool_form(); }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "stralith generate")) return code;
        if (o.kv.empty()) o.kv = "fp16";
        if (o.vision) {
            stralith::log::error("stralith", "nemotron_h takes no images: the model has no vision projector");
            return 2;
        }
        // One slot: --max-running past 1 is refused (the generic slot resolution only runs for a multi-slot model, so
        // this has to look at the flag itself).
        if (o.batch > 1 || o.max_running > 1) {
            stralith::log::error("stralith", "nemotron_h serves one slot: --max-running %d is not supported",
                                 o.max_running > 1 ? o.max_running : o.batch);
            return 2;
        }
        // Generation-size flags, as qwen4exp's validate_generation_options: a non-positive context would silently size
        // the caches for the model's full 1,048,576 positions and a non-positive --max-new would generate nothing.
        // Only a CLI run buys its prompt and generation from the flags; a --serve start without --tokens takes
        // requests that bring their own and the server checks each against the context (context_overflow).
        if (o.max_context <= 0) {
            stralith::log::error("stralith generate", "--max-context must be positive");
            return 2;
        }
        if (o.max_new <= 0) {
            stralith::log::error("stralith generate", "--max-new must be positive");
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 8)) {
            stralith::log::error("stralith nemotron_h", "--spec %d: 0 (off) to 8", o.spec);
            return 2;
        }
        const bool serve_requests = o.serve && o.tokens.empty();
        if (!serve_requests) {
            if (o.max_new > o.max_context) {
                stralith::log::error("stralith generate", "--max-new %lld must not exceed --max-context %lld",
                                     (long long) o.max_new, (long long) o.max_context);
                return 2;
            }
            if (!o.tokens.empty() && o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
                stralith::log::error("stralith generate",
                                     "--tokens %zu + --max-new %lld exceeds --max-context %lld: the prompt and generation "
                                     "must fit the context",
                                     o.tokens.size(), (long long) o.max_new, (long long) o.max_context);
                return 2;
            }
        }
        if (o.kv_floor != 0) {
            stralith::log::info("stralith nemotron_h",
                                "--kv-pool: the fp16 KV of the whole --max-context is allocated at start and held, so any floor is met already");
        }
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace stralith::models::nemotron_h
