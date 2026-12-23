// Muse Glimmer adapter: registers the architecture, validates and describes the file from its `museglimmer.*` metadata, and
// loads the pack into a MuseGlimmerModel.
#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/core/model_file.hpp"
#include "stralith/log.hpp"
#include "stralith/model/flags.hpp"
#include "stralith/models/museglimmer/kernels.hpp"
#include "stralith/program/museglimmer_forms.hpp"
#include "stralith/program/options.hpp"
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"

namespace stralith::models::museglimmer {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGlimmerModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { museglimmer::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    // A call is a message to the tool: <|start|>assistant to=NAME<|message|>, then the <atem:...> call block; the forms and
    // the pre-tokenizer live in program/museglimmer_forms.hpp (shared with the serve dialect tests).
    program::grammar::ToolForm tool_form() const override { return program::museglimmer_tool_form(); }
    program::grammar::ReplyForm reply_form() const override { return program::museglimmer_reply_form(); }
    PreTokenizer pretokenizer() const override { return program::museglimmer_pretokenizers()[0]; }
    std::vector<PreTokenizer> pretokenizers() const override { return program::museglimmer_pretokenizers(); }
    // gpu-mode split over up to 8 cards (split.hpp); no peer: a dense model has no experts to lend.
    // (Current develop's GpuModes has no split_main_first; the split follows the usual shares cut.)
    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0, false}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // --kv: the attention caches
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}}; }
    // the pack's DFlash 2 drafter runs in windows of its block (16) unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 && draft_block(o.model) ? o.spec : 0;
        return draft_block(o.model);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "stralith museglimmer")) return code;
        if (o.vision || !o.images.empty()) {
            // Vision is not built in this first-light port: refuse --vision, --vision-external and --image up front
            // instead of letting the start become a text-only run that fails every image request late in the session.
            stralith::log::error("stralith museglimmer", "text-only first-light build: --vision, --vision-external and --image are not supported");
            return 2;
        }
        // The prompt ids are checked here, against the pack's vocabulary, before the weights are loaded: an id past the
        // embedding would otherwise read past the table on the card (kernels/glue.cu embed_kernel).
        const int64_t n_vocab = meta_n_vocab(o.model);
        if (n_vocab > 0) {
            for (size_t i = 0; i < o.tokens.size(); ++i) {
                const int64_t id = o.tokens[i];
                if (id < 0 || id >= n_vocab) {
                    stralith::log::error("stralith museglimmer",
                                         "--tokens: token %zu is %lld, outside the vocabulary 0..%lld",
                                         i + 1, (long long) id, (long long) (n_vocab - 1));
                    return 2;
                }
            }
        }
        const int block = draft_block(o.model);
        if (o.spec_given && (o.spec < 0 || o.spec > kRows)) {
            stralith::log::error("stralith museglimmer", "--spec %d: 0 (off) to %d", o.spec, kRows);
            return 2;
        }
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            stralith::log::warn("stralith museglimmer", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // <|eot|> ends a reply and <|end_of_text|> the text; <|eom|> only ends one message of a reply (its reasoning to
    // "self", an update to "commentary"), which goes on with the next <|start|>assistant. <|start|> opens a message, the
    // role word after it; <|patch|> holds a picture's rows.
    model::TokenNames token_names() const override {
        return program::museglimmer_token_names();
    }

private:
    static constexpr int kMaxSlots = 64;
    // the pack's vocabulary size (`tokenizer.ggml.tokens`), 0 when the path has no readable meta
    static int64_t meta_n_vocab(const std::string& path) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err, true) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* t = kv ? kv->get("tokenizer.ggml.tokens") : nullptr;
        return t ? (int64_t) t->count : 0;
    }
    // the drafter's block (its widest window) when the pack holds one, else 0
    static int draft_block(const std::string& path) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* n = kv ? kv->get("museglimmer.dflash.block_size") : nullptr;
        return n ? std::min(kRows, (int) n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace stralith::models::museglimmer
