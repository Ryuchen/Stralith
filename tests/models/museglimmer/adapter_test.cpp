// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// STRALITH_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"

#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/core/model_file.hpp"
#include "stralith/program/grammar/reply_form.hpp"
#include "stralith/program/grammar/tool_form.hpp"
#include "stralith/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace stralith;
namespace mg = stralith::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    // current develop's GpuModes has no split_main_first; the split follows the usual shares cut (first light: single card).
    check(m.peer == 0 && m.split == 8 && m.tensor == 0, "a split over up to 8 cards");
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 4 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0,
          "fp16 by default, fp8, int8 or nvfp4 on --kv");
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(tf.call_head == " to=" && tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(a->reply_form().answer_header == " to=user<|message|>", "a JSON answer is held from the answer's message on");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec 16 without a drafter turns off");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    {
        program::CommonOptions o;   // first light: the engine does not read images; never let --vision start as text
        o.vision = true, o.vision_in_engine = true;
        check(a->finish_flags(o).value_or(0) == 2, "--vision is refused (text-only first-light build)");
        o.vision_in_engine = false;   // --vision-external
        check(a->finish_flags(o).value_or(0) == 2, "--vision-external is refused too");
        o.vision = false, o.images = {"picture.png"};
        check(a->finish_flags(o).value_or(0) == 2, "--image is refused too (text-only first-light build)");
    }
    const char* env = std::getenv("STRALITH_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            const bool full = d.n_vocab == 202048;
            check(d.arch == "museglimmer" && d.n_layers > 0 && d.n_embd > 0 && d.n_vocab > 0 &&
                      (!full || (d.n_layers == 52 && d.n_embd == 6656)),
                  "the pack's geometry (the release: 52 layers, 6656 wide, 202048 tokens)");
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
            // Prompt ids are range-checked in finish_flags against the pack's vocabulary, before any weight loads.
            o.tokens = {0, d.n_vocab - 1};
            check(!a->finish_flags(o).has_value(), "prompt ids 0 and n_vocab-1 are accepted");
            o.tokens = {1, d.n_vocab};
            check(a->finish_flags(o).value_or(0) == 2, "a prompt id == n_vocab is refused up front");
            o.tokens = {1, -1};
            check(a->finish_flags(o).value_or(0) == 2, "a negative prompt id is refused up front");
            o.tokens = {1, 2, 999};
            check((a->finish_flags(o).value_or(0) == 2) == (d.n_vocab <= 999), "999 is refused exactly when the vocabulary ends before it");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
