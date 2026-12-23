// tests/program/model_registry_test.cpp - the model registry: every table entry is found by its shape and no other, an unknown shape is
// "Unknown", and the quant rules read the experts' and the dense weights' formats. CPU only.
//   model_registry_test            the built-in cases
//   model_registry_test PACK...    prints "<file>: <model> <quant>" for each pack (tools/test_model_registry.py compares with the real packs)
#include "stralith/core/model_file.hpp"
#include "stralith/models/builtin.hpp"
#include "stralith/program/model_registry.hpp"

#include <cstdio>
#include <string>

using namespace stralith::program;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("model_registry %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

stralith::core::Json parse(const std::string& text) {
    stralith::core::Json j;
    std::string err;
    if (!stralith::core::parse_json(text.data(), text.size(), j, err)) std::printf("bad json in the test: %s\n", err.c_str());
    return j;
}

// A meta section with this architecture, key prefix and shape (experts < 0: no expert_count key), these tensors ({"type", bytes})
// and this pack name (empty: no name key).
std::string meta_text(const std::string& arch, const std::string& prefix, int layers, int width, int experts, const std::string& tensors = "{}",
                      const std::string& name = "") {
    std::string kv = "{\"general.architecture\":\"" + arch + "\",\"" + prefix + ".block_count\":" + std::to_string(layers) + ",\"" + prefix +
                     ".embedding_length\":" + std::to_string(width);
    if (experts >= 0) kv += ",\"" + prefix + ".expert_count\":" + std::to_string(experts);
    std::string out = "{\"gguf_kv\":" + kv + "}";
    if (!name.empty()) out += ",\"name\":\"" + name + "\"";
    return out + ",\"tensors\":" + tensors + "}";
}
PackIdentity identify(const std::string& arch, const std::string& prefix, int layers, int width, int experts, const std::string& layout = "",
                      const std::string& tensors = "{}", const std::string& name = "") {
    return identify_pack_meta(parse(meta_text(arch, prefix, layers, width, experts, tensors, name)), layout);
}
const std::string kNvfp4Layout = "# experts v6: layer gu_type d_type offset blob_bytes\n0 40 40 0 100\n1 40 40 100 100\n";
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        stralith::models::register_model_table();
        for (int i = 1; i < argc; ++i) {
            stralith::core::ModelFile f;
            std::string err;
            if (!f.open(argv[i], err) || !f.load_meta(err)) {
                std::printf("%s: %s\n", argv[i], err.c_str());
                return 1;
            }
            const PackIdentity id = identify_pack(f);
            std::printf("%s: %s %s\n", argv[i], id.model.c_str(), id.quant.c_str());
        }
        return 0;
    }

    // the shape of each model, by name
    struct Shape { const char* model; const char* arch; const char* prefix; int layers, width, experts; const char* kv; };
    const Shape shapes[] = {
        {"Qwen4-35B-A3B", "qwen4exp", "qwen4exp", 40, 2048, 256, ""},      {"Qwen3.8-Flash-Next", "qwen4exp", "qwen4exp", 48, 2560, 512, ""},
        {"Nemotron-Labs-Cascade-3-30B-A3B", "nemotron_h", "nemotron_h", 52, 2688, 128, "fp16"},
        {"Muse-Glimmer-1.5-30B", "museglimmer", "museglimmer", 52, 6656, 0, ""},
    };
    stralith::models::register_model_table();
    size_t n = 0;
    const ModelShape* table = model_shapes(n);
    check(n == sizeof(shapes) / sizeof(shapes[0]), "one test shape per table entry", std::to_string(n));
    for (size_t i = 0; i < n; ++i) {
        const Shape& s = shapes[i];
        const PackIdentity id = identify(s.arch, s.prefix, s.layers, s.width, s.experts);
        check(id.known && id.model == s.model && id.model == table[i].model && id.community_kv == s.kv, std::string("identifies ") + s.model, id.model);
    }

    // no guessing: a shape no entry has, an architecture without one, and a pack without metadata
    check(!identify("qwen4exp", "qwen4exp", 40, 2048, 512).known, "Qwen4 shape with another expert count is Unknown");
    check(identify("qwen4exp", "qwen4exp", 41, 2048, 256).model == "Unknown", "Qwen4 with another layer count is Unknown");
    check(identify("nonesuch", "nonesuch", 1, 1, 1).model == "Unknown" && identify_pack_meta(parse("{}"), "").model == "Unknown", "unknown architecture and empty meta");
    check(identify("qwen4exp", "qwen4exp", 41, 2048, 256).quant == "Unknown", "no format recorded is Unknown");

    // the quant: experts first, from the gate/up type holding the majority of the bytes
    const std::string dense_q6 = "{\"a.weight\":{\"type\":\"Q6_K\",\"bytes\":900},\"b\":{\"type\":\"F32\",\"bytes\":9000},\"c\":{\"type\":\"BF16\",\"bytes\":5000}}";
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, kNvfp4Layout, dense_q6).quant == "NVFP4", "NVFP4 experts with Q6_K dense are NVFP4");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "# experts v6\n0 8 8 0 100\n1 8 8 100 100\n", dense_q6).quant == "Q8_0", "Q8_0 experts are Q8_0");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "0 165 165 0 5\n").quant == "EXL3-2.5", "EXL3 carries its bits");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "0 999 999 0 5\n", dense_q6).quant == "Unknown", "an unreadable experts type is Unknown, not the dense format");
    // a UD pack quantizes its blocks by difficulty: several gate/up types share the experts and no one type names it,
    // so its quant is the UD tag in its name (the three Qwen3.8-FN UD packs and the GLM UD pack)
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 5174400\n1 16 42 5174400 5174401\n", "{}", "Qwen3.8-Flash-Next UD-IQ2_XS").quant == "IQ2_XS",
          "a UD pack takes its quant from the UD tag in its name");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 18 20 0 45696000\n1 22 20 45696000 45337600\n2 23 20 91033600 2662400\n", "{}", "Qwen3.8-Flash-Next UD-IQ3_XXS").quant == "IQ3_XXS",
          "the UD tag names a mix no block type holds a majority of");
    // a mix whose name carries no UD tag falls back to the majority type; a mix with no majority stays unnamed
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 18 20 0 45696000\n1 22 20 45696000 45337600\n2 23 20 91033600 2662400\n", "{}", "Some Pack").quant == "Unknown",
          "a UD mix with no UD tag and no majority is Unknown");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 5174400\n1 22 20 5174400 5174401\n").quant == "IQ2_S", "a bare majority names the pack");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 23 20 0 5174400\n1 22 42 5174400 5174400\n").quant == "Unknown", "an exact tie has no majority");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 0\n1 23 20 0 0\n").quant == "Unknown", "zero-byte rows still vote");
    // no experts: the dense weights' format, the quantized type with the most bytes
    check(std::string(kUnknownLabel) == "Unknown", "the unknown label is capitalised");
    return failures != 0;
}
