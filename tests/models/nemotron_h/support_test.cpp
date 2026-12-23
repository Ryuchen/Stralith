// tests/models/nemotron_h/support_test.cpp - the CPU-side facts Nemotron-H's engine path relies on, without a GPU:
//   * the shared NVFP4 grouped-expert path accepts the model's non-256 widths (hidden 2688 x ff 1856, and the tiny
//     fixture's 128 x 64) while the Q8_0/other formats keep the 256-value rule;
//   * the experts.layout blob bytes and native_expert_stride match the converter contract (5,612,688 B at the real
//     geometry, 9,360 B in the tiny fixture), and native_expert_gateless keeps the [up | down | tail] offsets;
//   * the `experts.layout` parser rejects duplicate, missing, out-of-order and otherwise malformed MoE layer lines;
//   * the adapter validates and describes the tiny pack's metadata.
#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/core/model_file.hpp"
#include "stralith/kernels/iq_kernels.hpp"
#include "stralith/models/nemotron_h/adapter.hpp"
#include "models/nemotron_h/pack.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using namespace stralith;
    using namespace stralith::kernels;
    using namespace stralith::models::nemotron_h;

    // ---- the n_embd % 256 guard: relaxed for NVFP4 widths, unchanged for the other native formats.
    check(native_expert_supported(40, 40, 2688, 1856), "NVFP4 grouped experts accept hidden 2688 x ff 1856");
    check(native_expert_supported(40, 40, 128, 64), "NVFP4 grouped experts accept the tiny 128 x 64 geometry");
    check(!native_expert_supported(40, 40, 2688, 1872), "NVFP4 rejects ff 1872 (not a whole 64-value block)");
    check(!native_expert_supported(8, 8, 2688, 1856), "Q8_0 experts still refuse hidden 2688 (the 256-value rule)");
    check(native_expert_supported(8, 8, 2560, 2048), "Q8_0 experts still accept 2560 x 2048");

    // ---- the real geometry's layout and blob stride (the converter contract's 5,612,688 B).
    {
        NativeExpertLayout L = native_expert_layout(40, 40, 2688, 1856);
        check(L.up_row == 1512 && L.d_row == 1044 && L.up_off == 1856ull * 1512 && L.down_off == 2ull * 1856ull * 1512,
              "real expert rows: up 1856 x 1512 B, down 2688 x 1044 B");
        native_expert_gateless(L, 1e6f);
        check(L.up_off == 0 && L.down_off == 1856ull * 1512 && L.bytes == 5612560,
              "gateless layout is [up | down | tail], 5,612,560 B on the card");
        check(native_expert_stride(40, L.bytes) == 5612688, "real expert stride is 5,612,688 B (144-aligned)");
        check(native_expert_scratch_bytes(L, 6) > 0, "the grouped scratch sizes for 6 entries");
    }
    // ---- the tiny fixture's layout and stride (9,360 B, the experts.layout contract).
    {
        NativeExpertLayout L = native_expert_layout(40, 40, 128, 64);
        native_expert_gateless(L, 1e6f);
        check(L.bytes == 9232, "tiny gateless expert layout is 9,232 B on the card");
        check(native_expert_stride(40, L.bytes) == 9360, "tiny expert stride is 9,360 B");
    }

    // ---- metadata: the adapter validates the tiny pack and describes its geometry.
    const std::string root = NEMOTRON_H_SRC_DIR;
    const std::string pack = root + "/logs/nemotron_h_tiny.basalt";
    if (!std::ifstream(pack, std::ios::binary)) {
        std::printf("SKIP the tiny pack %s is missing (run tools/convert/nemotron_h_tiny_pack.py)\n", pack.c_str());
        return 77;
    }
    core::ModelFile mf;
    std::string err;
    if (!mf.open(pack, err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        std::printf("FAIL open %s: %s\n", pack.c_str(), err.c_str());
        return 1;
    }
    try {
        const GgufFile g(pack);
        const std::unique_ptr<model::ModelAdapter> adapter = models::nemotron_h::make_adapter();
        const std::string verr = adapter->validate(g);
        check(verr.empty(), "adapter validates the tiny pack" + (verr.empty() ? std::string() : ": " + verr));
        const model::ModelDesc d = adapter->describe(g);
        check(d.arch == "nemotron_h" && d.n_layers == 5 && d.n_embd == 128 && d.n_vocab == 64, "describe: arch, 5 layers, hidden 128, vocab 64");
        check(d.n_expert == 4 && d.n_expert_used == 2 && d.n_ff_exp == 64 && d.n_expert_shared == 1, "describe: 4 experts top-2, ff 64, one shared");
        check(d.context_length == 256, "describe: context length 256");
        check(adapter->max_slots() == 1, "one slot");

        // ---- M2: the experts.layout parser refuses a duplicate, missing or out-of-order MoE layer (the loader used to
        // accept them, leaving a MoE layer with expert_group = -1 and an out-of-bounds expert_ptr).
        Geometry geo;
        std::string gerr;
        check(read_geometry(g, geo, gerr), "read the tiny pack's geometry" + (gerr.empty() ? std::string() : ": " + gerr));
        if (!gerr.empty()) throw std::runtime_error(gerr);
        const std::string hdr = "# experts nemotron_h v1: layer up_type down_type offset blob_bytes "
                                "(n_expert 4, total 74880); a blob is [up | down] then FP32 {s_up, s_up, s_down, 0}\n";
        const std::string good = hdr + "1 40 40 0 9360\n3 40 40 37440 9360\n";
        auto parse = [&](const std::string& text, std::vector<ExpertLayerRef>& ex, std::map<int, int>& map, std::string& e) {
            return parse_expert_layout(text, geo, "tiny", ex, map, e);
        };
        std::vector<ExpertLayerRef> ex;
        std::map<int, int> map;
        std::string pe;
        const bool good_ok = parse(good, ex, map, pe);
        check(good_ok, "valid experts.layout parses" + (pe.empty() ? std::string() : ": " + pe));
        check(ex.size() == 2 && map.size() == 2 && map[1] == 0 && map[3] == 1, "layout maps MoE layers 1 -> group 0 and 3 -> group 1");
        // Each malformed layout must be refused with an error naming the problem (call parse before formatting the
        // message: the argument evaluation order of `check(parse(...), "..." + pe)` is not specified).
        const auto rejected = [&](const std::string& text, const char* needle, const std::string& name) {
            pe.clear();
            const bool ok = parse(text, ex, map, pe);
            check(!ok && pe.find(needle) != std::string::npos, name + ": " + pe);
        };
        rejected(hdr + "1 40 40 0 9360\n1 40 40 37440 9360\n", "more than once", "duplicate MoE layer rejected");
        rejected(hdr + "1 40 40 0 9360\n", "missing layer 3", "missing MoE layer rejected");
        rejected("1 40 40 0 9360\n3 40 40 37440 9360\n", "header", "missing nemotron_h header rejected");
        rejected(hdr + "0 40 40 0 9360\n3 40 40 37440 9360\n", "not a MoE layer", "non-MoE layer rejected");
        rejected(hdr + "1 8 40 0 9360\n3 40 40 37440 9360\n", "type", "non-NVFP4 expert type rejected");
        rejected(hdr + "1 40 40 0 100\n3 40 40 37440 9360\n", "blob", "wrong expert blob size rejected");
        rejected(hdr + "1 40 40 9360 9360\n3 40 40 37440 9360\n", "offset", "wrong expert offset rejected");
        rejected(hdr + "3 40 40 0 9360\n1 40 40 37440 9360\n", "increasing", "out-of-order MoE layers rejected");
        rejected(hdr + "1 40 40 0 9360\n3 40 40 37440 9360\n3 40 40 56160 9360\n", "more than once",
                 "a third line repeating a MoE layer rejected");
    } catch (const std::exception& e) {
        check(false, std::string("GgufFile view: ") + e.what());
    }
    std::printf("%s: %d failures\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
