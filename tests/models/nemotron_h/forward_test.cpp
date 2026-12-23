// tests/models/nemotron_h/forward_test.cpp - the whole Nemotron-H session on the tiny synthetic pack against the NumPy
// oracle (`logs/tiny-nemotron-hf/oracle_nvfp4.json`: NVFP4 experts rounded exactly as the converter rounds them).
//
//   * every position's logits are compared with the oracle's (the engine's KV is fp16, the oracle's is fp32, so the
//     comparison is a tolerance plus cosine; the greedy continuation must match exactly);
//   * the prompt read is done two ways in one session: one decode window per token, and prefill_chunk + the last
//     prompt token as a decode window; both must produce the same logits at the last prompt position and continue the
//     same greedy tokens (this also exercises the pos == 0 reset between the two conversations).
//
// Usage: nemotron_h_forward_test [PACK] [ORACLE]   (default: the repo's logs/ artifacts)
#include "stralith/artifact/gguf_reader.hpp"
#include "stralith/core/model_file.hpp"
#include "stralith/model/adapter.hpp"
#include "stralith/model/kv_formats.hpp"
#include "stralith/models/nemotron_h/adapter.hpp"

#include "stralith/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

bool exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return (bool) f;
}

const stralith::core::Json* item(const stralith::core::Json& a, size_t i) {
    return i < a.items.size() ? &a.items[i] : nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace stralith;
    const std::string root = NEMOTRON_H_SRC_DIR;
    std::string pack = argc > 1 ? argv[1] : root + "/logs/nemotron_h_tiny.basalt";
    // The pack is generated, not tracked: build it from the tiny fixture when it is missing (a checkout that has no
    // logs/ artifacts skips the test when neither Python nor the fixture is available).
    if (argc <= 1 && !exists(pack)) {
        const std::string script = root + "/tools/convert/nemotron_h_tiny_pack.py";
#ifdef _WIN32
        const char* sink = "NUL";
#else
        const char* sink = "/dev/null";
#endif
        for (const char* py : {"python3", "python", ".venv/bin/python", ".venv/Scripts/python.exe"}) {
            const std::string cmd = std::string(py) + " \"" + script + "\" \"" + pack + "\" > " + sink + " 2>&1";
            if (std::system(cmd.c_str()) == 0 && exists(pack)) break;
        }
    }
    if (!exists(pack)) {
        std::printf("SKIP the tiny pack %s is missing and could not be generated\n", pack.c_str());
        return 77;
    }
    std::string oracle_path = argc > 2 ? argv[2] : root + "/logs/tiny-nemotron-hf/oracle_nvfp4.json";
    if (argc <= 2 && !exists(oracle_path)) oracle_path = root + "/tests/models/nemotron_h/reference/tiny_oracle_nvfp4.json";
    if (!exists(oracle_path)) {
        std::printf("SKIP the tiny oracle %s is missing\n", oracle_path.c_str());
        return 77;
    }

    std::string oracle_text;
    if (!read_file(oracle_path, oracle_text)) {
        std::printf("FAIL cannot read oracle %s\n", oracle_path.c_str());
        return 1;
    }
    core::Json oracle;
    std::string jerr;
    if (!core::parse_json(oracle_text.data(), oracle_text.size(), oracle, jerr)) {
        std::printf("FAIL oracle JSON: %s\n", jerr.c_str());
        return 1;
    }
    const core::Json* logits_j = oracle.get("logits");
    const core::Json* full_j = oracle.get("full_ids");
    const core::Json* prompt_j = oracle.get("prompt_ids");
    const core::Json* gen_j = oracle.get("generated_ids");
    if (!logits_j || !logits_j->is_array() || !full_j || !full_j->is_array() || !prompt_j || !prompt_j->is_array() || !gen_j ||
        !gen_j->is_array()) {
        std::printf("FAIL oracle is missing logits / full_ids / prompt_ids / generated_ids\n");
        return 1;
    }
    const int n_pos = (int) logits_j->items.size();
    const int n_prompt = (int) prompt_j->items.size();
    const int n_gen = (int) gen_j->items.size();
    std::vector<int32_t> full, prompt, gen;
    for (int i = 0; i < n_pos && i < (int) full_j->items.size(); ++i) full.push_back((int32_t) full_j->items[(size_t) i].i64());
    for (int i = 0; i < n_prompt; ++i) prompt.push_back((int32_t) prompt_j->items[(size_t) i].i64());
    for (int i = 0; i < n_gen; ++i) gen.push_back((int32_t) gen_j->items[(size_t) i].i64());
    const int n_vocab = (int) logits_j->items[0].items.size();
    check((int) full.size() == n_pos && (int) prompt.size() + n_gen == n_pos, "oracle holds prompt + generated = positions");
    check(n_vocab == 64, "oracle vocabulary is 64");

    const std::unique_ptr<model::ModelAdapter> adapter_owned = models::nemotron_h::make_adapter();
    const model::ModelAdapter* adapter = adapter_owned.get();
    check(adapter != nullptr, "the nemotron_h adapter is built");
    if (adapter == nullptr) return 1;
    check(std::string(adapter->arch()) == "nemotron_h", "adapter arch is nemotron_h");
    check(adapter->max_slots() == 1, "one slot");
    const model::KvFormats kv = adapter->kv_formats();
    check(kv.size() == 1 && std::string(kv[0].name) == "fp16", "only fp16 KV");

    core::ModelFile mf;
    std::string err;
    check(mf.open(pack, err) && mf.load_meta(err) && mf.register_gguf_view(err), "open the tiny pack: " + err);
    try {
        const GgufFile g(pack);
        const std::string verr = adapter->validate(g);
        check(verr.empty(), "adapter validates the tiny pack" + (verr.empty() ? std::string() : ": " + verr));
        const model::ModelDesc d = adapter->describe(g);
        check(d.n_layers == 5 && d.n_embd == 128 && d.n_vocab == 64 && d.n_expert == 4 && d.n_expert_used == 2 && d.n_ff_exp == 64,
              "describe: 5 layers, hidden 128, vocab 64, 4 experts top-2, ff 64");
    } catch (const std::exception& e) {
        check(false, std::string("GgufFile view: ") + e.what());
    }

    model::LoadRequest lreq;
    lreq.paths = {pack};
    lreq.max_context = 64;
    lreq.sessions = 1;
    model::Started started;
    const model::Result sr = adapter->start(lreq, started);
    check(sr.ok() && started.model && started.sessions.size() == 1, "start: " + sr.message);
    if (!sr.ok() || started.sessions.empty()) return 1;
    check(started.model->context() == 64, "context is the requested 64");
    model::ModelSession* sess = started.sessions.front().get();

    // ---- H1: an out-of-vocabulary or negative token id is refused by the session before the embedding gather (it must
    // not read past the table: the old path faulted with an illegal memory access).  The refused calls leave the
    // session usable.
    {
        auto refuses = [](const model::Result& r) {
            return r.status == model::Status::Refused && r.message.find("outside the vocabulary") != std::string::npos;
        };
        int32_t bad = 9999, nxt = -1;
        model::DecodeRequest dr;
        dr.tokens = &bad;
        dr.n_tokens = 1;
        dr.pos = 0;
        dr.next_token = &nxt;
        model::Result r = sess->decode_window(dr);
        check(refuses(r), "decode_window refuses token id 9999: " + r.message);
        bad = -1;
        r = sess->decode_window(dr);
        check(refuses(r), "decode_window refuses token id -1: " + r.message);
        std::vector<int32_t> prompt_bad = {prompt[0], 9999, prompt[1]};
        model::PrefillRequest pr;
        pr.tokens = prompt_bad.data();
        pr.n_tokens = (int) prompt_bad.size();
        pr.pos = 0;
        r = sess->prefill_chunk(pr);
        check(refuses(r), "prefill_chunk refuses a prompt holding token id 9999: " + r.message);
        prompt_bad[1] = -1;
        r = sess->prefill_chunk(pr);
        check(refuses(r), "prefill_chunk refuses a prompt holding token id -1: " + r.message);
        // The refused calls changed nothing: a valid position-0 decode gives the oracle's first pick.
        int32_t first = full[0], next0 = -1;
        model::DecodeRequest ok;
        ok.tokens = &first;
        ok.n_tokens = 1;
        ok.pos = 0;
        ok.next_token = &next0;
        r = sess->decode_window(ok);
        const int want = (int) oracle.get("positions")->items[0].get("argmax")->i64();
        check(r.ok() && next0 == want, "a valid position-0 decode after the refused requests still picks " + std::to_string(want));
    }

    // ---- pass 1: one decode window per token over full_ids, logits and greedy picks compared at every position.
    auto run_decode = [&](const std::vector<int32_t>& ids, int from, int to, std::vector<std::vector<float>>& got_logits,
                          std::vector<int32_t>& got_picks, std::string& e) -> bool {
        got_logits.assign((size_t) (to - from), std::vector<float>((size_t) n_vocab, 0.f));
        got_picks.assign((size_t) (to - from), -1);
        for (int t = from; t < to; ++t) {
            model::DecodeRequest dr;
            dr.tokens = &ids[(size_t) t];
            dr.n_tokens = 1;
            dr.pos = t;
            dr.next_token = &got_picks[(size_t) (t - from)];
            dr.logits = got_logits[(size_t) (t - from)].data();
            const model::Result r = sess->decode_window(dr);
            if (!r.ok()) {
                e = r.message;
                return false;
            }
        }
        return true;
    };

    std::vector<std::vector<float>> logits1;
    std::vector<int32_t> picks1;
    if (!run_decode(full, 0, n_pos - 1, logits1, picks1, err)) {
        check(false, "decode pass: " + err);
        return 1;
    }
    double max_abs = 0.0, sum_abs = 0.0, min_cos = 1.0;
    int worst_t = 0, n_vals = 0;
    for (int t = 0; t < n_pos - 1; ++t) {
        const core::Json& row = logits_j->items[(size_t) t];
        std::vector<double> ref((size_t) n_vocab), got((size_t) n_vocab);
        for (int v = 0; v < n_vocab; ++v) {
            ref[(size_t) v] = row.items[(size_t) v].num();
            got[(size_t) v] = logits1[(size_t) t][(size_t) v];
        }
        double dot = 0, nr = 0, ng = 0;
        for (int v = 0; v < n_vocab; ++v) {
            const double diff = std::fabs(ref[(size_t) v] - got[(size_t) v]);
            if (diff > max_abs) {
                max_abs = diff;
                worst_t = t;
            }
            sum_abs += diff;
            ++n_vals;
            dot += ref[(size_t) v] * got[(size_t) v];
            nr += ref[(size_t) v] * ref[(size_t) v];
            ng += got[(size_t) v] * got[(size_t) v];
        }
        const double cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-30);
        min_cos = std::min(min_cos, cos);
        double row_max = 0, row_sum = 0;
        for (int v = 0; v < n_vocab; ++v) {
            const double d = std::fabs(ref[(size_t) v] - got[(size_t) v]);
            row_max = std::max(row_max, d);
            row_sum += d;
        }
        std::printf("  pos %2d: max_abs=%.5f mean_abs=%.5f cos=%.8f\n", t, row_max, row_sum / n_vocab, cos);
    }
    const double mean_abs = sum_abs / std::max(1, n_vals);
    std::printf("logits vs oracle: max_abs=%.5f at pos %d, mean_abs=%.6f, min_cos=%.8f\n", max_abs, worst_t, mean_abs, min_cos);
    // The engine's KV cache is fp16 (the model's contract) while the NumPy oracle keeps fp32 K/V: the fp16 rounding of
    // V (and of K's dot products) is the floor of this comparison.  Cosine stays above 0.9999 and the greedy token is
    // identical at every position; the absolute bounds allow for fp16 KV rounding, expert ReLU^2 tanh approximation and
    // summation-order differences.
    check(max_abs < 0.15, "logits within 0.15 of the fp32-KV oracle at every position");
    check(mean_abs < 0.03, "mean absolute logit error below 0.03");
    check(min_cos > 0.9995, "cosine similarity above 0.9995 at every position");

    int greedy_ok = 0;
    for (int t = 0; t < n_pos - 1; ++t) {
        const int ref_argmax = (int) oracle.get("positions")->items[(size_t) t].get("argmax")->i64();
        if (picks1[(size_t) t] == ref_argmax) ++greedy_ok;
        else std::printf("  greedy mismatch at pos %d: got %d, oracle %d\n", t, picks1[(size_t) t], ref_argmax);
    }
    check(greedy_ok == n_pos - 1, "greedy pick matches the oracle's argmax at all " + std::to_string(n_pos - 1) + " positions");

    // ---- pass 2: the prompt through prefill_chunk, the last prompt token as a decode window (the CLI/server path), then
    // the generated tokens; the session resets at pos 0.  Also compare with the reference's generated continuation.
    {
        model::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = n_prompt - 1;
        pr.pos = 0;
        pr.total_tokens = n_prompt;
        const model::Result r = sess->prefill_chunk(pr);
        check(r.ok(), "prefill_chunk of the prompt head: " + r.message);
    }
    std::vector<int32_t> seq = prompt;
    int32_t next = -1;
    std::vector<float> row((size_t) n_vocab, 0.f);
    std::vector<int32_t> gen_got;
    {
        model::DecodeRequest dr;
        dr.tokens = &seq.back();
        dr.n_tokens = 1;
        dr.pos = (int64_t) prompt.size() - 1;
        dr.next_token = &next;
        dr.logits = row.data();
        const model::Result r = sess->decode_window(dr);
        check(r.ok(), "decode of the last prompt token: " + r.message);
    }
    std::vector<float> row_ref((size_t) n_vocab);
    for (int v = 0; v < n_vocab; ++v)
        row_ref[(size_t) v] = (float) logits_j->items[(size_t) (n_prompt - 1)].items[(size_t) v].num();
    double d_last = 0;
    for (int v = 0; v < n_vocab; ++v) d_last = std::max(d_last, (double) std::fabs(row[(size_t) v] - row_ref[(size_t) v]));
    std::printf("prefill path: last prompt logits max_abs vs oracle %.5f, vs decode-pass row %.6f\n", d_last,
                [&] {
                    double d = 0;
                    for (int v = 0; v < n_vocab; ++v)
                        d = std::max(d, (double) std::fabs(row[(size_t) v] - logits1[(size_t) (n_prompt - 1)][(size_t) v]));
                    return d;
                }());
    check(next == gen[0], "prefill path: first generated token is " + std::to_string(gen[0]));
    gen_got.push_back(next);
    for (int i = 1; i < n_gen; ++i) {
        seq.push_back(next);
        model::DecodeRequest dr;
        dr.tokens = &seq.back();
        dr.n_tokens = 1;
        dr.pos = (int64_t) prompt.size() - 1 + i;
        dr.next_token = &next;
        const model::Result r = sess->decode_window(dr);
        if (!r.ok()) {
            check(false, "decode continuation: " + r.message);
            break;
        }
        gen_got.push_back(next);
    }
    check(gen_got == gen, "prefill path: the 10 greedy continuation tokens match the oracle exactly");

    // The two paths agree at the last prompt position (same kernel order, so the same bits).
    double d_paths = 0;
    if ((int) logits1.size() >= n_prompt) {
        for (int v = 0; v < n_vocab; ++v)
            d_paths = std::max(d_paths, (double) std::fabs(row[(size_t) v] - logits1[(size_t) (n_prompt - 1)][(size_t) v]));
    }
    check(d_paths == 0.0, "prefill and decode-of-prompt paths give bitwise identical logits");

    // copy_logits reads the last window's row: the continuation's last decode was at position n_pos - 2.
    {
        std::vector<float> back((size_t) n_vocab, 0.f);
        const model::Result r = sess->copy_logits(0, back.data());
        double d = 0;
        const int last = n_pos - 2;
        if (r.ok())
            for (int v = 0; v < n_vocab; ++v)
                d = std::max(d, (double) std::fabs(back[(size_t) v] - logits_j->items[(size_t) last].items[(size_t) v].num()));
        check(r.ok(), "copy_logits: " + r.message);
        check(d < 0.15, "copy_logits returns the last window's logits (max_abs vs oracle " + std::to_string(d) + ")");
    }
    // A position past the context is refused.
    {
        int32_t tok = full[0];
        int32_t nxt = -1;
        model::DecodeRequest dr;
        dr.tokens = &tok;
        dr.n_tokens = 1;
        dr.pos = 64;
        dr.next_token = &nxt;
        const model::Result r = sess->decode_window(dr);
        check(r.status == model::Status::Refused, "a position past --max-context is refused");
    }

    std::printf("%s: %d failures\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
