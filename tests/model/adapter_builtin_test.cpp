// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each, DeepSeek's
// load error and shipped profiles, and the flags each model reports as lossy. Linking the models needs the CUDA runtime,
// so this runs where that is installed; no GPU work. ctest passes the repo's data/profiles as the first argument.
#include "stralith/core/expert_cache.hpp"
#include "stralith/core/shipped_profiles.hpp"
#include "stralith/model/adapter.hpp"
#include "stralith/model/flag_table.hpp"
#include "stralith/model/flags.hpp"
#include "stralith/model/kv_formats.hpp"
#include "stralith/models/builtin.hpp"
#include "stralith/platform/file.hpp"
#include "stralith/program/options.hpp"
#include "stralith/program/grammar/grammar.hpp"
#include "stralith/program/grammar/schema.hpp"
#include "stralith/program/grammar/tool_form.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char** argv) {
    using namespace stralith;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // STRALITH_MODELS decides which adapters exist: each built model is registered once, each left out is refused by name
    size_t built = 0;
    const auto expect = [&](const char* arch, bool is_built) {
        built += is_built ? 1 : 0;
        check((model::find_adapter(arch) != nullptr) == is_built, is_built ? "a built model is registered" : "a model left out is not registered");
        if (!is_built) {
            const std::string why = model::unavailable_architecture(arch);
            check(why.find("left out") != std::string::npos && why.find("STRALITH_MODELS=") != std::string::npos &&
                      why.find(std::string("-DSTRALITH_MODELS=\"")) != std::string::npos && why.find(arch) != std::string::npos,
                  "a model left out is refused with the option that adds it");
        }
    };
#ifdef STRALITH_MODEL_QWEN4EXP
    expect("qwen4exp", true);
#else
    expect("qwen4exp", false);
#endif
#ifdef STRALITH_MODEL_NEMOTRON_H
    expect("nemotron_h", true);
#else
    expect("nemotron_h", false);
#endif
#ifdef STRALITH_MODEL_MUSEGLIMMER
    expect("museglimmer", true);
#else
    expect("museglimmer", false);
#endif
    check(model::adapter_names().size() == built, "registering twice keeps one adapter per name");
    // one flag as the command line gives it: the flag table reads it, then the routing reader or the model's own store takes it
    const auto take_flag = [](const model::ModelAdapter& a, std::vector<char*>& argv, int& i, program::CommonOptions& o) {
        int code = 0;
        model::FlagArgs args((int) argv.size(), argv.data(), i);
        const model::FlagRow* row = model::find_flag(argv[i], a.arch());
        model::FlagValue value;
        if (row == nullptr || !model::read_flag(*row, a.arch(), args, value, code)) return false;
        if (row->id == model::Flag::route_tail_skip || row->id == model::Flag::route_prior) model::read_route_flag(row->id, args, o.route, code);
        else if (!a.apply_flag(*row, value, args, o, code)) return false;
        return code == 0;
    };
    // the flags as the command line gives them, then the model's finish_flags
    const auto lossy_of = [&](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "stralith");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i)
            if (!take_flag(a, argv, i, *o)) return std::vector<program::CommonOptions::LossyFlag>{{"?", argv[i]}};
        (void) a.finish_flags(*o);
        return o->lossy;
    };
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        const auto o = q->make_options();
        o->spec_given = true;
        o->spec = 1;
        check(q->planned_spec(*o) == 0, "qwen4exp plans plain decode with --spec 1");
        o->spec = 2;
        check(q->planned_spec(*o) == 4, "qwen4exp plans two extra rows for prompt lookup");
        o->spec = 7;
        check(q->planned_spec(*o) == 8, "qwen4exp caps the lookup window at the verifier width");
        o->spec = 6;
        o->suffix_draft = 0;
        check(q->planned_spec(*o) == 6, "qwen4exp keeps --spec without prompt lookup");
        o->suffix_draft = 3;
        o->mtp_max_t = 4;
        check(q->planned_spec(*o) == 6, "qwen4exp keeps --spec with a separate MTP cap");

        check(lossy_of(*q, {}).empty(), "qwen4exp with no flag is not lossy");
        const auto one = lossy_of(*q, {"--route-tail-skip", "7"});
        check(one.size() == 1 && one[0].flag == "--route-tail-skip" &&
                  one[0].effect == "--route-tail-skip 7 drops low-ranked missed experts",
              "qwen4exp --route-tail-skip 7 is lossy, with its warning");
        const auto all = lossy_of(*q, {"--relaxed-drafting", "--route-prior", "1.5", "--route-tail-skip"});
        check(all.size() == 3 && all[0].flag == "--relaxed-drafting" && all[1].effect == "--route-prior 1.5 changes expert routing" &&
                  all[2].effect == "--route-tail-skip 9 drops low-ranked missed experts",
              "qwen4exp: every lossy flag, bare ones at their defaults, in the warning order");
    }
    // --kv: each model's list is declared in its adapter, default first, and the flag check, the plan answer and the settings
    // table's row in docs/configuration/index.md all read it
    struct KvExpect {
        const char* arch;
        std::vector<std::string> supported;
        std::vector<std::string> experimental;
    };
    const std::vector<KvExpect> kv_expect = {
        {"qwen4exp", {"fp16", "int8", "nvfp4", "k8v4", "k8v5"}, {"k8v5"}},
        {"nemotron_h", {"fp16"}, {}},
        {"museglimmer", {"fp16", "fp8", "int8", "nvfp4"}, {}},
    };
    const auto names_of = [](const model::KvFormats& f, bool experimental_only) {
        std::vector<std::string> out;
        for (const model::KvFormat& k : f)
            if (!experimental_only || k.experimental) out.push_back(k.name);
        return out;
    };
    std::map<std::string, std::vector<std::string>> kv_declared;   // arch -> supported, for the docs check
    std::map<std::string, std::vector<std::string>> kv_marked;
    for (const KvExpect& e : kv_expect) {
        const model::ModelAdapter* a = model::find_adapter(e.arch);
        if (a == nullptr) continue;
        const model::KvFormats f = a->kv_formats();
        const std::string who = std::string(e.arch) + " --kv";
        kv_declared[e.arch] = names_of(f, false);
        kv_marked[e.arch] = names_of(f, true);
        check(names_of(f, false) == e.supported && names_of(f, true) == e.experimental, (who + " list, order and experimental marks").c_str());
        if (e.supported.empty()) {
            check(model::kv_formats_json(f).empty(), (who + ": a model without it reports no kv object").c_str());
            continue;
        }
        std::string json = "{\"supported\":[", marks;
        for (size_t i = 0; i < e.supported.size(); ++i) json += (i ? ",\"" : "\"") + e.supported[i] + "\"";
        for (size_t i = 0; i < e.experimental.size(); ++i) marks += (i ? ",\"" : "\"") + e.experimental[i] + "\"";
        json += "],\"default\":\"" + e.supported[0] + "\",\"experimental\":[" + marks + "]}";
        check(model::kv_formats_json(f) == json, (who + " as the plan answer reports it").c_str());
        bool every_accepted = true;
        for (const std::string& v : e.supported) {
            const auto o = a->make_options();
            o->kv = v;
            every_accepted = every_accepted && !a->finish_flags(*o) && o->kv == v;
        }
        check(every_accepted, (who + ": every listed value passes").c_str());
        const auto none = a->make_options();
        check(!a->finish_flags(*none) && (none->kv.empty() || none->kv == e.supported[0]), (who + ": no value is the default").c_str());
        const auto bad = a->make_options();
        bad->kv = "int3";
        check(a->finish_flags(*bad).value_or(0) == 2, (who + ": a value outside the list is refused").c_str());
        std::string accepted = e.supported[0] + " (default)";
        for (size_t i = 1; i < e.supported.size(); ++i)
            accepted += ", " + e.supported[i] + (std::find(e.experimental.begin(), e.experimental.end(), e.supported[i]) != e.experimental.end() ? " (experimental)" : "");
        check(model::kv_refusal(f, "int3") == "--kv int3: invalid value; accepted: " + accepted, (who + ": the refusal names the accepted values").c_str());
    }
    // docs/configuration/index.md: the `kv` row's values and defaults, model by model, are the declared lists
    if (argc < 3) {
        check(false, "the docs check is given docs/configuration/index.md");
    } else {
        std::ifstream in(argv[2]);
        std::string line, row;
        while (std::getline(in, line))
            if (line.rfind("| `kv` |", 0) == 0) row = line;
        check(!row.empty(), "docs: the settings table has a `kv` row");
        std::vector<std::string> cells;
        for (size_t at = row.find('|'); at != std::string::npos;) {   // the first four cells: flag, scope, values, default
            const size_t next = row.find('|', at + 1);
            if (next == std::string::npos) break;
            cells.push_back(row.substr(at + 1, next - at - 1));
            at = next;
            if (cells.size() == 4) break;
        }
        // the docs' names for the models, and the adapter each one is
        const std::map<std::string, std::string> doc_arch = {
            {"Flash-Next", "qwen4exp"}, {"Qwen4-35B-A3B", "qwen4exp"}, {"Nemotron-H", "nemotron_h"},
            {"Muse Glimmer 1.5", "museglimmer"}};
        const auto trim = [](std::string t) {
            const size_t b = t.find_first_not_of(' '), e = t.find_last_not_of(' ');
            return b == std::string::npos ? std::string() : t.substr(b, e - b + 1);
        };
        const auto split = [&](const std::string& text, char sep) {
            std::vector<std::string> out;
            std::stringstream ss(text);
            for (std::string part; std::getline(ss, part, sep);) out.push_back(trim(part));
            return out;
        };
        const auto unquote = [&](std::string t) {
            t = trim(t);
            if (t.size() >= 2 && t.front() == '`' && t.back() == '`') t = t.substr(1, t.size() - 2);
            return t;
        };
        std::map<std::string, std::vector<std::string>> doc_supported, doc_marked;
        std::map<std::string, std::string> doc_default;
        bool shaped = cells.size() == 4;
        if (shaped) {
            for (const std::string& group : split(cells[2], ';')) {   // "Flash-Next and Qwen4-35B-A3B: `fp16`, `k8v5` (experimental)"
                const size_t colon = group.find(": ");
                if (colon == std::string::npos) { shaped = false; break; }
                std::vector<std::string> names;
                for (const std::string& n : split(group.substr(0, colon), ',')) {
                    size_t and_at;
                    std::string rest = n;
                    while ((and_at = rest.find(" and ")) != std::string::npos) {
                        names.push_back(rest.substr(0, and_at));
                        rest = rest.substr(and_at + 5);
                    }
                    names.push_back(rest);
                }
                std::vector<std::string> values, marked;
                for (const std::string& v : split(group.substr(colon + 2), ',')) {
                    const size_t mark = v.find(" (experimental)");
                    values.push_back(unquote(mark == std::string::npos ? v : v.substr(0, mark)));
                    if (mark != std::string::npos) marked.push_back(values.back());
                }
                for (const std::string& n : names) {
                    const auto at = doc_arch.find(n);
                    if (at == doc_arch.end()) { shaped = false; break; }
                    doc_supported[at->second] = values;
                    doc_marked[at->second] = marked;
                }
            }
            for (const std::string& d : split(cells[3], ',')) {   // "Flash-Next `fp16`, DeepSeek `fp8`"
                const size_t tick = d.find(" `");
                const auto at = tick == std::string::npos ? doc_arch.end() : doc_arch.find(d.substr(0, tick));
                if (at == doc_arch.end()) { shaped = false; break; }
                doc_default[at->second] = unquote(d.substr(tick + 1));
            }
            // a default is a model's, and the models sharing a list share its default
            for (const auto& [name, arch] : doc_arch)
                if (doc_default.count(arch) == 0 && doc_supported.count(arch) != 0) shaped = false;
        }
        check(shaped, "docs: the `kv` row reads as `Model: values` groups and `Model default` entries");
        for (const auto& [arch, supported] : kv_declared) {
            if (supported.empty()) {
                check(doc_supported.count(arch) == 0, (std::string("docs: ") + arch + " takes no --kv and the row names no values for it").c_str());
                continue;
            }
            const auto at = doc_supported.find(arch);
            check(at != doc_supported.end() && at->second == supported && doc_marked[arch] == kv_marked[arch] &&
                      doc_default[arch] == supported.front(),
                  (std::string("docs: the `kv` row matches ") + arch + "'s declared formats, marks and default").c_str());
        }
    }
    return failures ? 1 : 0;
}
