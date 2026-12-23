// tests/models/nemotron_h/flags_test.cpp - the adapter's flag gate, without a GPU: the generation-size checks
// (--max-context / --max-new positive, CLI prompt + generation within the context, --serve requests bring their own),
// the single-slot and KV / vision refusals, and the fp16 KV default.
#include "stralith/models/nemotron_h/adapter.hpp"
#include "stralith/program/options.hpp"

#include <cstdio>
#include <memory>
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
    const std::unique_ptr<model::ModelAdapter> adapter_owned = models::nemotron_h::make_adapter();
    const model::ModelAdapter& adapter = *adapter_owned;

    // finish_flags on one fresh CommonOptions; the caller sets the fields it wants on the returned object first.
    const auto run = [&](program::CommonOptions& o) { return adapter.finish_flags(o); };
    const auto fresh = [&]() { return adapter.make_options(); };

    // ---- defaults: max_new 16, max_context 8192, no tokens; --kv is defaulted to fp16.
    {
        auto o = fresh();
        const auto code = run(*o);
        check(!code && o->kv == "fp16", "defaults pass and --kv defaults to fp16");
    }
    // ---- CLI with a prompt: prompt + max_new must fit the context.
    {
        auto o = fresh();
        o->tokens = {1, 2, 3, 4, 5};
        o->max_context = 64;
        o->max_new = 59;
        const auto ok = run(*o);
        check(!ok && o->kv == "fp16", "CLI: 5 prompt tokens + 59 new = 64 fits --max-context 64");
        auto over = fresh();
        over->tokens = {1, 2, 3, 4, 5};
        over->max_context = 64;
        over->max_new = 60;
        check(run(*over).value_or(0) == 2, "CLI: 5 prompt tokens + 60 new exceeds --max-context 64 (refused up front)");
        auto exact = fresh();
        exact->tokens = std::vector<int64_t>(64, 7);
        exact->max_context = 64;
        exact->max_new = 1;
        check(run(*exact).value_or(0) == 2, "CLI: a 64-token prompt + 1 new exceeds --max-context 64");
        auto full = fresh();
        full->tokens = std::vector<int64_t>(63, 7);
        full->max_context = 64;
        full->max_new = 1;
        check(!run(*full), "CLI: 63 prompt tokens + 1 new = 64 fits");
        auto new_over = fresh();
        new_over->tokens = {1};
        new_over->max_context = 8;
        new_over->max_new = 9;
        check(run(*new_over).value_or(0) == 2, "CLI: --max-new greater than --max-context refused");
    }
    // ---- non-positive sizes are refused (they used to size the full 1,048,576 context / generate nothing).
    for (const int64_t ctx : {int64_t{0}, int64_t{-1}, int64_t{-8192}}) {
        auto o = fresh();
        o->tokens = {1, 2};
        o->max_context = ctx;
        check(run(*o).value_or(0) == 2, "CLI: --max-context " + std::to_string(ctx) + " refused");
    }
    for (const int64_t n : {int64_t{0}, int64_t{-1}, int64_t{-16}}) {
        auto o = fresh();
        o->tokens = {1, 2};
        o->max_new = n;
        check(run(*o).value_or(0) == 2, "CLI: --max-new " + std::to_string(n) + " refused");
    }
    // ---- --serve without --tokens: requests bring their own tokens and max_new (the server checks each against the
    // context); the CLI generation-size fit is not applied.  The non-positive checks still are.
    {
        auto o = fresh();
        o->serve = true;
        o->max_context = 8;
        o->max_new = 16;   // the default, larger than the context: a request may ask for <= 8 - prompt
        check(!run(*o), "serve without --tokens: default --max-new 16 does not have to fit a tiny --max-context 8");
        auto zctx = fresh();
        zctx->serve = true;
        zctx->max_context = 0;
        check(run(*zctx).value_or(0) == 2, "serve: --max-context 0 refused");
        auto znew = fresh();
        znew->serve = true;
        znew->max_new = 0;
        check(run(*znew).value_or(0) == 2, "serve: --max-new 0 refused");
        auto stok = fresh();
        stok->serve = true;
        stok->tokens = {1, 2, 3, 4, 5};
        stok->max_context = 64;
        stok->max_new = 60;
        check(run(*stok).value_or(0) == 2, "serve with --tokens given: the CLI fit still applies");
    }
    // ---- a CLI start with no prompt passes finish_flags (adapter_generate reports the empty prompt), as long as the
    // sizes are positive.
    {
        auto o = fresh();
        check(!run(*o), "CLI with no --tokens passes the size gate (adapter_generate reports the empty prompt)");
    }
    // ---- the other refusals and accepted KV values.
    {
        auto o = fresh();
        o->kv = "fp16";
        check(!run(*o), "--kv fp16 accepted");
        for (const char* bad : {"int8", "nvfp4", "k8v4", "k8v5", "fp8", "int3"}) {
            auto b = fresh();
            b->kv = bad;
            check(run(*b).value_or(0) == 2, std::string("--kv ") + bad + " refused (fp16 only)");
        }
        auto v = fresh();
        v->vision = true;
        check(run(*v).value_or(0) == 2, "--vision refused (no vision projector)");
        auto r = fresh();
        r->max_running = 2;
        check(run(*r).value_or(0) == 2, "--max-running 2 refused (one slot)");
        auto one = fresh();
        one->max_running = 1;
        check(!run(*one), "--max-running 1 is the same as unset and accepted");
    }

    std::printf("%s: %d failures\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
