// tests/model/batch_rows_test.cpp - qwen4exp sizes its batch windows from the slots a start runs (--max-running)
// through model::batch_window_rows, so a start of fewer slots holds fewer rows and reserves less.
#include "stralith/model/batch_rows.hpp"
#include "stralith/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cstdio>
#include <cstdint>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using stralith::model::batch_window_rows;
    check(batch_window_rows(1, 8, 256) == 8 && batch_window_rows(8, 8, 256) == 64 && batch_window_rows(64, 8, 256) == 256,
          "the rule: slots x window, at most the cap");
    check(batch_window_rows(0, 8, 256) == 8, "no slots count as one");

    namespace q = stralith::kernels;
    bool same = true, grows = true;
    for (int n = 1; n <= 64; ++n) {
        const int rows = q::verify_window_rows(n, 0);
        same = same && rows == batch_window_rows(n, q::kVerifySegMaxT, q::kVerifyMaxT);
        grows = grows && (n == 1 || rows >= q::verify_window_rows(n - 1, 0));
    }
    check(same, "qwen4exp: rows from model::batch_window_rows");
    check(grows, "qwen4exp: rows never fall as --max-running rises");
    check(q::verify_window_rows(1, 0) == q::kVerifySegMaxT && q::verify_window_rows(64, 0) == q::kVerifyMaxT,
          "qwen4exp: one slot's window at 1, the cap at 64");
    check(q::verify_window_rows(1, 5) == 8 && q::verify_window_rows(0, 5) == 5, "qwen4exp: a solo verifier keeps --spec rows");

    if (failures) std::fprintf(stderr, "batch_rows_test: %d failed\n", failures);
    else std::puts("batch_rows_test: passed");
    return failures ? 1 : 0;
}
