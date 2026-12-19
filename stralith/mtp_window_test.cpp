// Build with the project include directory. No GPU is needed for the decision rule.
#include "../src/models/qwen4exp/serve/mtp_window.hpp"
#include <cassert>
#include <limits>

int main() {
    using stralith::models::qwen4exp::serve::verify_tail;
    const float strong[] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const float weak[] = {0.55f, 0.15f};
    const float marginal[] = {0.92f, 0.55f};
    const float bad[] = {std::numeric_limits<float>::quiet_NaN()};
    assert(!verify_tail(nullptr, 0));
    assert(verify_tail(strong, 7));
    assert(!verify_tail(weak, 2));
    assert(verify_tail(marginal, 2));
    assert(!verify_tail(bad, 1));
}
