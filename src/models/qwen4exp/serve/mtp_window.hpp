#pragma once
#include "stralith/core/draft_cum.hpp"

namespace stralith::models::qwen4exp::serve {

// Local 5070 Ti cost prior from the v0.5 window logs. Adding an already
// computed proposal costs verification only. Earlier rows also paid for MTP.
// If E tokens take C ms, keep the tail when (E + p)/(C + delta) > E/C.
inline bool verify_tail(const float* probabilities, int n) {
    constexpr float first_ms = 6.4f, row_ms = 0.8f, verify_ms = 0.55f;
    float joint = 1.0f, expected = 1.0f;
    for (int i = 0; i < n; ++i) {
        const float p = probabilities[i];
        if (!(p >= 0.0f && p <= 1.0f)) return false;
        joint *= core::draft_cum_acc(core::DraftCumTable::Mtp, p);
        if (i + 1 < n) expected += joint;
    }
    return n > 0 && joint * (first_ms + row_ms * (n - 1)) > expected * verify_ms;
}

}  // namespace stralith::models::qwen4exp::serve
