// include/stralith/program/ids.hpp - token ids are int64_t at the interfaces and int32_t in the serving state.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace stralith::program {

/// Narrow token ids once, explicitly, where an interface hands out int64_t and the state holds int32_t.
inline std::vector<int32_t> narrow_ids(const int64_t* ids, size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(ids[i]);
    return out;
}

inline std::vector<int32_t> narrow_ids(const std::vector<int64_t>& ids) { return narrow_ids(ids.data(), ids.size()); }

}  // namespace stralith::program
