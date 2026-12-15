#pragma once
#include <cstdint>
#include <string>

namespace stralith {
enum Projection { Q, K, V, O };
bool load(std::string& error);
bool active(int64_t layer, Projection p);
void add(int64_t layer, Projection p, const float* x, float* y, int64_t rows, void* stream);
void add(int64_t layer, Projection p, const uint16_t* x, float* y, int64_t rows, void* stream);
void add(int64_t layer, Projection p, const uint16_t* x, uint16_t* y, int64_t rows, void* stream);
}
