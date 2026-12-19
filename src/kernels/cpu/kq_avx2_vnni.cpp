// src/kernels/cpu/kq_avx2_vnni.cpp - kq_avx2_rows.inc built with AVX-VNNI (`vpdpwssd` / `vpdpbusd`).
// Only called behind cpu_avxvnni_ok().
#include "stralith/kernels/cpu/kq_avx2.hpp"

#include "stralith/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "stralith/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#define STRALITH_KQ_AVX2_VNNI 1
#define STRALITH_KQ_EXPORT(name) name##_vnni
#include "kq_avx2_rows.inc"
