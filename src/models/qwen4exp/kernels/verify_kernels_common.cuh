// src/models/qwen4exp/kernels/verify_kernels_common.cuh - what the parts of verify_kernels.cu share: the GDN commit
// names in stralith::kernels, the state-size constants and the launch-error check.
#pragma once

#include "stralith/kernels/gdn_commit.cuh"
#include "stralith/log.hpp"
#include "stralith/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace stralith::kernels {
using gdn_dev::CommitPre;
using gdn_dev::commit_pre_load;
using gdn_dev::commit_pre_run;
using gdn_dev::commit_layers_body;
using gdn_dev::gdn_conv_commit_n;
namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { stralith::log::error("stralith", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace
}  // namespace stralith::kernels
