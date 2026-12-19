#pragma once

#include "stralith/models/qwen4exp/decode/mtp.hpp"
#include "stralith/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "stralith/models/qwen4exp/decode/verify.hpp"
#include "stralith/core/diag.hpp"
#include "stralith/core/draft_cum.hpp"
#include "stralith/models/qwen4exp/decode/kv_arena.hpp"
#include "stralith/core/loader.hpp"
#include "stralith/core/load_progress.hpp"
#include "stralith/core/on_device.hpp"

#include "stralith/models/qwen4exp/decode/native_head.hpp"
#include "stralith/core/peer_experts.hpp"
#include "stralith/platform/file.hpp"
#include "stralith/platform/memory.hpp"
#include "stralith/kernels/bf16_gemv.hpp"
#include "stralith/kernels/cpu/expert.hpp"
#include "stralith/models/qwen4exp/geometry.hpp"
#include "stralith/kernels/elementwise.hpp"
#include "stralith/models/qwen4exp/kernels/fused_gr.hpp"
#include "stralith/models/qwen4exp/kernels/gr.hpp"
#include "stralith/models/qwen4exp/kernels/hc_fused.hpp"
#include "stralith/models/qwen4exp/kernels/kv_q4.hpp"
#include "stralith/models/qwen4exp/kernels/kv_q8.hpp"
#include "stralith/models/qwen4exp/kernels/native_moe.hpp"
#include "stralith/kernels/native_mmvq.hpp"
#include "stralith/models/qwen4exp/kernels/native_qsa.hpp"
#include "stralith/models/qwen4exp/kernels/native_rope.hpp"
#include "stralith/models/qwen4exp/kernels/native_router.hpp"
#include "stralith/models/qwen4exp/kernels/qsa.hpp"
#include "stralith/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "stralith/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "stralith/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "stralith/models/qwen4exp/kernels/q5k_head.hpp"
#include "stralith/models/qwen4exp/kernels/q6k_head.hpp"
#include "stralith/models/qwen4exp/kernels/q80_proxy.hpp"
#include "stralith/kernels/quantize_act.hpp"
#include "stralith/models/qwen4exp/kernels/rope.hpp"
#include "stralith/models/qwen4exp/kernels/router_top10.hpp"
#include "stralith/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "stralith/kernels/sampler.hpp"
#include "stralith/models/qwen4exp/kernels/shared_expert.hpp"
#include "stralith/models/qwen4exp/kernels/verify_kernels.hpp"
#include "stralith/models/qwen4exp/kernels/ngram.hpp"
#include "stralith/models/qwen4exp/kernels/dense_tc.hpp"
#include "stralith/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "stralith/platform/compiler.hpp"
#include "stralith/log.hpp"


namespace stralith::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

double ms_since(Clock::time_point t);
stralith::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);

}
