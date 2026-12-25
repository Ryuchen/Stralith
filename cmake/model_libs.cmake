# cmake/model_libs.cmake - the model registry, every model's libraries and their tests, and the composition root that registers them.
# Included from the top-level CMakeLists.txt at its place in the order.

# ---- artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(artifact INTERFACE)
target_include_directories(artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(artifact INTERFACE platform warnings)

# ---- model adapters ---------------------------------------------------
# `model` is the registry and the adapter interface (shared code may use it). Each model is its own library under
# src/models/<arch>/; `models` is the composition root that registers them. tools/check_model_layering.sh keeps
# shared code from including src/models and models from including each other.
add_library(model STATIC src/model/registry.cpp src/model/flag_table.cpp src/model/rope_flags.cpp src/model/kv_formats.cpp src/model/memory_plan.cpp src/model/route_flags.cpp src/model/start.cpp src/model/batch_check.cpp src/model/gpu_check.cpp src/model/multi_gpu.cpp src/model/stage_tuner.cpp src/model/peer_hooks.cpp src/model/split_hooks.cpp)
target_compile_definitions(model PRIVATE STRALITH_KNOWN_MODELS="${_stralith_known}" STRALITH_BUILT_MODELS="${_stralith_built}")
target_include_directories(model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model PUBLIC artifact warnings)

if(STRALITH_MODEL_QWEN4EXP)
add_library(model_qwen4exp STATIC src/models/qwen4exp/adapter.cpp src/models/qwen4exp/flags.cpp
  src/models/qwen4exp/load/engine_local.cpp
  src/models/qwen4exp/load/peers.cpp
  src/models/qwen4exp/load/split.cpp
  src/models/qwen4exp/load/dense_i8.cpp
  src/models/qwen4exp/load/helpers.cpp
  src/models/qwen4exp/load/model.cpp
  src/models/qwen4exp/load/layer_plan.cpp
  src/models/qwen4exp/load/weights.cpp
  src/models/qwen4exp/load/memory_plan.cpp
  src/models/qwen4exp/load/vision.cpp
  src/models/qwen4exp/load/sessions.cpp
  src/models/qwen4exp/load/sources.cpp
  src/models/qwen4exp/load/cache_size.cpp
  src/models/qwen4exp/load/late_bytes.cpp
  src/models/qwen4exp/load/cache_fill.cpp
  src/models/qwen4exp/load/token_path.cpp
  src/models/qwen4exp/load/resident_plan.cpp
  src/models/qwen4exp/load/resident_load.cpp
  src/models/qwen4exp/load/prompt_split.cpp
  src/models/qwen4exp/load/dispatch.cpp
  src/models/qwen4exp/load/prefill.cpp
  src/models/qwen4exp/load/decode.cpp
  src/models/qwen4exp/serve/batch.cpp
  src/models/qwen4exp/serve/commands.cpp
  src/models/qwen4exp/serve/kv.cpp
  src/models/qwen4exp/serve/kv_pool_floor.cpp
  src/models/qwen4exp/serve/loans.cpp
  src/models/qwen4exp/serve/loan_moves.cpp
  src/models/qwen4exp/serve/memory.cpp
  src/models/qwen4exp/serve/prompt.cpp
  src/models/qwen4exp/serve/prompt_split.cpp
  src/models/qwen4exp/serve/session.cpp
  src/models/qwen4exp/serve/slots.cpp
  src/models/qwen4exp/serve/prompt_read.cpp
  src/models/qwen4exp/serve/serve.cpp
  src/models/qwen4exp/serve/solo.cpp
  src/models/qwen4exp/serve/vision.cpp
  src/models/qwen4exp/serve/tier_profile.cpp
  src/models/qwen4exp/serve/tiers.cpp
  src/models/qwen4exp/serve/verify.cpp
  src/models/qwen4exp/measure/gpu_modes.cpp
  src/models/qwen4exp/measure/dump_set.cpp
  src/models/qwen4exp/cli/options.cpp
  src/models/qwen4exp/cli/control_vectors.cpp
  src/models/qwen4exp/cli/report.cpp
  src/models/qwen4exp/load/engine_run.cpp)
target_include_directories(model_qwen4exp PRIVATE ${_gpu_include_directories} ${CMAKE_BINARY_DIR}/generated)
target_include_directories(model_qwen4exp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_qwen4exp PUBLIC model tokenizer serve_shared model_qwen4exp_engine engine_session session_core grammar model_qwen4exp_prefill spec ${_gpu_runtime_target})
find_program(_qwen4exp_cuobjdump NAMES cuobjdump
  HINTS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH NO_CACHE)
if(_qwen4exp_cuobjdump)
  # qwen4exp and the shared CUDA archives it links into stralith. The linked-binary test checks coverage.
  set(_qwen4exp_kernel_archives
    core kernels kernels_tile window_gemm fp8_tma mmq
    prefill_i8 prefill_q8 prefill_fp4 prefill_mxfp8 vision_cuda
    model_qwen4exp_kernels model_qwen4exp_hc_fp8_mix model_qwen4exp_prefill model_qwen4exp_moe_fused)
  set(_qwen4exp_stack_inputs)
  foreach(_archive IN LISTS _qwen4exp_kernel_archives)
    list(APPEND _qwen4exp_stack_inputs "$<TARGET_FILE:${_archive}>")
  endforeach()
  set(_qwen4exp_stack_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/qwen4exp/$<CONFIG>")
  set(_qwen4exp_stack_header "${_qwen4exp_stack_dir}/qwen4exp_kernel_stack.hpp")
  set(_qwen4exp_stack_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_kernel_stack.cmake")
  add_custom_command(OUTPUT "${_qwen4exp_stack_header}"
    COMMAND "${CMAKE_COMMAND}" "-DCUOBJDUMP=${_qwen4exp_cuobjdump}"
      "-DINPUTS=${_qwen4exp_stack_inputs}" "-DOUTPUT=${_qwen4exp_stack_header}" -P "${_qwen4exp_stack_script}"
    DEPENDS ${_qwen4exp_kernel_archives} "${_qwen4exp_stack_script}" "${_qwen4exp_cuobjdump}"
    COMMENT "Measuring qwen4exp kernel stack sizes"
    VERBATIM)
  target_sources(model_qwen4exp PRIVATE "${_qwen4exp_stack_header}")
  target_include_directories(model_qwen4exp PRIVATE "${_qwen4exp_stack_dir}")
  target_compile_definitions(model_qwen4exp PRIVATE STRALITH_QWEN4EXP_HAS_KERNEL_STACK)
endif()
if(BUILD_TESTING)
  # a peer's deal: the experts the main card lacks, then copies of its coldest in the room left (CPU only)
  add_executable(qwen4exp_peer_deal_test tests/models/qwen4exp/load/peer_deal_test.cpp src/model/multi_gpu.cpp
                 src/model/peer_hooks.cpp src/model/split_hooks.cpp)
  target_include_directories(qwen4exp_peer_deal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_peer_deal_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_peer_deal_test COMMAND qwen4exp_peer_deal_test)
  add_executable(qwen4exp_tier_rank_test tests/models/qwen4exp/serve/tier_rank_test.cpp)
  target_include_directories(qwen4exp_tier_rank_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_tier_rank_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_tier_rank_test COMMAND qwen4exp_tier_rank_test)
  add_executable(qwen4exp_verify_table_puts_test tests/models/qwen4exp/verify_table_puts_test.cpp)
  target_include_directories(qwen4exp_verify_table_puts_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_verify_table_puts_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_verify_table_puts_test COMMAND qwen4exp_verify_table_puts_test)
  add_executable(qwen4exp_slot_read_test tests/models/qwen4exp/serve/slot_read_test.cpp)
  target_include_directories(qwen4exp_slot_read_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_slot_read_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_slot_read_test COMMAND qwen4exp_slot_read_test)
  # the reading_ claim protocol: a read's claim gates the serving round's reclaim of the kept buffers (host only)
  add_executable(qwen4exp_reading_claims_test tests/models/qwen4exp/serve/reading_claims_test.cpp)
  target_include_directories(qwen4exp_reading_claims_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_reading_claims_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_reading_claims_test COMMAND qwen4exp_reading_claims_test)
  # an image the expert cache cannot lend for is named by what it needs (#2886; host only)
  add_executable(qwen4exp_image_refusal_test tests/models/qwen4exp/serve/image_refusal_test.cpp)
  target_include_directories(qwen4exp_image_refusal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_image_refusal_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_image_refusal_test COMMAND qwen4exp_image_refusal_test)
  # the elastic-KV regrow publishes only refills whose copies landed (#2822; host only)
  add_executable(qwen4exp_regrow_refill_test tests/models/qwen4exp/serve/regrow_refill_test.cpp)
  target_include_directories(qwen4exp_regrow_refill_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_regrow_refill_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_regrow_refill_test COMMAND qwen4exp_regrow_refill_test)
  # the drafter's last-layer tap is the model's end, not a prompt split's stage end (#2082; host only)
  add_executable(qwen4exp_prefill_tap_slot_test tests/models/qwen4exp/prefill/prefill_tap_slot_test.cpp)
  target_include_directories(qwen4exp_prefill_tap_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_prefill_tap_slot_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_prefill_tap_slot_test COMMAND qwen4exp_prefill_tap_slot_test)
  # the elastic KV line's text: the one-card line, then a part per later card (host only)
  add_executable(qwen4exp_kv_line_test tests/models/qwen4exp/serve/kv_line_test.cpp)
  target_include_directories(qwen4exp_kv_line_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_kv_line_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_kv_line_test COMMAND qwen4exp_kv_line_test)
  # which --kv formats run with batch slots, and the refusal for the rest (host only)
  add_executable(qwen4exp_kv_batch_test tests/models/qwen4exp/cli/kv_batch_test.cpp)
  target_include_directories(qwen4exp_kv_batch_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_kv_batch_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_kv_batch_test COMMAND qwen4exp_kv_batch_test)
  # auto-sized batch window row bounds (full-resident vs partial-resident cards, host only)
  add_executable(qwen4exp_window_rows_test tests/models/qwen4exp/load/window_rows_test.cpp)
  target_include_directories(qwen4exp_window_rows_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_window_rows_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_window_rows_test COMMAND qwen4exp_window_rows_test)
  # layer-split post-cache VRAM budget, slot clamping, min borrowable cache and prompt OOM advice (host only)
  add_executable(qwen4exp_split_budget_test tests/models/qwen4exp/load/split_budget_test.cpp)
  target_include_directories(qwen4exp_split_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_split_budget_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_split_budget_test COMMAND qwen4exp_split_budget_test)
  # the geometry a pack's metadata states: the two shapes, the refusals and the knobs (host only)
  add_executable(qwen4exp_meta_test tests/models/qwen4exp/meta_test.cpp)
  target_include_directories(qwen4exp_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_meta_test PRIVATE artifact warnings)
  stralith_cpu_test(NAME qwen4exp_meta_test COMMAND qwen4exp_meta_test)

  # which card holds each int8 projection (meta.dense_i8) and where in its block (host only)
  add_executable(qwen4exp_dense_i8_test tests/models/qwen4exp/dense_i8_test.cpp)
  target_include_directories(qwen4exp_dense_i8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dense_i8_test PRIVATE model_file artifact warnings)
  stralith_cpu_test(NAME qwen4exp_dense_i8_test COMMAND qwen4exp_dense_i8_test)
  # what the DFlash 2 loader accepts from a pack: tensor spans and the shapes it rounds (host only)
  add_executable(qwen4exp_dflash2_checks_test tests/models/qwen4exp/dflash2_checks_test.cpp)
  target_include_directories(qwen4exp_dflash2_checks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_dflash2_checks_test PRIVATE model_file artifact warnings)
  stralith_cpu_test(NAME qwen4exp_dflash2_checks_test COMMAND qwen4exp_dflash2_checks_test)
  add_executable(qwen4exp_dflash2_proposal_test tests/models/qwen4exp/dflash2_proposal_test.cpp)
  target_include_directories(qwen4exp_dflash2_proposal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(qwen4exp_dflash2_proposal_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_dflash2_proposal_test COMMAND qwen4exp_dflash2_proposal_test)
  # a draft vocabulary given on its own (--draft-vocab): the lists accepted and refused, read once (host only)
  add_executable(qwen4exp_draft_list_test tests/models/qwen4exp/draft_list_test.cpp)
  target_include_directories(qwen4exp_draft_list_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_draft_list_test PRIVATE model_file artifact warnings)
  stralith_cpu_test(NAME qwen4exp_draft_list_test COMMAND qwen4exp_draft_list_test)
  # the host bytes a server locks after the expert cache is sized: the experts' RAM copy and the checkpoint pool (host only)
  add_executable(qwen4exp_late_sizes_test tests/models/qwen4exp/load/late_sizes_test.cpp)
  target_include_directories(qwen4exp_late_sizes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_late_sizes_test PRIVATE model_qwen4exp warnings)
  stralith_cpu_test(NAME qwen4exp_late_sizes_test COMMAND qwen4exp_late_sizes_test)
  add_executable(qwen4exp_pin_plan_test tests/models/qwen4exp/pin_plan_test.cpp)
  target_include_directories(qwen4exp_pin_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_pin_plan_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_pin_plan_test COMMAND qwen4exp_pin_plan_test)
  # what the draft layer's load() allocates from VRAM: the dense section plus the routed experts' blobs (host only)
  add_executable(mtp_plan_bytes_test tests/models/qwen4exp/mtp_plan_bytes_test.cpp)
  target_include_directories(mtp_plan_bytes_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_plan_bytes_test PRIVATE model_qwen4exp warnings)
  stralith_cpu_test(NAME mtp_plan_bytes_test COMMAND mtp_plan_bytes_test)
  # the draft pages a slot copy takes from a sequence that ran on past its end (host only)
  add_executable(mtp_store_span_test tests/models/qwen4exp/mtp_store_span_test.cpp)
  target_include_directories(mtp_store_span_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mtp_store_span_test PRIVATE model_qwen4exp warnings)
  stralith_cpu_test(NAME mtp_store_span_test COMMAND mtp_store_span_test)
  # the dmtp section's kernels: the tap layouts, the positions and the selector's mix (a GPU check)
  add_executable(qwen4exp_dmtp_ops_test tests/models/qwen4exp/dmtp_ops_test.cpp src/models/qwen4exp/kernels/dmtp_ops.cu)
  target_include_directories(qwen4exp_dmtp_ops_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_ops_test PRIVATE ${_gpu_runtime_target})
  stralith_gpu_test(NAME qwen4exp_dmtp_ops_test COMMAND qwen4exp_dmtp_ops_test)
  add_executable(qwen4exp_dmtp_forward_test tests/models/qwen4exp/dmtp_forward_test.cpp src/models/qwen4exp/decode/dmtp.cpp src/models/qwen4exp/decode/dmtp_load.cpp
    src/models/qwen4exp/decode/native_head.cpp)
  target_include_directories(qwen4exp_dmtp_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(qwen4exp_dmtp_forward_test PRIVATE model_qwen4exp_kernels window_gemm core model ${_gpu_runtime_target})
# per-phase sampling (thinking temperature until the closing token), host only
  add_executable(qwen4exp_phase_sampler_test tests/models/qwen4exp/phase_sampler_test.cpp)
  target_include_directories(qwen4exp_phase_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen4exp_phase_sampler_test PRIVATE warnings)
  stralith_cpu_test(NAME qwen4exp_phase_sampler_test COMMAND qwen4exp_phase_sampler_test)
# the vocabulary head split rows from the cards rates and the peer link rate (host only)
  add_executable(head_split_plan_test tests/models/qwen4exp/head_split_plan_test.cpp)
  target_include_directories(head_split_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(head_split_plan_test PRIVATE warnings)
  stralith_cpu_test(NAME head_split_plan_test COMMAND head_split_plan_test)

endif()
endif()

if(STRALITH_MODEL_NEMOTRON_H)
# Nemotron-H (Nemotron-Labs-Cascade-3-30B-A3B): a hybrid Mamba2 / NoPE GQA / ReLU^2-MoE model run through the
# LoadedModel + ModelSession seam.  Dense BF16/F32 tensors live on the card; the NVFP4 routed experts stay in the
# mapped pack and the selected 6 blobs are staged per MoE layer.  The Mamba2 mixer core is the model's own kernels; the
# Mamba2 CUDA path shares only `mamba2_reference.cpp`'s header declarations (no link dependency).
add_library(model_nemotron_h STATIC
  src/models/nemotron_h/adapter.cpp
  src/models/nemotron_h/pack.cpp
  src/models/nemotron_h/model.cpp
  src/models/nemotron_h/session.cpp
  src/models/nemotron_h/memory_plan.cpp
  src/models/nemotron_h/kernels/glue.cu
  src/models/nemotron_h/kernels/mamba2.cu)
target_include_directories(model_nemotron_h PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${_gpu_include_directories})
target_link_libraries(model_nemotron_h PUBLIC model tokenizer core kernels ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  add_executable(nemotron_h_forward_test tests/models/nemotron_h/forward_test.cpp)
  target_include_directories(nemotron_h_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(nemotron_h_forward_test PRIVATE model_nemotron_h model_file ${_gpu_runtime_target})
  target_compile_definitions(nemotron_h_forward_test PRIVATE NEMOTRON_H_SRC_DIR="${CMAKE_SOURCE_DIR}")
  stralith_gpu_test(NAME nemotron_h_forward COMMAND nemotron_h_forward_test)
  set_tests_properties(nemotron_h_forward PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # CPU-side: the relaxed NVFP4 width guard / layout strides and the adapter's description of the tiny pack
  add_executable(nemotron_h_support_test tests/models/nemotron_h/support_test.cpp)
  target_include_directories(nemotron_h_support_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(nemotron_h_support_test PRIVATE model_nemotron_h kernels ${_gpu_runtime_target})
  target_compile_definitions(nemotron_h_support_test PRIVATE NEMOTRON_H_SRC_DIR="${CMAKE_SOURCE_DIR}")
  stralith_cpu_test(NAME nemotron_h_support COMMAND nemotron_h_support_test)
  set_tests_properties(nemotron_h_support PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the adapter's flag gate (generation-size checks, one slot, fp16 KV only), no GPU work
  add_executable(nemotron_h_flags_test tests/models/nemotron_h/flags_test.cpp)
  target_include_directories(nemotron_h_flags_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(nemotron_h_flags_test PRIVATE model_nemotron_h ${_gpu_runtime_target})
  stralith_cpu_test(NAME nemotron_h_flags COMMAND nemotron_h_flags_test)
  # Mamba2 mixer core parity: the CPU reference checks + HF torch golden vectors (CPU-only target)
  add_executable(nemotron_h_mamba2_parity_cpu tests/models/nemotron_h/mamba2_parity.cpp
                 src/models/nemotron_h/kernels/mamba2_reference.cpp)
  target_include_directories(nemotron_h_mamba2_parity_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/models/nemotron_h/kernels
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotron_h)
  stralith_cpu_test(NAME nemotron_h_mamba2_parity_cpu COMMAND nemotron_h_mamba2_parity_cpu)
  set_tests_properties(nemotron_h_mamba2_parity_cpu PROPERTIES TIMEOUT 300)
  # ... and the CUDA kernels against the same oracles (GPU target)
  add_executable(nemotron_h_mamba2_parity_cuda tests/models/nemotron_h/mamba2_parity.cpp
                 src/models/nemotron_h/kernels/mamba2_reference.cpp src/models/nemotron_h/kernels/mamba2.cu)
  target_include_directories(nemotron_h_mamba2_parity_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/models/nemotron_h/kernels
                     ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/nemotron_h ${_gpu_include_directories})
  target_compile_definitions(nemotron_h_mamba2_parity_cuda PRIVATE MAMBA2_PARITY_CUDA)
  target_link_libraries(nemotron_h_mamba2_parity_cuda PRIVATE ${_gpu_runtime_target})
  stralith_gpu_test(NAME nemotron_h_mamba2_parity_cuda COMMAND nemotron_h_mamba2_parity_cuda)
  set_tests_properties(nemotron_h_mamba2_parity_cuda PROPERTIES TIMEOUT 300)
endif()
endif()

if(STRALITH_MODEL_MUSEGLIMMER)
# Muse Glimmer 1.5 30B: a dense 52-layer gated-attention model whose projections are STQ-trellis NVFP4 on the card, run
# through the LoadedModel + ModelSession seam, with its own kernels (attention, dense STQ, glue), vision encoder and
# multi-card layer split. museglimmer.cmake holds the libraries and tests.
include(src/models/museglimmer/museglimmer.cmake)
endif()

# The composition root links the built models and sees their ids (STRALITH_MODEL_<ARCH>) and the registration list.
add_library(models STATIC src/models/builtin.cpp src/models/registry_table.cpp)
target_include_directories(models PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models PUBLIC engine_session)   # registry_table.cpp registers with the model registry
foreach(_m IN LISTS STRALITH_MODELS)
  string(TOUPPER ${_m} _up)
  target_link_libraries(models PUBLIC model_${_m})
  target_compile_definitions(models PUBLIC STRALITH_MODEL_${_up}=1)
endforeach()
