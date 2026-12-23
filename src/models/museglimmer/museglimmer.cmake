# src/models/museglimmer/museglimmer.cmake - the Muse Glimmer model: its kernels, its library and its tests.
# First-light text build: the text backend (pack, prompt, decode, KV pool, DFlash 2 drafter code) is compiled; the vision
# tower and the video path are not built yet, and the 4-card split test (which needs the newer CPU STQ reference) is left
# out. museglimmer_vision / museglimmer_vision_prep are kept in vision/vision.cmake for the later vision port.
add_library(museglimmer_stq_mxfp8 STATIC src/models/museglimmer/kernels/stq_prompt_mxfp8.cu)
set_target_properties(museglimmer_stq_mxfp8 PROPERTIES CUDA_ARCHITECTURES ${STRALITH_CUDA_ARCH_A})   # block-scaled mxf8f6f4 mma
target_include_directories(museglimmer_stq_mxfp8 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_stq_mxfp8 PUBLIC ${_gpu_runtime_target})
add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu
  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu
  src/models/museglimmer/kernels/stq_dense.cu src/models/museglimmer/kernels/stq_dense_ws.cu
  src/models/museglimmer/kernels/stq_prompt.cu)
set_target_properties(museglimmer_kernels PROPERTIES CUDA_ARCHITECTURES ${STRALITH_CUDA_ARCH_A})   # packed E2M1 KV decode
target_include_directories(museglimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_kernels PUBLIC museglimmer_stq_mxfp8 ${_gpu_runtime_target})
add_library(model_museglimmer STATIC src/models/museglimmer/adapter.cpp src/models/museglimmer/pack.cpp src/models/museglimmer/model.cpp
  src/models/museglimmer/prompt.cpp src/models/museglimmer/session.cpp src/models/museglimmer/session_decode.cpp
  src/models/museglimmer/session_forward.cpp src/models/museglimmer/session_prompt.cpp src/models/museglimmer/session_state.cpp
  src/models/museglimmer/drafter.cpp src/models/museglimmer/drafter_load.cpp
  src/models/museglimmer/batch_draft.cpp
  src/models/museglimmer/split.cpp src/models/museglimmer/split_forward.cpp src/models/museglimmer/split_blas.cpp)
target_include_directories(model_museglimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_museglimmer PUBLIC model tokenizer engine_session museglimmer_kernels session_core kernels window_gemm prefill_fp4 cublas_library core
  ${_gpu_runtime_target})
# (split.cmake's museglimmer_split_test is not built yet: it uses the newer CPU STQ reference functions.)

if(BUILD_TESTING)
  # what the adapter answers, and a given pack's metadata (CPU)
  add_executable(museglimmer_adapter_test tests/models/museglimmer/adapter_test.cpp)
  target_include_directories(museglimmer_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_adapter_test PRIVATE model_museglimmer model_file grammar ${_gpu_runtime_target})
  stralith_cpu_test(NAME museglimmer_adapter COMMAND museglimmer_adapter_test)
  find_package(Python3 3.12 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    # CLI on a tiny synthetic pack: out-of-vocabulary prompt ids are refused before the weights load, and --vision /
    # --vision-external are refused by the text-only first-light adapter (builds the pack with tools/convert's fixture).
    stralith_gpu_test(NAME museglimmer_prompt_ids
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/museglimmer/prompt_ids_test.py
                            $<TARGET_FILE:stralith> ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(museglimmer_prompt_ids PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
  endif()
  # dense STQ_PAIR1 pack parsing: stq section, stq.layout, meta.stq and type ids 192..212 (CPU; skips without a pack)
  add_executable(museglimmer_stq_pack_test tests/models/museglimmer/stq_pack_test.cpp)
  target_include_directories(museglimmer_stq_pack_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_stq_pack_test PRIVATE model_museglimmer model_file ${_gpu_runtime_target})
  stralith_cpu_test(NAME museglimmer_stq_pack COMMAND museglimmer_stq_pack_test)
  set_tests_properties(museglimmer_stq_pack PROPERTIES SKIP_RETURN_CODE 77)
  # dense STQ_PAIR1 decode kernels against the double-precision and SIMD references (GPU, synthetic)
  add_executable(museglimmer_stq_dense_parity tests/models/museglimmer/stq_dense_parity.cu)
  target_link_libraries(museglimmer_stq_dense_parity PRIVATE museglimmer_kernels kernels kernels_cpu window_gemm ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_stq_dense_parity COMMAND museglimmer_stq_dense_parity)
  set_tests_properties(museglimmer_stq_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # dense STQ_PAIR1 prompt kernels: all 21 rates, all 5 geometries, M & chunk-split bit-identity (GPU, synthetic)
  add_executable(museglimmer_stq_prompt_parity tests/models/museglimmer/stq_prompt_parity.cu)
  target_link_libraries(museglimmer_stq_prompt_parity PRIVATE museglimmer_kernels kernels kernels_cpu ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_stq_prompt_parity COMMAND museglimmer_stq_prompt_parity)
  set_tests_properties(museglimmer_stq_prompt_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # a pack's greedy tokens and repeat bits (needs the pack in STRALITH_MUSEGLIMMER_PACK and a device, else skipped)
  add_executable(museglimmer_forward_test tests/models/museglimmer/forward_test.cpp)
  target_include_directories(museglimmer_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_forward_test PRIVATE model_museglimmer model_file ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_forward COMMAND museglimmer_forward_test)
  set_tests_properties(museglimmer_forward PROPERTIES SKIP_RETURN_CODE 77)
  # the prompt path's attention products W4A4 on a pack's weights (needs a pack and a device, else skipped)
  add_executable(museglimmer_attn_w4a4_test tests/models/museglimmer/attn_w4a4_test.cpp)
  target_include_directories(museglimmer_attn_w4a4_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_attn_w4a4_test PRIVATE model_museglimmer ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_attn_w4a4 COMMAND museglimmer_attn_w4a4_test)
  set_tests_properties(museglimmer_attn_w4a4 PROPERTIES SKIP_RETURN_CODE 77)
  # the prompt attention against a double reference (needs a device)
  add_executable(museglimmer_attn_parity tests/models/museglimmer/attn_parity.cpp)
  target_link_libraries(museglimmer_attn_parity PRIVATE museglimmer_kernels ${_gpu_runtime_target} warnings)
  stralith_gpu_test(NAME museglimmer_attn_parity COMMAND museglimmer_attn_parity)
  # the glue kernels and the decode attention's merge against plain references: the same bits (GPU, synthetic)
  add_executable(museglimmer_glue_parity tests/models/museglimmer/glue_parity.cu)
  target_link_libraries(museglimmer_glue_parity PRIVATE museglimmer_kernels window_gemm ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_glue_parity COMMAND museglimmer_glue_parity)
  set_tests_properties(museglimmer_glue_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the NVFP4 KV cache's format, decode and prompt readers against references (GPU, synthetic)
  add_executable(museglimmer_kv_nvfp4_parity tests/models/museglimmer/kv_nvfp4_parity.cu)
  target_link_libraries(museglimmer_kv_nvfp4_parity PRIVATE museglimmer_kernels ${_gpu_runtime_target})
  stralith_gpu_test(NAME museglimmer_kv_nvfp4_parity COMMAND museglimmer_kv_nvfp4_parity)
  set_tests_properties(museglimmer_kv_nvfp4_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # Not built yet (first light, text NVFP4): the DFlash draft test checks newer ModelSession hooks this branch does not have.
endif()
