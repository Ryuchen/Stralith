# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   STRALITH_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   STRALITH_CUDA_CC  120 (discrete Blackwell) or 121 (the integrated Blackwell of a system-on-chip).
#                   It follows CMAKE_CUDA_ARCHITECTURES, which defaults to 121 on Arm64 and 120 elsewhere. The two are
#                   independent: -DCMAKE_CUDA_ARCHITECTURES=120 on Arm64 builds for a discrete card in an Arm machine.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(STRALITH_ARM64 ON)
else()
  set(STRALITH_ARM64 OFF)
endif()

# _stralith_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_stralith_cuda_arch_default)
  if(STRALITH_ARM64)
    set(CMAKE_CUDA_ARCHITECTURES 121 CACHE STRING "CUDA architectures" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
endif()

set(STRALITH_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 120-real / 121a are still 120 / 121
  if(NOT _base MATCHES "^(120|121)$" OR (STRALITH_CUDA_CC AND NOT _base STREQUAL STRALITH_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': stralith builds for one compute capability, 12.0 or 12.1 (peer-arch kernels are compiled separately)")
  endif()
  set(STRALITH_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions
set(STRALITH_CUDA_ARCH_A "${STRALITH_CUDA_CC}a-real")
add_compile_definitions(STRALITH_CUDA_CC=${STRALITH_CUDA_CC})
# CMake's finder looks in lib/x64 on Windows (3.31), and CUDA's windows-arm64 packages lay their import libraries in
# lib/arm64 beside it, so name the directory when the toolkit has one. A caller that named it is left alone.
if(STRALITH_ARM64 AND WIN32 AND NOT CUDAToolkit_LIBRARY_DIR AND CMAKE_CUDA_COMPILER)
  get_filename_component(_stralith_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(_stralith_cuda_root "${_stralith_cuda_bin}" DIRECTORY)
  if(IS_DIRECTORY "${_stralith_cuda_root}/lib/arm64")
    set(CUDAToolkit_LIBRARY_DIR "${_stralith_cuda_root}/lib/arm64" CACHE PATH "CUDA's Windows Arm64 libraries")
  endif()
endif()
if(STRALITH_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  stralith_arm64_global_flags()
  message(STATUS "stralith: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "stralith: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
