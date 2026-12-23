// tests/models/nemotron_h/mamba2_parity.cpp - entry point of the Nemotron-H Mamba2 core parity / property test.
//
// The test is split across headers in this directory so every source file stays under the repository's 1000-line
// limit (tools/check_file_lines.py); there is still ONE translation unit and ONE executable:
//
//   mamba2_test_support.hpp   test harness + independent double-precision oracles:
//                               conv_oracle          depthwise causal conv1d + bias + SiLU
//                               norm_oracle          gated group RMSNorm (correct and norm-before-gate variant)
//                               hf_chunk_scan_ref    line-by-line transcription of the HF torch_forward chunked
//                                                    SSD math, with either the Mamba2 group map h / (H/ngroups)
//                                                    or the shipped prompt-branch map h % ngroups
//                             plus ScanProblem/Weights builders.
//   mamba2_cpu_checks.hpp     geometry, conv1d hand example + trap, scan vs HF chunked oracle (chunks, initial
//                             state), decay order / D-skip / dt clamp traps, head->group map trap, gated RMSNorm
//                             formula + traps + strides + in-place + full width 4096/group 512.
//   mamba2_mixer_checks.hpp   mixer core / end-to-end CPU forward against the double oracle, prompt == chunked ==
//                             per-token decode, full 2688-wide geometry, and the HF torch golden vectors from
//                             hf_mamba2_golden.inc (real NemotronHMamba2Mixer.torch_forward; CPU and CUDA).
//   mamba2_cuda_support.hpp   CUDA device buffers, device-weight upload, CUDA-vs-CPU mixer helper, benchmark
//                             (only when MAMBA2_PARITY_CUDA is defined).
//   mamba2_cuda_checks.hpp    GPU parity on small shapes and full geometry, GPU prompt == split == token-by-token,
//                             stage-level GPU-vs-CPU, --bench (only when MAMBA2_PARITY_CUDA is defined).
//
// What the HF golden pins: our reference must agree with the real HF class's cached decode branch and with the
// prompt branch once its B/C group map is fixed to repeat_interleave; it must DISAGREE with the shipped prompt
// branch (`B.repeat(1, 1, nheads // ngroups, 1)` = head h -> group h % ngroups), which also disagrees with the
// class's own decode branch by 0.55 rel-L2 on the golden fixture.  See README.md and hf_mamba2_reference.py.
//
// Usage: mamba2_parity [--bench]
// Exit code 0 = all checks passed, 1 = at least one failed.  Build instructions: README.md in this directory.
#include "mamba2_test_support.hpp"
#include "mamba2_cpu_checks.hpp"
#include "mamba2_mixer_checks.hpp"
#if defined(MAMBA2_PARITY_CUDA)
#include "mamba2_cuda_checks.hpp"
#endif

#include <cstdio>
#include <cstring>

using namespace m2_test;

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else {
            std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
            return 2;
        }
    }
    std::printf("Nemotron-H Mamba2 core parity test (%s)\n",
#if defined(MAMBA2_PARITY_CUDA)
                "CUDA build"
#else
                "CPU-only build"
#endif
    );

    test_geometry();
    test_conv_hand_and_orientation();
    test_conv_equivalence();
    test_scan_hf_chunked();
    test_scan_traps();
    test_group_mapping();
    test_gated_rmsnorm();
    test_mixer_core_and_forward();
    test_hf_golden();
#if defined(MAMBA2_PARITY_CUDA)
    const bool gpu_ran = test_cuda_parity(bench);
#else
    (void)bench;
#endif

    std::printf("\n%d checks, %d failure(s)\n", g_checks, g_failures);
    if (g_failures != 0) return 1;
#if defined(MAMBA2_PARITY_CUDA)
    if (!gpu_ran) {
        std::printf("GPU parity skipped (no CUDA device) -> exit 77\n");
        return 77;
    }
#endif
    return 0;
}
