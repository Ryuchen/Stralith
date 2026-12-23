# Nemotron-H Mamba2 mixer core: CPU reference, CUDA kernels, parity evidence

Standalone implementation of the non-projection part of `NemotronHMamba2Mixer`
(`modeling_nemotron_h.py`, `torch_forward`) for Nemotron-Labs-Cascade-3-30B-A3B, with an independent
double-precision oracle, property traps, a real HF-torch golden fixture, and a standalone CUDA parity +
micro-benchmark harness.  The standalone script below still builds and runs outside the repository CMake build; the
kernels are now also part of `model_nemotron_h` (`cmake/model_libs.cmake`, `STRALITH_MODEL_NEMOTRON_H` block) and the
parity test is registered in CTest as `nemotron_h_mamba2_parity_cpu` and `nemotron_h_mamba2_parity_cuda`.

## Files

| file | role |
|---|---|
| `src/models/nemotron_h/kernels/mamba2_reference.hpp` | `Dims`, `MixerParams`, `MixerWeights`, `Conv1dArgs`, `ScanArgs`, `GatedNormArgs`, `MixerArgs`, layout docs, CPU API |
| `src/models/nemotron_h/kernels/mamba2_reference.cpp` | float32 CPU reference: conv1d+SiLU, selective scan (prompt or step), gated group RMSNorm, mixer core, end-to-end in_proj→core→out_proj |
| `src/models/nemotron_h/kernels/mamba2_cuda.hpp` | CUDA entry points (`mixer_cuda`, the three stage launchers, `reset_state_cuda`) and kernel limits |
| `src/models/nemotron_h/kernels/mamba2.cu` | CUDA kernels + launchers (conv1d+SiLU, selective scan, gated group RMSNorm, `mixer_cuda`) |
| `tests/models/nemotron_h/mamba2_parity.cpp` | test entry point (`--bench`); one TU split across the headers below (repo source limit is 1000 lines/file) |
| `tests/models/nemotron_h/mamba2_test_support.hpp` | harness, double oracles (`conv_oracle`, `norm_oracle`, `hf_chunk_scan_ref`), problem/weight builders |
| `tests/models/nemotron_h/mamba2_cpu_checks.hpp` | geometry, conv, scan, group map, gated RMSNorm + trap checks |
| `tests/models/nemotron_h/mamba2_mixer_checks.hpp` | end-to-end CPU forward, full geometry, HF golden-vector checks (CPU + CUDA) |
| `tests/models/nemotron_h/mamba2_cuda_support.hpp` | CUDA device buffers/weight upload, CUDA-vs-CPU helper, benchmark |
| `tests/models/nemotron_h/mamba2_cuda_checks.hpp` | GPU parity on small + full geometry, GPU prompt/chunk/decode, stage checks |
| `tests/models/nemotron_h/hf_mamba2_reference.py` | imports the real `NemotronHMamba2Mixer`, measures the HF prompt/decode discrepancy, emits `hf_mamba2_golden.inc` |
| `tests/models/nemotron_h/hf_mamba2_golden.inc` | generated float32 golden vectors (exact C++ hex literals) from real HF `torch_forward` + captured out_proj input + cache states |
| `tests/models/nemotron_h/build_standalone.ps1` | builds/runs CPU and CUDA parity outside the repo build (artifacts under `$env:TEMP`) |

All source files are ≤ 1000 lines (`tools/check_file_lines.py` limit); `README.md` is documentation.

## Geometry (Cascade-3-30B-A3B, `Dims` defaults / `cascade3_30b()`)

| quantity | value | source |
|---|---|---|
| hidden_size | 2688 | `hidden_size` |
| nheads × head_dim | 64 × 64 = intermediate 4096 | `mamba_num_heads`, `mamba_head_dim` |
| dstate | 128 | `ssm_state_size` |
| ngroups | 8 (heads_per_group = 8) | `n_groups` |
| conv_kernel | 4 | `conv_kernel` |
| conv_dim | 4096 + 2·8·128 = **6144** | `intermediate + 2·ngroups·dstate` |
| in_proj output | 4096 + 6144 + 64 = **10304** = z \| xBC \| dt | `intermediate + conv_dim + nheads` |
| gated RMSNorm group | 4096 / 8 = **512** | `intermediate / n_groups` |
| eps | 1e-5 | `layer_norm_epsilon` |
| time_step_limit | (0, +inf) | `mamba_dt_limit` default; config.json does not override it |

`time_step_min` = 0.001 / `time_step_max` = 0.1 are **initialisation bounds for `dt_bias` only** — they are not
forward-time clamps.  The runtime clamp uses `time_step_limit`, which for this checkpoint is `(0, +inf)`.
`Dims::dt_min` / `Dims::dt_max` are that limit and are tested with a tight custom range.

`Dims` is fully parameterized: any `hidden_size`, `nheads`, `head_dim`, `dstate`, `ngroups`,
`conv_kernel`, `dt_min/dt_max` with `nheads % ngroups == 0` works.  CUDA limits: `conv_kernel ≤ 8`,
`dstate ≤ 1024` (128 threads × ≤8 state items), norm `group_size ≤ 8192`; the CPU reference has no such limits.

## Tensor layouts (all float32, row-major, batch outermost)

```
projected   (batch, seq, 10304)   [ z 4096 | xBC 6144 | dt 64 ]
xBC         (batch, seq, 6144)    [ x 4096 | B 1024 | C 1024 ]     (ngroups*dstate = 1024 each)
conv_state  (batch, conv_dim, K)  = (batch, 6144, 4)   K most recent pre-conv xBC rows, oldest first
ssm_state   (batch, nheads, head_dim, dstate) = (batch, 64, 64, 128)
y (scan)    (batch, seq, 4096)    channel = h*head_dim + p
out_norm    (batch, seq, 4096)    == the out_proj input
```

- `conv_state` after a call equals HF's `HybridMambaAttentionDynamicCache.conv_states`: the last K inputs
  `[x_{t-K+1}..x_t]`.  Zero rows before the first token.
- `ssm_state` uses the same `(batch, nheads, head_dim, dstate)` layout HF returns from
  `mamba_chunk_scan_combined` / stores in `ssm_states` after a prompt.
- Every view argument carries an explicit row stride in floats; `≤ 0` means the natural packed stride.  Slices of
  the fused in_proj row (xBC starting at 4096 with stride 10304, B/C inside it, dt at offset 10240, z at 0) are
  read in place without copying.
- State is float32; the HF model's bf16-state truncation is not modelled (float32 state is the higher-precision
  reference).  In the HF float32 golden fixture the cache dtype is float32, so comparison is exact to fp rounding.

## Formulas implemented

Let `b` = batch, `t` = token, `h` = head, `p` = head_dim, `n` = dstate, `g` = group.

```
g(h)     = h / (nheads / ngroups)                         # = h/8; see "HF discrepancies"
window_t = [x_{t-K+1} .. x_{t-1}, x_t]                    # K=4; state is window after token t
yc[t,c]  = silu( conv_bias[c] + Σ_{k=0..K-1} conv_weight[c,k] * window_t[k] )   # w[c,0] = oldest tap
dt[b,t,h]= clamp( softplus(dt_raw[b,t,h] + dt_bias[h]), time_step_limit[0], time_step_limit[1] )
A[h]     = -exp(A_log[h])
dA       = exp(dt * A[h])
S[b,h,p,n] ← S[b,h,p,n] * dA + (dt * B[b,t,g,n]) * x[b,t,h,p]          # S starts at 0 / carried
y[b,t,h,p] = Σ_n S[b,h,p,n] * C[b,t,g,n] + D[h] * x[b,t,h,p]           # D multiplies pre-dt x
u[b,t,c] = y[b,t,c] * silu(z[b,t,c])                                    # norm_before_gate = False
rstd     = 1 / sqrt( mean_{i in group}(u_i²) + eps )
out_norm[b,t,c] = u[b,t,c] * rstd * norm_weight[c]
```

Softplus uses `x > 20 ? x : log1p(exp(x))` (same branch as mamba_ssm's Triton kernel).  SiLU is
`x / (1 + exp(-x))`.  `out_proj` is a plain `nn.Linear` on `out_norm`; the CPU reference includes it, the CUDA
core deliberately ends at `out_norm`.

Counts on 64 heads / 8 groups: B/C have `ngroups*dstate = 1024` channels shared by `nheads/ngroups = 8`
consecutive heads; 64 heads × 64 head_dim × 128 dstate state = 524,288 float32 per batch.

## HF discrepancies found while building the oracle

The shipped `modeling_nemotron_h.py` (copied from transformers 4.56.1) disagrees with itself and with mamba_ssm.
These are reported here because they decide what "the HF torch reference math" is; `hf_mamba2_reference.py`
measures them with the real class.

1. **Group map in the prompt branch (real math bug).**  `torch_forward` lines 626-627 do
   `B = B.repeat(1, 1, self.num_heads // self.n_groups, 1)` (and C), which gives head `h` → group
   `h % ngroups`.  The same class's cached single-token branch (lines 581-584: `expand` group-major) gives
   `h / (nheads/ngroups)`; `mamba_chunk_scan_combined`/`selective_state_update` in mamba_ssm use
   `pid_h // nheads_ngroups_ratio` = `h / hpg`; upstream transformers' fixed Mamba2 slow path uses
   `repeat_interleave`.  The checkpoint was trained with the `h / hpg` map.  Measured on the tiny golden fixture
   (real `NemotronHMamba2Mixer.torch_forward`):
   - shipped prompt branch vs the same class's cached decode branch: **rel_l2 0.5471, max_abs 3.83**
   - prompt branch with `repeat_interleave` vs cached decode: **rel_l2 2.84e-7, max_abs 1.9e-6**
   - fixed prompt states vs decode cache: conv rel_l2 1.15e-7, ssm max_abs 3.8e-6.

   Our reference and kernels implement the normative `h / hpg` map only.  The test computes the `h % ngroups`
   result too and asserts it differs (rel_l2 0.274 at 4 heads/2 groups; 0.584 at 64 heads/8 groups).

2. **Cached path crashes in the shipped pure-torch code (plumbing).**  `HybridMambaAttentionDynamicCache` stores
   `conv_states`/`ssm_states` as plain Python lists, but `update_conv_state` (lines 249, 252), `update_ssm_state`
   (line 256) and `torch_forward` (line 563) read `.device` on the list; there is no such attribute on any device.
   The prompt-with-cache branch also reads `cache_params.conv_kernel_size` (line 544), which the cache class never
   sets.  `hf_mamba2_reference.py` applies only these device/attribute plumbing fixes (same for both variants)
   so the decode branch can run; it does not change any math.

3. **Cache allocation shapes are wrong until a prompt overwrites them.**  `__init__` (lines 184-189) allocates
   `conv_states` with `intermediate_size` (4096) columns instead of `conv_dim` (6144) and `ssm_states` as 3-D
   `(batch, 4096, 128)` instead of 4-D `(batch, 64, 64, 128)` (same element count, different shape).  The prompt
   init replaces both; a decode from a freshly constructed cache would be wrong.  The golden script sets the real
   shapes explicitly before decoding.

The generated `hf_mamba2_golden.inc` keeps all three variants: `kHfOutDecode` (cached branch, `h/hpg`),
`kHfOutFixedPrompt` (`repeat_interleave`), `kHfOutOrigPrompt` (shipped `repeat`, buggy), plus captured
`out_proj` inputs and final cache states.  The C++ test asserts our output matches decode/fixed-prompt and
**does not** match the shipped prompt branch.

## Correctness evidence

Build/run on this machine: Windows, MSVC 14.44 (cl 19.x), CUDA 13.0.88 (`nvcc -arch=sm_120`), NVIDIA GeForce
RTX 5070 Ti (sm_120).  Standalone script: `pwsh tests/models/nemotron_h/build_standalone.ps1 -Bench`.

- **CPU-only build (`mamba2_parity_cpu.exe`): 101 checks, 0 failures** (wall ~1.2 s).
- **CUDA build: 138 checks, 0 failures; 140 with `--bench`** (the two extra checks assert the benchmark ran;
  wall ~2.0 s without bench, ~2.9 s with it).

Key checks and measured errors (all from the run, float32):

| check | measured |
|---|---|
| conv1d hand example, w[0] = oldest tap, bias/SiLU, K=4 and K=3 state | exact (`rel_l2 0`, hand values) |
| conv prompt vs double oracle / state | rel_l2 6.5e-8 / 0 |
| conv prompt == split [5,6] == token-by-token | 0 / 0 |
| CPU scan vs HF chunked-SSD double oracle (chunk 1, 4, 5, 13, initial state) | rel_l2 6.0e-8..9.7e-8; state 9.7e-8; dt 6.5e-8 |
| head→group: `h // hpg` vs `h % ngroups` (4 heads/2 groups; 64/8) | wrong map rel_l2 0.274 / 0.584 (correct < 7e-8) |
| decay-before-update vs update-then-decay | rel_l2 0.501 (trap differs) |
| D on pre-dt x; single-token hand step; softplus(bias inside) | exact (hand values; dt 1.541008 both) |
| dt clamp to (0.001, 0.1), clamp changes output, dt_debug elementwise | min 0.001, max 0.1; rel_l2 1.03 on unclamped |
| gated RMSNorm vs double oracle; norm-before-gate trap; eps outside sqrt trap | 3.5e-8; traps 1.22 / 0.48; groups isolated; in-place exact |
| full width 4096 / group 512 strided gate | rel_l2 7.8e-8 |
| small end-to-end in_proj→core→out_proj vs independent double pipeline | rel_l2 1.4e-7 (out), ssm ~1e-7; conv state exact |
| full 2688-wide mixer core vs double oracle (chunk 2/4/128) | out_norm rel_l2 1.13e-7; ssm 1.03e-7; conv state 0 |
| prompt == split == per-token decode (CPU, small and full geometry) | 0 |
| conv_state after prompt == last K xBC rows, oldest first (HF cache layout) | exact |
| HF golden: CPU forward vs HF cached decode / fixed prompt | rel_l2 **1.66e-7 / 2.52e-7**, max_abs 8.3e-7 / 1.2e-6 |
| HF golden: CPU forward vs shipped prompt branch (buggy map) | rel_l2 **0.532** (asserted mismatch, documented) |
| HF golden: CPU core vs captured HF out_proj input / final states | 2.6e-7; conv 9.9e-8; ssm 2.9e-7 |
| HF golden: CUDA core vs captured HF out_proj input / states | **2.77e-7**; conv 0; ssm 6.5e-8 |
| GPU vs CPU: tiny T=1, T=7; full geometry T=1, T=17, carried state | out rel_l2 7.4e-8..1.70e-7; states 0..1.18e-7 |
| GPU prompt == GPU split [3,4]/[9,8] == GPU token-by-token decode | 0 (bitwise) |
| stage GPU vs CPU conv / scan / norm (full geometry, T=17) | rel_l2 6.4e-8 / 1.16e-7 / 1.57e-7 |
| reset_state_cuda | all zero |

The independent oracle is `hf_chunk_scan_ref` in `mamba2_test_support.hpp`: a line-by-line transcription of
`torch_forward`'s chunked SSD path (segment-sum decays, intra-chunk diagonal, inter-chunk state passing via
`decay_chunk`, D residual) in double precision, parameterised with either the correct or the shipped group map.
The CPU scan has no chunking at all, so agreement at chunk sizes 1, 4, 5, 13, 128 checks the chunked derivation.
The real-HF golden vectors come from `hf_mamba2_reference.py` (torch 2.16 CPU + transformers 4.56.1, `mamba_ssm`
stubbed only by the published `rms_norm_ref`, cached-path `.device`/`conv_kernel_size` plumbing patched in
temporary copies).  Regenerating is optional; the hex arrays are committed:

```
python tests/models/nemotron_h/hf_mamba2_reference.py \
    --model-dir "E:/迅雷下载/Nemotron-Labs-Cascade-3-30B-A3B"
```

Tiny golden fixture geometry: hidden 24, heads 4 × head_dim 4 (inter 16), dstate 8, groups 2, K=4, seq 5,
batch 2, chunk 4; conv_dim 48, projected 68.  `hf_mamba2_reference.py` prints the four HF cross-check numbers
above and writes `hf_mamba2_golden.inc`.

Bugs found and fixed by the tests during development (for context): the conv output initially used the state
before rolling in the current token (hand example caught it; fixed in CPU + CUDA + oracle), `selective_scan_cpu`
inside the core initially left `ScanArgs.batch/seq` at their default 1 (full-forward mismatch caught it), and the
CUDA test first passed host weight pointers to kernels (GPU illegal-access caught it; now uploaded via
`DevWeights`).

## Build & integration hooks

The hooks are in `cmake/model_libs.cmake` (`STRALITH_MODEL_NEMOTRON_H` block): `mamba2.cu` is a source of the
`model_nemotron_h` library and the two parity targets are registered as `nemotron_h_mamba2_parity_cpu` (CPU only) and
`nemotron_h_mamba2_parity_cuda` (CUDA).  The standalone path below still works without a CMake configure.

### 1. Standalone (no CMake configure)

```
pwsh tests/models/nemotron_h/build_standalone.ps1            # CPU + CUDA parity
pwsh tests/models/nemotron_h/build_standalone.ps1 -Bench     # + full-geometry micro-benchmark
pwsh tests/models/nemotron_h/build_standalone.ps1 -CpuOnly   # CPU only, no nvcc
```

The script uses `build-independent/dev` (MSVC + CUDA 13) if present, writes objects/exes to
`$env:TEMP\nemotron_mamba2_build`, never into the repository, and runs both binaries.  Equivalent manual steps
(what the script does): compile `mamba2_reference.cpp` and `mamba2_parity.cpp` with `cl /std:c++17 /O2 /EHsc`,
link; compile `mamba2.cu` with `nvcc -std=c++17 -O2 -arch=sm_120 -c`, compile `mamba2_parity.cpp` with
`/DMAMBA2_PARITY_CUDA`, link the two objects + reference with `nvcc -arch=sm_120`.  Include paths:
`src/models/nemotron_h/kernels` and `tests/models/nemotron_h`.

### 2. Model kernel library (as wired in `cmake/model_libs.cmake`)

```cmake
add_library(model_nemotron_h_kernels STATIC
  src/models/nemotron_h/kernels/mamba2.cu)
# add mamba2_reference.cpp only if the engine wants the CPU reference too; mamba2.cu does not need it.
set_target_properties(model_nemotron_h_kernels PROPERTIES
  CUDA_ARCHITECTURES ${STRALITH_CUDA_ARCH_A} CUDA_STANDARD 17 CXX_STANDARD 17)
target_include_directories(model_nemotron_h_kernels PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src/models/nemotron_h/kernels)
target_link_libraries(model_nemotron_h_kernels PUBLIC ${_gpu_runtime_target})   # CUDA::cudart_static; no Stralith libs
```

`mamba2.cu` includes only `mamba2_cuda.hpp` → `mamba2_reference.hpp`, `<cuda_runtime.h>` and the C++ standard
library.  Consumers `#include "mamba2_cuda.hpp"` and call
`stralith::models::nemotron_h::mamba2::mixer_cuda(...)` (see the API section below).  If the model module is
included from `cmake/model_libs.cmake` after CUDA setup, `${_gpu_runtime_target}` / `${_gpu_include_directories}`
/ `${STRALITH_CUDA_ARCH_A}` are available as they are for qwen4exp's kernel libraries.

### 3. Parity test targets (as wired in `cmake/model_libs.cmake`; separate CPU and CUDA executables)

```cmake
add_executable(nemotron_h_mamba2_parity_cpu
  tests/models/nemotron_h/mamba2_parity.cpp
  src/models/nemotron_h/kernels/mamba2_reference.cpp)
stralith_cpu_test(NAME nemotron_h_mamba2_parity_cpu COMMAND nemotron_h_mamba2_parity_cpu)
add_executable(nemotron_h_mamba2_parity_cuda
  tests/models/nemotron_h/mamba2_parity.cpp
  src/models/nemotron_h/kernels/mamba2_reference.cpp
  src/models/nemotron_h/kernels/mamba2.cu)
target_compile_definitions(nemotron_h_mamba2_parity_cuda PRIVATE MAMBA2_PARITY_CUDA)
target_include_directories(nemotron_h_mamba2_parity_cuda PRIVATE ${_gpu_include_directories})
target_link_libraries(nemotron_h_mamba2_parity_cuda PRIVATE ${_gpu_runtime_target})
stralith_gpu_test(NAME nemotron_h_mamba2_parity_cuda COMMAND nemotron_h_mamba2_parity_cuda)
set_tests_properties(nemotron_h_mamba2_parity_cuda PROPERTIES TIMEOUT 300)
# optional: set_tests_properties(... ENVIRONMENT "CTEST_...") or run `nemotron_h_mamba2_parity --bench` under the bench profile
```

Omit `mamba2.cu`, `MAMBA2_PARITY_CUDA`, the CUDA arch property and the `_gpu_*` bits for a CPU-only target
(the same test then reports 101 checks).  The test's optional `--bench` prints GPU timings.  If CUDA is built but
no device is visible, the CPU checks still run and the process exits 77 (`SKIP_RETURN_CODE 77` above marks the
ctest entry skipped).

No other CMake lists, registry, converter or shared source need changing for the kernels/tests themselves.

## API in one screen (for the engine)

```cpp
using namespace stralith::models::nemotron_h::mamba2;

Dims d = cascade3_30b();            // defaults are the real 2688/64x64/128/8/K4 geometry
MixerParams p;                      // F32 DEVICE pointers:
p.conv_weight = ...;                //   (conv_dim, K) = (6144,4), conv_weight[c*4+k] (k=0 oldest tap)
p.conv_bias = ...;                  //   (6144) or nullptr
p.dt_bias = ...; p.a_log = ...; p.d = ...;        // (64) each
p.norm_weight = ...;                //   (4096)
p.eps = 1e-5f;
MixerArgs a;
a.projected = in_proj_out;          // (B,T,10304) row views; a.projected_stride = 10304
a.conv_workspace = workspace;       // (B*T*6144) floats, required
a.out_norm = out_proj_in;           // (B,T,4096); a.out_stride = 4096
a.conv_state = conv_state;          // (B,6144,4) F32, in/out, zeroed for a fresh sequence
a.ssm_state = ssm_state;            // (B,64,64,128) F32, in/out (NOT [B,64,128,64])
a.batch = B; a.seq = T;             // T=1 is decode, T>1 prompt; B>1 supported
cudaError_t err = mixer_cuda(a, d, p, stream);
```

- Async on `stream`; no internal allocations or syncs; three kernel launches
  (`conv1d_silu_cuda` → `selective_scan_cuda` → `gated_rmsnorm_cuda`).
- Also exported: `reset_state_cuda(conv_state, ssm_state, batch, dims, stream)`, and the three stage launchers
  (`Conv1dArgs`, `ScanArgs`, `GatedNormArgs` in `mamba2_reference.hpp`) with explicit row strides if the engine
  wants to schedule/fuse stages itself.
- Caller supplies the GEMMs: `in_proj` → 10304-wide `projected`; `out_norm` (4096) → `out_proj`.  The CPU
  reference (`mamba2_forward_cpu`, `mixer_core_cpu`) is a verification oracle, not a fast path.
- Constraints: F32 weights/activations/state only; ordinary 4-byte alignment; distinct non-overlapping buffers
  (out_norm may not alias projected/workspace); `conv_kernel ≤ 8`, `dstate ≤ 1024`, `group_size ≤ 8192`;
  null/bad args return `cudaErrorInvalidValue`.
- Group map is `h / (nheads/ngroups)`; see the HF discrepancy note — do not copy `torch_forward`'s prompt branch
  group map.

## Reuse analysis: existing Stralith kernels

Looked at (qwen4exp model kernels, shared CUDA primitives, heads/routers):

| existing kernel | why it is not a drop-in for Mamba2 |
|---|---|
| `src/models/qwen4exp/kernels/native_gdn_preprocess.cu::conv_silu` (`native_gdn_conv_silu`) | Closest thing: 4-tap depthwise conv + SiLU, history `[channels,3]` oldest-first, weights `[channels,4]`.  But it has **no bias**, processes a **single token** only, fast-math sigmoid form, hard-coded 4 taps, returns raw+silu, and lives in the **qwen4exp** model kernel namespace/header; using it would couple nemotron_h to qwen4exp's pinned GDN operators.  We kept an independent copy with bias, K≤8, sequence loop, and the K-row HF cache state. |
| `src/models/qwen4exp/kernels/gdn_prompt.cu::conv_silu` / `gdn.cu` `ggml_ssm_conv` | Same GDN 4-tap conv helper fused into GDN prompt/verify pipelines; tied to GDN head/l2-norm layout, not a general `(batch, seq, conv_dim)` state API. |
| `src/models/qwen4exp/kernels/gdn.cu`, `native_gdn.cu`, `fused_gdn.cu`, `native_gdn_preprocess.cu`, `src/kernels/cuda/gdn_prompt.cu` | Gated delta rule (rank-1 update with beta, q/k L2 norm, state `(S,h_v,S)` with modulo head pairing).  Mamba2 is a diagonal scalar-decay SSM over per-head `(p,n)` with group-shared B/C and D skip; no shared recurrence.  Only style/conv-state-carry inspiration, not reusable. |
| `src/kernels/cuda/dense_ops.cu::rms_norm_rows` (`include/stralith/kernels/dense_ops.hpp`), `elementwise.cu::rms_norm_weighted` | Whole-row weighted RMSNorm (one group over all columns, no gate).  Mamba2 needs 8 groups of 512 over 4096 with `silu(z)` applied **before** the RMS statistic; cannot be expressed by these. |
| `src/kernels/cuda/elementwise.cu::silu_inplace` | Plain elementwise SiLU; Mamba2 fuses SiLU into conv output and gated norm.  Not reused. |
| head / router / attention / MoE kernels | no relevant operation. |

Conclusion: no existing Stralith kernel is reusable as-is; the closest (`native_gdn_preprocess.cu::conv_silu`)
was intentionally not linked so the new files stay independent and avoid a qwen4exp→nemotron_h dependency.  If
the project later wants one shared conv+SiLU primitive, that helper is the natural place to start (add bias,
K generic, sequence loop), but it would be a shared-kernel change outside this task's scope.

## Performance & limitations

Environment: RTX 5070 Ti (sm_120), CUDA 13.0.88, MSVC 14.44, `-O2`.  Full Cascade geometry (2688/64×64/128/8/K4),
batch 1, **mixer core only** (conv + scan + norm; in_proj/out_proj excluded), CUDA events, 20 warmup + 5 trials ×
(200 iters at T=1, 30 iters at T=128), min of trials.  Ranges are across four separate process runs:

| shape | conv1d+SiLU | selective scan | gated RMSNorm | mixer_cuda total |
|---|---|---|---|---|
| decode T=1 | 5.7–6.9 µs | 12.3–13.0 µs | 6.0–7.2 µs | **22.1–29.7 µs** (~34k–45k tok/s) |
| prompt T=128 | 28.5–28.7 µs | 653–818 µs | 7.3–13.3 µs | **693–871 µs** (~147k–185k tok/s) |

(An earlier single-event measurement showed T=1 scan 0.085 ms vs 0.015 ms; that was clock-ramp / launch-gap
noise on microsecond kernels — hence the min-of-5-trials after 20 warmups.  Totals still move ~25–35% between
processes, mostly on the microsecond-scale decode path; the prompt scan is the stable dominant term.)

Limitations / what a production path would change:
- **Naive scan.** One block per `(batch, head, head_dim)` (4096 blocks), 128 threads over `dstate`; each block
  reloads B/C for its head token and does two `__syncthreads()` per token.  It dominates prompt time
  (0.65 ms at T=128).  A production kernel would process `head_dim` (or several) per block, stage B/C once,
  use chunked SSD/tensor cores, and fuse conv+scan.
- **Conv kernel** is one thread per `(batch, conv_dim)` walking the sequence (24 blocks of 256 at full width), so
  prompt conv is latency/occupancy rather than bandwidth bound; decode ~7 µs.  Parallel-over-time plus a tiny
  state-update kernel is the obvious next step if conv matters after fusion.
- Three launches per `mixer_cuda`; at T=1 launch overhead is a visible share (~7 µs).  Fusing the three (or
  conv+scan at least) would cut decode latency.  No graphs/capture-specific code; works on any stream and is
  graph-capture friendly (no host sync/alloc).
- **F32 weights only** (no BF16/FP16 tensor-core path).  The small non-GEMM tensors (`conv_weight` 6144×4,
  `norm_weight` 4096, `dt_bias`/`A_log`/`D` 64 each) can be upcast once at load; in_proj/out_proj remain the
  engine's GEMM path.  A BF16-weight variant of conv/scan/norm would be needed if upcasting is unacceptable.
- **No in_proj/out_proj** in CUDA core by design; CPU reference includes them (with `use_bias=false` only).
- **No padding masks / var-length sequences** (`attention_mask`, `seq_idx`, chunked cu_seqlens) — one contiguous
  `(batch, seq)` stream per call; chunked prefill is done by carrying states across calls (tested).
- **Float32 state only**; no bf16 cache truncation, no beam reorder helpers (state is plain device memory).
- Limits: `conv_kernel ≤ 8`, `dstate ≤ 1024` (CUDA), `group_size ≤ 8192`; `ngroups`/`nheads` arbitrary with
  `nheads % ngroups == 0`.  `Dims::valid()` guards the shape relations; launchers return `cudaErrorInvalidValue`
  for nulls/limits.
- The CPU reference is correctness-first (double accumulators, scalar loops, vector allocations); it is not
  intended for runtime use.  The whole CPU test — including full-geometry T=5 mixer core and T=2 end-to-end
  forward — runs in ~1.2 s, so it is cheap as a verification oracle.

## Mini FAQ

- **Is `mixer_cuda` stable to call from the engine?**  Yes: signature `cudaError_t mixer_cuda(const MixerArgs&,
  const Dims&, const MixerParams&, cudaStream_t)`; it is what `tests/models/nemotron_h/mamba2_cuda_checks.hpp`
  exercises, including the real HF golden vectors.  Ask before changing the state layout — the engine was told
  `ssm_state (B, 64, 64, 128)`, `conv_state (B, 6144, 4)`.
- **Does `mamba2.cu` need `mamba2_reference.cpp`?**  No.  Only the CUDA runtime and the shared header types.
- **Can the engine use the tiny fixture geometry (hidden 128, heads 4 × 16, groups 2, dstate 8, K=4)?**
  Yes, any `Dims` meeting the relations; the golden `.inc` test already does hidden 24, heads 4 × 4, groups 2,
  dstate 8, K=4; note heads_per_group must be > 1 for a fixture to distinguish `h//hpg` from `h%ngroups`.
- **Why not use HF's `torch_forward` prompt branch as the oracle?**  Because it maps head→group with
  `h % ngroups` and disagrees with its own cached decode branch by 0.547 rel-L2; the fixed branch agrees to
  2.8e-7.  The oracle uses the fixed map and the test asserts the shipped branch differs.
