# Building and testing

`cmake --workflow --preset release` configures `build/` and builds every model into `bin/` and the server's Python
environment into `.venv` (the [README](../README.md)'s quick start). The rest of this page is for builds of your own:
some models, the tests, another generator. Windows: [platforms](platforms.md).

## What a build needs

The configure checks these before anything compiles, and stops with one line naming what is missing, what it found and
where to get it:

- nvcc of the CUDA version the release archives are built with (`CUDA_VERSION` in `.github/workflows/release.yml`, as
  major.minor) or newer. It is the one in `-DCMAKE_CUDA_COMPILER`, `CUDACXX`, `PATH`, `CUDA_PATH` or `/usr/local/cuda/bin`,
  in that order; with a Visual Studio generator, the toolkit of the toolset's `cuda=` or of `CUDA_PATH`, which needs its
  Visual Studio integration.
- A generator Stralith builds with: Ninja (with `ninja` on `PATH`; on Windows, inside the Visual Studio environment), Unix
  Makefiles, or Visual Studio 2022 or newer.
- GCC 13 or newer on Linux, MSVC 19.44 or newer on Windows. Clang is accepted as it is, untested.

`CMakePresets.json` needs CMake 3.30 or newer (it picks the host's preset file under `cmake/presets/`); a configure by hand
needs 3.24.

## The server's Python environment

The `python_env` target, part of every build, runs `uv sync --locked --inexact` in the source tree: `.venv` there gets the
packages `pyproject.toml` names at the versions `uv.lock` pins, and uv installs a Python 3.12+ when the machine has none.
`stralith serve` runs the server with that interpreter. Packages added to `.venv` by hand are left in place. The build runs it
again after `pyproject.toml` or `uv.lock` changes, or when `.venv` is deleted.

uv is the one on `PATH`, or `-DSTRALITH_UV=/path/to/uv`. Without one, the configure downloads the uv release
`cmake/python_env.cmake` pins into the build folder and checks it against its SHA256. `-DSTRALITH_PYTHON_ENV=OFF` leaves the
environment to you (`uv sync` by hand, as for a release archive). `uv sync --group test` adds what the tests need.

## The CUDA libraries

The CUDA runtime is linked into every program. cuBLAS and cuBLASLt are loaded on first use, through one table of the
functions Stralith calls (`cmake/cublas.cmake`, `src/platform/cublas_library.cpp`): Linux asks the system loader for
`libcublas.so.13` (`LD_LIBRARY_PATH`, then the toolkit's library folder, which a source build writes into each program
as its RUNPATH, then the loader's cache), Windows looks beside `stralith.exe` and in each `PATH` directory for
`cublas64_13.dll`. `-DSTRALITH_CUDA_RUNPATH=OFF` leaves the RUNPATH out, as the release archives do. A program therefore starts without them; `stralith doctor` reports whether they load, and a run that
needs them without them stops with one line saying how to install them. A call to a cuBLAS function the table does not
hold fails to link: add it to the list in `src/platform/cublas_library.cpp`.

## What is in the repository

- `src/`, `include/`: the engine (`stralith`, `stralith-bench`, `stralith-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Stralith uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/stralith/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## The generator

The release preset uses Ninja on Linux and Visual Studio on Windows. Its two steps also run alone, and take options:

```sh
cmake --preset release -DSTRALITH_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

By hand (on Windows from a Developer prompt, [platforms](platforms.md#building-on-windows)):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

By hand, build with Ninja (`-G Ninja`; `ninja-build` on Debian and Ubuntu). `cmake --build build` then runs one compile a CPU thread
(Ninja's default; `-j <n>` sets another number), and a compile starts as soon as a thread is free: the libraries compile side by
side.

With Unix Makefiles, what CMake picks on Linux when `-G` is left out, a library's sources wait until every library it links is
built, so threads sit idle: the same all-models build takes about a third longer at the same `-j`. There `cmake --build build -j`
without a number puts no limit on the compiles that run at once, and the build can use more memory than the machine has (a
compile takes up to about 1 GB); give the number, as in `cmake --build build -j 16`.

The generator is fixed when a build folder is first configured: to change it, configure into a new folder or delete the old one.

## Model backends

The build has one backend, `qwen4exp` (Qwen3.8-Flash-Next and Qwen4-35B-A3B). `-DSTRALITH_MODELS=qwen4exp` is the
default; an unknown id or an empty value stops the configure and names the valid ids. The value is kept in the build
folder's cache.

For single-configuration generators, Stralith defaults to `Release` when no build type is set. Pass `-DCMAKE_BUILD_TYPE=Debug` to build with debug settings.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `uv sync --group test`, then `.venv/bin/python -m pytest serve/tests -q`.
- Tokenizer parity: register `tokenizer_parity` with `-DSTRALITH_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

A tail over-read is a read past the last byte a tensor owns, and the driver hands out device memory in slabs, so a plain
`compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. `tools/run_sanitizer.sh`
runs a parity test under `--tool memcheck --padding 65536`, which puts a guard band after every allocation, and first
runs two controls that plant an over-read and must fault: without them a green run proves nothing. The sanitizer returns
the target's own exit status, so the gate reads the error count the sanitizer prints as well: a target that trips an
over-read and still exits 0 is not a pass.

`stralith-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
