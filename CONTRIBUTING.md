# Contributing to WarpGrid

Thank you for your interest in contributing to WarpGrid! WarpGrid is a standalone, zero-Python C++20/GPU inference engine (CUDA, Apple Metal, ROCm, and Vulkan) built around a clean, dependency-minimal `Makefile`.

## Before You Start

- **Check existing issues and PRs** before opening a new one so we don't duplicate work.
- For larger features or architectural changes, open an issue first to align on design and scope.
- Keep PRs focused on a single concern (one bug fix, one optimization, or one feature per PR).

## Development Setup & Building

WarpGrid requires only a C++20 compiler, `make`, and the native GPU toolchain for your platform (CUDA Toolkit on Linux/NVIDIA, Xcode Command Line Tools on Apple Silicon, or ROCm/HIP on AMD Linux):

```bash
# Build warpgrid for the current platform (auto-detects macOS Metal / Linux CUDA / Linux ROCm)
make

# Run the platform test suite (host tests + GPU kernel tests)
make test

# Run host-only tests on machines without a GPU toolchain
make test-nocuda

# Run benchmark tooling tests
make bench-test
```

### Platform Notes

- **NVIDIA CUDA:** Override GPU architecture if needed, e.g. `make CUDA_ARCH=sm_121a` (DGX Spark GB10) or `CUDA_ARCH=sm_89`.
- **Apple Silicon:** Builds natively with Apple Metal (`make` and `make test`).
- **AMD ROCm:** Builds via `hipcc` (`make` and `make test`).

## Pull Request Process

1. **Fork and branch from `main`** (`git checkout -b fix/short-description` or `feat/short-description`).
2. **Keep runtime dependencies zero:** Do not introduce Python runtime dependencies or heavy build systems (CMake/Bazel) into the core inference binary.
3. **Add tests for your change:**
   - Logic, parsing, scheduling, and server changes belong in `tests/test_host.cpp`.
   - GPU kernel changes should include numerical parity / unit tests in the corresponding backend test target (`tests/test_metal_kernels`, `tests/test_cuda_gguf_kernels`, `tests/test_rocm_kernels`, etc.).
   - Verify `make test` (or `make test-nocuda` if you don't have local GPU hardware) passes cleanly before opening the PR.
4. **Open a Pull Request against `main`** with:
   - What changed and why.
   - Hardware, OS, and toolchain used to test (e.g., `Ubuntu 24.04, CUDA 13.5, RTX 5090` or `macOS 15, M4 Max`).
   - Before/after benchmarks for performance-related changes.
5. **Review:** All pull requests to `main` require maintainer approval (`@dpolistwm` or `@cglab-public`).

## Reporting Issues

When filing a bug report, please include:
- OS, CPU/GPU model, and driver / CUDA / ROCm / macOS version.
- Exact `make` command or binary release version.
- Model / quantization format and exact CLI flags used to reproduce.
- Full compiler output or runtime log snippet.

## License

By contributing to WarpGrid, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
