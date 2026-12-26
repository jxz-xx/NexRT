# Contributing to NexRT

Thank you for your interest in contributing to NexRT. All code, comments, documentation, commit messages, and pull requests must be written in **English**.

## Code Checks

Run the repository checks from the root before opening a pull request:

```bash
python3 tools/check_repo_hygiene.py
python3 -m compileall -q nexrt tools
python3 -m pip install pre-commit
pre-commit install
pre-commit run --all-files
```

The pre-commit configuration pins Ruff (`ruff-check`, `ruff-format`), `clang-format`, and the local repository hygiene gate. Use 4-space indentation and a 100-column line target.

## Design Rules

- **Keep it a lean kernel library:** NexRT attaches to SGLang as a low-latency decode branch and does not implement prefill or custom HTTP servers. Live serving runs through SGLang directly — do **not** add standalone HTTP/socket servers, proxies, schedulers, or unrelated abstractions.
- **Keep model backends decoupled:** Each model lives under `nexrt/models/<model_name>/` with its own CUDA kernels and tests. Do not couple production kernels across models purely because the math looks similar.
- **One champion per site:** Ship a single verified production kernel per operator site. Do not commit experimental rollback arms, sweep harnesses, raw profiler dumps, compiled `.so` libraries, or checkpoint files.
- **Zero-host-node CUDA graphs:** Decode step/round graphs must avoid host callbacks and mid-round CPU synchronization.
- **Matched measurements:** Any performance claim in a PR or README must follow [docs/benchmarking.md](docs/benchmarking.md) (paired runs, TP rank-max medians, explicit cache state, and real acceptance length where claiming end-to-end throughput).

## Naming Conventions

- **Python:** `snake_case` for functions, attributes, and variables; `PascalCase` for classes; `UPPER_SNAKE_CASE` for module constants.
- **C++/CUDA:** `PascalCase` for types and exported `extern "C"` functions; `PascalCaseKernel` for `__global__` kernels; `snake_case` for local variables and device helpers; `kCamelCase` for compile-time constants; `UPPER_SNAKE_CASE` for macros.
- **Environment variables:** Prefix runtime overrides with `NEXRT_`.
- **Namespaces and files:** Use `snake_case` (`nexrt::...`). Preserve established abbreviations (`CP`, `FP8`, `MXFP4`, `GDN`, `SWA`, `CSA`, `HCA`, `NVLS`).

## License Headers

Keep the existing Apache-2.0 copyright and license header on all source files (`.py`, `.cu`, `.cuh`, `.sh`), and include it in new source files. Third-party code must live under a dedicated `vendor/` directory with its upstream `LICENSE` file and an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
