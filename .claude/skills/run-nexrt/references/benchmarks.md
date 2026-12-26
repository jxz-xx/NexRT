# Testing and Measurements

Follow the repository-wide timing protocol in [docs/benchmarking.md](../../../../docs/benchmarking.md).

## Key Rules

- **Measure complete captured graphs:** Bracket `graph.replay()` with CUDA events rather than summing isolated kernel times (PDL overlap makes isolated durations non-additive).
- **TP aggregation:** Take `MAX` across all TP ranks per row, then `median` across rows. Never report rank 0 alone.
- **Separate warm and cold L2:** Explicitly note whether a 256 MiB L2 eviction ran outside the timed window before each replay.
- **Exclude setup and capture:** Keep weight loading, JIT compilation, graph capture, prefill, and one-time KV import outside steady-state decode timers.
- **Fixed-AL vs. natural throughput:** Label fixed acceptance length (`fixed-AL`) timings as kernel-only diagnostics. End-to-end speculative throughput must use real acceptance lengths (`AL = committed_tokens / verify_rounds`).
- **Verify correctness first:** Always confirm exit code `0`, sticky device status `0`, numerical/token parity, `0` CUDA Graph host nodes, and `0` `ptxas` register spills before reporting speed.
