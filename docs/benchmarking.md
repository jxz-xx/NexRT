# Benchmarking Methodology

To keep NexRT performance numbers reproducible and comparable across runs and baselines, follow these measurement rules when evaluating any backend.

## 1. Measure Complete Graphs, Not Isolated Operators

- Report end-to-end **whole-step** (`BS=1`) or **whole-round** (speculative) CUDA Graph replay latency measured with CUDA events bracketing `graph.replay()`.
- Do **not** sum isolated kernel durations or CUPTI spans as a substitute for full-round time: PDL overlap and cross-rank launch skew make kernel sums non-additive.
- Isolated L2-warm kernel microbenchmarks are diagnostic only.

## 2. Aggregate Across TP Ranks with `MAX`

- For every timing row across `TP` workers, take the **maximum** across all ranks (`TP-rank-max`), then take the **median** across rows.
- Never report rank 0 alone as distributed step latency.

## 3. Keep L2 Cache Policy Explicit

- Report **warm** (back-to-back replay) and **cold** (explicit L2 eviction, e.g., zeroing a `256 MiB` scratch buffer outside the timed events) numbers separately.
- Exclude graph capture, checkpoint loading, prefill, and one-time KV import from decode-step timers — report those setup/handoff latencies separately.

## 4. Separate Fixed-AL Kernel Timing from Real Throughput

- **Fixed acceptance length (`fixed-AL`)** tests measure pure kernel/graph latency without acceptance variance. Clearly label them as fixed-AL.
- **End-to-end speculative throughput** claims must use **natural greedy or sampled acceptance** over real prompts with identical output budgets, reporting:
  - actual average acceptance length `AL = total_committed_tokens / total_verify_rounds`,
  - wall-clock decode throughput (`tok/s`), and
  - EOS / truncation rules (exclude post-EOS padding tokens from committed counts).

## 5. Correctness Before Speed

Every benchmark comparison must pass the backend's numerical and discrete parity checks (zero non-zero sticky device status words, clean cache commit, zero CUDA Graph host nodes, zero `ptxas` register spills) on the exact source revision being timed. Use paired runs (e.g., `ABBA` ordering on the same idle GPU node) whenever measuring incremental kernel changes.
