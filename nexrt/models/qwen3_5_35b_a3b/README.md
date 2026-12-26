# Qwen3.5-35B-A3B (BF16, 2×H100/H200, TP=2)

NexRT kernels for small-batch decoding of
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) with its **BF16 checkpoint** on
**two H100 GPUs (TP=2)**: a standalone 1-batch decoder, and decode steps that run inside SGLang on
its own weights and memory pools -- one request per step, two requests per step, or MTP M=4
speculative rounds. Each decode step is one whole-step CUDA graph: token ID in, token ID out. The
step reads the weights as stored in the checkpoint (no fold, no requantization), so a weight update
is a copy into the same tensors.

| per TP rank | |
| --- | --- |
| hidden size | 2048 |
| layers | 40: 30 GDN (linear attention) + 10 full attention, each followed by a MoE |
| attention query heads / KV heads | 8 / 1 (rank `r` owns KV head `r`) |
| GDN key / value heads (dim 128) | 8 / 16 |
| MoE | 256 experts, top-8, plus one shared expert; 256 of each expert's 512 intermediate rows |
| lm_head | vocabulary shard of 124160 rows |
| bytes read per step | 2.97 GB of weights + 63 MB GDN state + 10 KiB of KV per context token (3.11 GB at 8K) |

## Requirements

- **Hardware:** 2×NVIDIA H100 (sm_90a) with NVLink and NVLS multicast (the head's candidate
  exchange uses a multicast barrier).
- **Software:** CUDA Toolkit 12.9+ (tested with 13.0), Python 3.10+, PyTorch with
  `torch.distributed._symmetric_memory` (tested with 2.11), safetensors. The tests use transformers (tokenizer); `tests/vs_sglang.py`
  needs references from an SGLang server (tested with 0.5.15).
- **Weights:** the BF16 checkpoint in Hugging Face layout (`config.json`, sharded safetensors with
  `model.safetensors.index.json`, tokenizer). Each rank reads its own slices directly from it; there
  is no extraction step. A quantized checkpoint is rejected.

The kernels compile at first use with `nvcc` into `build/sm90a/` (`kernel_build.py`).

## Run

From the repository root:

```bash
export NEXRT_MODEL_DIR=/path/to/Qwen3.5-35B-A3B

# greedy generation from a prompt
torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.decode_engine \
    --chat --prompt "What is the capital of France?" --steps 64
```

`DecodeEngine` (`decode_engine.py`) is the API: `capture()` records the step graph, `prefill(ids,
graph)` feeds a prompt and seeds the `[token, S]` slot, `generate(graph, ...)` replays the graph
until EOS or the token budget, reading each token from a host-mapped mirror of the slot so the next
step is already queued. `head.set_sampling_config(temperature, top_p, top_k, seed)` changes the
sampler between requests (temperature 0 is greedy; top-k at most 28).

`prefill()` runs the prompt through the decode step one token at a time: exact (the decode
arithmetic itself), but slow for long prompts. A serving system that prefills with another engine
has to write each layer's state before seeding the slot: the KV caches `attn[L].k_cache` /
`v_cache` (`[positions, 256]` bf16, this rank's KV head) and the GDN states `gdn[L].conv_state4` /
`state_t`. The KV cache holds 256K + 1K positions per full-attention layer. To decode in place in
a serving engine's own pools instead, see the next section.

## Decoding in SGLang's own memory pools

`sgl_engine.py` runs the same decode step on **SGLang's tensors**: it owns no weights and no decode
state. Its kernels read SGLang's parameters as stored (separate `in_proj_qkv` / `in_proj_z` / `b` /
`a`, `A_log` fp32, `dt_bias` bf16, router and shared-expert gate as two tensors, bf16 norm weights
scaled by `1 + w` in-kernel, the vocabulary-parallel `embed_tokens` and `lm_head` shards), so an
in-place weight update in SGLang is seen by the next replay. It decodes in place in SGLang's pools:
the KV row of position `p` is `k_buffer[req_to_token[req, p]]` (any page size; page 1 scatters every
key), the GDN conv and recurrent states are the request's slot of SGLang's mamba pool. What it
writes is what SGLang's own decode writes for the same tokens, so SGLang can prefill a request,
hand it to NexRT for a burst of tokens, take it back, cache it in its radix tree and re-prefill the
next turn on top of it, with nothing converted in either direction.

One captured step graph serves every request: a 32-word device step record
(`kernels/common/sgl_step.cuh`) names the request (`req_pool_idx`, mamba slot) and carries the
feedback loop (token, position, budget, stop ids, `done`). `SglDecodeEngine.burst(token, pos, req,
mamba_slot, budget, temperature, seed, stop_ids)` decodes one request for up to `budget` tokens and
returns the tokens and their log-probabilities. The sampler is full-vocabulary: greedy, or exact
sampling from `softmax(logits / T)` by the Gumbel-max rule, with `log softmax(logits / T)` of the
sampled token (SGLang's default log-probability) and `log softmax(logits)` before the temperature
(`orig_logprobs`, SGLang's `SGLANG_RETURN_ORIGINAL_LOGPROB` variant). For R3 router replay the MoE
L1 records each step's 8 routed experts per layer, in descending score (`routed[n]`, the token step
`n` consumed). After a stop id or the budget the record is `done` and the remaining queued replays
write no KV row, no state and no output. The host reads each token one replay behind the device;
`burst(..., on_token=f)` lets it end the burst at a token (SGLang's per-step stop strings and stop
regexes): the replay already queued consumes that token too, and `consumed` reports how many tokens
the burst wrote into the KV rows and the GDN state (the returned tokens, plus one after such a stop),
so the caller can record a state that covers every returned token. `burst(..., should_yield=g)`
ends a burst early without a stop (e.g. when the caller's scheduler has messages waiting): after a
true `g(n)` no further replay is issued, the queued one delivers its token as a normal token, and the
burst ends in the decode convention, ready to resume.

Per burst, `burst(..., top_k, top_p, min_p, top_n, token_ids)` adds SGLang's sampling filters and
log-probability outputs in the same graph: top-k / top-p / min-p by SGLang's sort-based rule (the
draw is exact: the Gumbel-max winner over the kept prefix of the probability order is the prefix's
last token on the "front" of key records, so the kernel finds the front and, for top-k / top-p,
counts the tokens and mass ahead of each front token in a second round with exact integer sums),
up to 32 top log-probabilities and up to 32 token-id log-probabilities per token, both
log-probability variants. A request that asks for none of these runs the plain path (its own code).
`burst(..., min_new, min_new_ids)` (and the pair burst's rows) applies SGLang's min_new_tokens: while
the request owes tokens, its penalizer ids (eos / stop / additional-stop) are `-inf` for the draw and
both log-probabilities, on every sampler path; the owed count goes down in the step record.
A step whose front exceeds the kernel's capacity (not seen in the tests) ends the burst and the
host draws that token by the same rule (`host_draw`) from the logits the step left behind.

| block | kernel (`kernels/...`) | SGLang-tensor form of |
| --- | --- | --- |
| embed | `embed/..._sgl_embed` | `..._embed_gather`: the owner rank of the token's row pushes it to the other rank (LL inbox) |
| GDN | `linear_attn/..._sgl_linear_front` | `..._bf16_linear_front`: four projection tensors, conv state `[slots, 4096, 3]` |
| | `linear_attn/..._sgl_linear_recurrent` | `..._linear_recurrent_core`: state at the request's mamba slot |
| attention | `full_attn/..._sgl_qkv` | `..._bf16_qkv`: K/V written at `req_to_token[req, S]` |
| | `full_attn/..._sgl_norm_rope` | `..._norm_rope`: RoPE angle `S`, K row through `req_to_token` |
| | `full_attn/..._sgl_attn_gather` | `..._attn_fd2_wgmma`: the second warpgroup gathers each split's key rows through `req_to_token` with cp.async into the same swizzled tiles (one 512-byte row per warp instruction) |
| MoE | `moe/..._sgl_moe` | router gate and L1 of `..._bf16_moe` (router and shared-expert gate as two tensors); the L1 records the routed experts |
| head | `head/..._sgl_sampler` | full-vocabulary sampler, both log-probabilities, step-record update; top-k / top-p / min-p, top-N and token-id log-probabilities |

The o_projs, the MoE L2, the final norm and the lm_head GEMV are the BF16 kernels above: their
inputs are already SGLang's tensors as stored. With the same inputs every SGLang-tensor kernel is
bit-identical to the kernel it replaces (`tests/sgl_parity.py`).

### One step per SGLang iteration

`SglDecodeEngine.step_batch(reqs, ...)` runs one decode step of each request of an SGLang decode
batch on the current stream without waiting for the device, as SGLang's overlap scheduler expects:
the input tokens and mamba slots are read on the device from SGLang's tensors, the sampled tokens
and log-probabilities are written to device tensors SGLang copies with the step, the routed experts
(R3) go straight into SGLang's pinned host table at the step's KV slot, and on the steps whose length
is a multiple of the track interval the request's GDN states are copied to its mamba track slot (the
prefix cache). A step failure surfaces at a later `step_batch` call through a pinned error word.

### Two requests in one step (bs=2)

`SglDecodeEngine(..., bs2=True)` also captures the bs=2 step graph (`sgl_b2.py`): `step_batch`
sends a batch of exactly two requests with plain sampling (greedy, or a temperature without top-k /
top-p / min-p, no top-N or token-id log-probabilities) there, and runs any other batch through the
1-row graph one request after another. The two requests run side by side, each at its own position
and context length in its own KV rows and mamba slot; the weights are streamed once for both.

| block | kernel (`kernels/...`) | two-row form |
| --- | --- | --- |
| embed, head | `embed/..._sgl_m4_embed`, `head/..._sgl_m4_head` | the four-row kernels of the MTP verify (rows 2, 3 unused) |
| GDN | `linear_attn/..._sgl_bm_gdn` (M = 2) | front: the 1-row ring projection with both rows (`common/sgl_bm_ring_gemv.cuh`: the normed inputs in fp32 registers, one weight row per pass); recurrence: a warp per four value columns of one request, its state rows loaded before the PDL wait |
| | `linear_attn/..._sgl_bm_linear_o_proj` (M = 2) | gated RMSNorm + out_proj of both rows, one LL packet per row for both (`common/sgl_bm_oproj_ll.cuh`) |
| attention | `full_attn/..._sgl_bm_attn` (M = 2) | QKV ring, q/k norm-RoPE per request, split-KV attention over both requests' 64-key tiles (the 132 splits shared in proportion to the context lengths) |
| | `full_attn/..._sgl_bm_attn_o_proj` (M = 2) | sigmoid gate + o_proj of both rows |
| MoE | `moe/..._sgl_b2_moe` | router gate (a warp per router row and request); L1 / L2 on the union of the two requests' experts (the M=4 tensor-core forms), each L1 / L2 CTA building the route plan from the logits |
| sampler | `head/..._sgl_bm_sampler` (M = 2) | the 1-row plain sampler for both rows in one launch (one source for M = 2..4) |

Per request the projections, o_projs, router logits, GDN recurrence, norm-RoPE and sampler are
bit-identical to the 1-row kernels (`tests/sgl_b2_kernels_test.py`); the MoE, the attention split
and the four-row head round differently, so a request's tokens can differ from its 1-row run at
near-ties (`tests/sgl_b2_test.py` compares both, teacher-forced).

`SglB2Engine.burst_pair` runs the same graph as a burst of both requests (the bs=2 form of `burst`):
the step records advance on the device (budget, stop ids, done), two host mirrors publish them after
every step for host stops and early ends, and the burst ends when either request ends. It is
bitwise the same number of `step_batch` steps (`tests/sgl_b2_test.py`).

### Three requests in one step (bs=3)

`SglDecodeEngine(..., bs3=True)` also captures the bs=3 step graph (`sgl_b3.py`): `step_batch` sends
a batch of exactly three plain-sampling requests there (the server's step mode). The three requests
run side by side, each at its own position and context length in its own KV rows and mamba slot; the
weights are streamed once for all three.

| block | kernel (`kernels/...`) | three-row form |
| --- | --- | --- |
| embed, head | `embed/..._sgl_m4_embed`, `head/..._sgl_m4_head` | the four-row kernels of the MTP verify (row 3 unused) |
| GDN | `linear_attn/..._sgl_bm_gdn` (M = 3) | front: the 1-row ring projection with the three rows (`common/sgl_bm_ring_gemv.cuh`: the normed inputs as packed bf16 in registers, the weight rows in pairs); recurrence: a warp per four value columns of one request, its state rows loaded before the PDL wait |
| | `linear_attn/..._sgl_bm_linear_o_proj` (M = 3) | gated RMSNorm + out_proj of the three rows, three LL packets per warp's two rows (`common/sgl_bm_oproj_ll.cuh`) |
| attention | `full_attn/..._sgl_bm_attn` (M = 3) | QKV ring, q/k norm-RoPE per request, split-KV attention over the three requests' 64-key tiles (the 132 splits shared in proportion to the context lengths) |
| | `full_attn/..._sgl_bm_attn_o_proj` (M = 3) | sigmoid gate + o_proj of the three rows |
| MoE | `moe/..._sgl_b3_moe` | router gate (a warp per router row and request); L1: small CTAs per (expert, 4 h rows), the weights straight into registers, each expert streamed once for every request that chose it; L2: the four-row-geometry L2 on the union of the three requests' experts in request order, each lane streaming its own weights through an 8-tile register ring |
| sampler | `head/..._sgl_bm_sampler` (M = 3) | the 1-row plain sampler for the three rows in one launch |

Per request the projections, o_projs, router logits, MoE L1, GDN recurrence, norm-RoPE and sampler
are bit-identical to the 1-row kernels, and so is the MoE L2 unless the request shares an expert with
an earlier request of the batch (`tests/sgl_b3_kernels_test.py`); the attention split and the
four-row head round differently, so a request's tokens can differ from its 1-row run at near-ties
(`tests/sgl_b3_test.py` compares both, teacher-forced).

### Four requests in one step (bs=4)

`SglDecodeEngine(..., bs4=True)` also captures the bs=4 step graph (`sgl_b4.py`): `step_batch` sends
a batch of exactly four plain-sampling requests there. The kernels are the bs=3 ones widened to four
rows, with every row of the four-row embed and head live:

| block | kernel (`kernels/...`) | four-row form |
| --- | --- | --- |
| embed, head | `embed/..._sgl_m4_embed`, `head/..._sgl_m4_head` | the four-row kernels of the MTP verify |
| GDN | `linear_attn/..._sgl_bm_gdn` (M = 4) | front: the 1-row ring projection with the four rows (`common/sgl_bm_ring_gemv.cuh`: the normed inputs in shared memory, read per use; the weight rows in pairs); recurrence: a warp per four value columns of one request |
| | `linear_attn/..._sgl_bm_linear_o_proj` (M = 4) | gated RMSNorm + out_proj of the four rows, four LL packets per warp's two rows (`common/sgl_bm_oproj_ll.cuh`) |
| attention | `full_attn/..._sgl_bm_attn` (M = 4) | QKV ring, q/k norm-RoPE per request, split-KV attention over the four requests' 64-key tiles (up to 32 M = 128 tiles per split, so four 257K contexts fit the 132 splits) |
| | `full_attn/..._sgl_bm_attn_o_proj` (M = 4) | sigmoid gate + o_proj of the four rows |
| MoE | `moe/..._sgl_b4_moe` | router gate and L2 as bs=3 with four rows; L1: two persistent CTAs per SM walking (4 h rows x expert) items with two register buffers (the next item's weights load during the current item's dots) |
| sampler | `head/..._sgl_bm_sampler` (M = 4) | the 1-row plain sampler for the four rows in one launch |

The numerics are bs=3's: per request bit-identical to the 1-row kernels except the attention split,
the four-row head and the MoE L2 of a request sharing an expert with an earlier one
(`tests/sgl_b4_kernels_test.py`, `tests/sgl_b4_test.py`). A process that captures the bs=4 graph
holds four step graphs, and that alone makes the other three slower by up to 1.7% (the 1-row step
+13 / +29 / +25 µs at 8K / 64K / 128K); `--nexrt-max-running-requests 3` keeps three graphs.

### MTP M=4 rounds

`sgl_mtp.SglMtpEngine` runs SGLang's speculative-decoding round (spec v2, top-k 1, 3 steps, 4 draft
tokens) with NexRT kernels in one CUDA graph, on the checkpoint's MTP block (`mtp.*`) and SGLang's
draft KV pool: two 1-row draft steps, the target's 40 layers on the four rows `[v, d1, d2, d3]`
(the `..._sgl_m4_*` kernels: GDN states of the four positions in a ring, the slot committed after
the acceptance), the four-row lm_head and the verify sampler (acceptance, the next token, both
log-probabilities, top-k / top-p / min-p and top-N / token-id log-probabilities), then the draft
extension that seeds the next round. `step_batch` runs one round per request of an SGLang spec-v2
decode batch, without waiting for the device; R3 records the target's routed experts of the
committed positions.

### Prebuilt kernels

`python3 -m nexrt.models.qwen3_5_35b_a3b.prebuild_sgl_kernels` builds every library the SGLang-pool engines load
into `build/sm90a/` (nvcc, no GPU; `--check` only verifies them). With `NEXRT_KERNELS_PREBUILT=1`
the engines load those libraries as they are -- no nvcc and no source-freshness check at serving
time -- and fail if one is missing.

### Serving through SGLang

The SGLang side uses an optional `--decode-backend nexrt` integration in SGLang (note: standalone
`DecodeEngine` above requires no SGLang server; live in-process serving requires an SGLang build
that exposes `--decode-backend nexrt`). When that integration is present, launch the server with
`--tp 2 --decode-backend nexrt --nexrt-path <this checkout>`. NexRT then decodes running batches
of at most `--nexrt-max-running-requests` requests; larger batches and requests whose options
NexRT does not support stay on SGLang's native decode path.

| server flags | NexRT path |
| --- | --- |
| (default) | bursts of `--nexrt-burst-tokens` tokens per request (`burst`); with `--nexrt-max-running-requests 2` or more, two plain-sampling requests burst side by side on the bs=2 graph (`burst_pair`) |
| `--mamba-scheduler-strategy extra_buffer --page-size 64` | one step per scheduler iteration (`step_batch`); with `--nexrt-max-running-requests 2` or more, two plain-sampling requests share the bs=2 graph, with 3 or more three share the bs=3 graph, with 4 or more four share the bs=4 graph |
| the above, `--speculative-algorithm NEXTN` and `SGLANG_ENABLE_SPEC_V2=1` | MTP M=4 rounds |

## Kernels

Every kernel follows the same programmatic-dependent-launch contract (`kernels/common/pdl.cuh`):
it loads its weights before waiting on its predecessor, so each kernel's weight stream overlaps the
previous kernel. The cross-rank reduces (GDN and attention o_proj, MoE L2) use LL peer inboxes in
symmetric memory: 8-byte `[value | tag]` packets with no fence or arrival counter, summed in a fixed
order (bit-identical on both ranks), with the residual add fused in.

| block | kernel (`kernels/...`) | what it does |
| --- | --- | --- |
| embed | `embed/..._embed_gather` | the slot's token row of the replicated embedding |
| GDN | `linear_attn/..._bf16_linear_front` | input RMSNorm + in_proj qkv/z/b/a (6176 rows) + conv + SiLU + gates; rows bulk-copied into a 136 KiB shared-memory ring (`common/bf16_ring_gemv.cuh`), the first 24 per CTA before the PDL wait |
| | `linear_attn/..._linear_recurrent_core` | gated delta-rule recurrence of 16 heads, state in place |
| | `linear_attn/..._bf16_linear_o_proj` | gated RMSNorm + out_proj + LL reduce + residual (`common/bf16_oproj_ll.cuh`) |
| attention | `full_attn/..._bf16_qkv` | input RMSNorm + QKV (4608 rows, same ring); K/V written at the slot's position |
| | `full_attn/..._norm_rope` | q/k RMSNorm + partial RoPE (64 of 256 dims) |
| | `full_attn/..._attn_fd2_wgmma` | split-KV attention, 8 query heads on one KV head: 132 CTAs of whole 64-key tiles, TMA + WGMMA, history tiles copied before the PDL wait; grid-barrier combine |
| | `full_attn/..._bf16_attn_o_proj` | sigmoid gate + o_proj + LL reduce + residual |
| MoE | `moe/..._bf16_moe` | router gate (one warp per row, post-attention RMSNorm fused); L1 gate/up + SwiGLU (288 CTAs, 32 KiB bulk copies, the router top-8 recomputed in-kernel); L2 down + LL reduce + residual (W2 tiles copied in the prologue) |
| head | `head/..._bf16_lmhead` | final RMSNorm; every logit of the shard (one CTA per row) |
| | `head/..._lmhead_topk` | per-rank top-k candidates, cross-rank exchange through a multicast barrier |
| | `head/..._lmhead_sampler` | greedy or top-k / top-p sampling; writes `[token, S + 1]` |
| | `util/..._ctl_mirror` | publishes the slot to host-mapped memory (the step's last node) |

A step is 257 kernel launches in one graph. All logits of the shard are kept in
`head.logits` (fp32) after every step, for log-probabilities.

## Tests and benchmarks

All run from the repository root with `NEXRT_MODEL_DIR` set. `real_prompts.py` builds
deterministic real-document chat prompts from a local English pool: create it once with
`python3 -m nexrt.models.qwen3_5_35b_a3b.prep_english_docs --src /path/to/sharegpt.json` (written to
`nexrt/models/qwen3_5_35b_a3b/data_en/`, not tracked).

```bash
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.build_sweep           # compile + dlopen every kernel
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.ring_stress           # ring load-order race test (1 GPU, no weights)
T="torchrun --standalone --nproc_per_node=2 -m"
$T nexrt.models.qwen3_5_35b_a3b.tests.smoke                         # eager == graph tokens, generate(), EOS stop
$T nexrt.models.qwen3_5_35b_a3b.tests.determinism                   # bitwise state + logits, run to run
DET_OUT=/tmp/det.pt $T nexrt.models.qwen3_5_35b_a3b.tests.determinism && \
DET_REF=/tmp/det.pt $T nexrt.models.qwen3_5_35b_a3b.tests.determinism   # ... and process to process
$T nexrt.models.qwen3_5_35b_a3b.tests.bench_step                    # step time, 8K..128K context
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_parity                    # SGLang-pool decode == BF16 decode, bitwise
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_sampler_test              # SGLang-pool sampler vs the host rule
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_step_test                 # step_batch == bursts, bitwise
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_mtp_test                  # MTP rounds vs the 1-row stream, round time
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_kernels_test   # bs=2 kernels vs the 1-row kernels (1 GPU)
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_test                   # bs=2 step vs the 1-row step, teacher-forced
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_bench_step                # SGLang-pool step time (scattered KV rows)
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_bench                  # bs=2 step time (and the 1-row step beside it)
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b3_kernels_test   # bs=3 kernels vs the 1-row kernels (1 GPU)
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b3_test                   # bs=3 step vs the 1-row step, teacher-forced
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b3_bench                  # bs=3 step time (bs=2 and 1-row beside it)
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b4_kernels_test   # bs=4 kernels vs the 1-row kernels (1 GPU)
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b4_test                   # bs=4 step vs the 1-row step, teacher-forced
$T nexrt.models.qwen3_5_35b_a3b.tests.sgl_b4_bench                  # bs=4 step time (bs=3, bs=2, 1-row beside it)

# accuracy against SGLang on the same checkpoint (server: --tp 2 --disable-radix-cache)
python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sglang_reference --port 31455 --out ref.json
REF_JSON=ref.json $T nexrt.models.qwen3_5_35b_a3b.tests.vs_sglang
```

## Results

### Step time

`tests/bench_step.py` on 2×H100 80GB HBM3 (SM 1980 MHz, memory 2619 MHz, PyTorch 2.11.0+cu130,
CUDA 13.0): hot back-to-back replays of the step graph, the maximum over the two ranks, median of
5 rows of 40 steps. 8K is a real prompt fed through the step; 32K and 128K repeat its KV (the
attention reads the same number of keys). Bandwidth use is bytes read per rank per step over the
step time, against H100's 3.35 TB/s.

| context | µs per step | tokens/s (1 per step) | bytes per rank per step | bandwidth use |
| --- | ---: | ---: | ---: | ---: |
| 8K | 1544.9 | 647 | 3.11 GB | 60% |
| 32K | 1634.7 | 612 | 3.37 GB | 62% |
| 128K | 1949.1 | 513 | 4.37 GB | 67% |

### SGLang-pool steps

`tests/sgl_bench_step.py` (1-row step, one graph), `tests/sgl_b2_bench.py` (bs=2 step, two different
real-document requests, with the 1-row graph captured beside it) and `tests/sgl_mtp_test.py` (MTP
round) on 2×H100 80GB HBM3, PyTorch 2.11.0+cu130, CUDA 13.0: hot back-to-back replays, the maximum
over the two ranks, median of 5 rows of 40 replays; SGLang's page-1 KV layout (every key row
scattered), temperature 1. 8K is a real prompt fed through the step; longer contexts repeat its KV.

| context (per request) | 1-row step | bs=2 step (2 tokens) | two 1-row steps |
| --- | ---: | ---: | ---: |
| 8K | 1551.9 µs | 2115.0 µs | 3103.8 µs |
| 32K | 1648.6 µs | 2305.6 µs | 3297.2 µs |
| 128K | 1976.4 µs | 2953.4 µs | 3952.8 µs |
| 252K | 2398.2 µs | 3802.2 µs | 4796.4 µs |
| 8K + 252K | | 2980.7 µs | 3950.1 µs |

`tests/sgl_b3_bench.py` (bs=3 step, three different real-document requests, with the bs=2 and 1-row
graphs captured beside it, as a server with `--nexrt-max-running-requests 3`), same protocol; the last
column is the sum of the same run's bs=2 step (the first two requests) and 1-row step (the third):

| context (per request) | bs=3 step (3 tokens) | bs=2 step + 1-row step |
| --- | ---: | ---: |
| 8K | 2640.7 µs | 3689.3 µs |
| 64K | 3250.2 µs | 4297.8 µs |
| 128K | 3899.1 µs | 4929.6 µs |
| 8K + 64K + 128K | 3273.7 µs | 4317.6 µs |

`tests/sgl_b4_bench.py` (bs=4 step, four different real-document requests, with the bs=3, bs=2 and
1-row graphs captured beside it, as a server with `--nexrt-max-running-requests 4`), same protocol;
the last column is the sum of the same run's bs=3 step (the first three requests) and 1-row step (the
fourth request's context):

| context (per request) | bs=4 step (4 tokens) | bs=3 step + 1-row step |
| --- | ---: | ---: |
| 8K | 3089.5 µs | 4249.2 µs |
| 64K | 3882.3 µs | 5049.1 µs |
| 128K | 4748.3 µs | 5929.8 µs |
| 8K + 32K + 64K + 128K | 3799.4 µs | 4994.6 µs |

With the four graphs captured the 1-row step takes 1566.0 µs at 8K (1554.6 µs with three graphs).

With the bs=2 graph captured the 1-row step is unchanged (1552.8 µs at 8K). An MTP M=4 round at a
fixed acceptance length of 3 takes 3712.1 µs at a 600-token context, 1237.4 µs per token against the
1-row step's 1554.9 µs.

### Accuracy

`tests/vs_sglang.py` against SGLang 0.5.15 on the same checkpoint (TP=2, greedy, 64 output tokens,
teacher-forced on SGLang's tokens; real-document chat prompts from `real_prompts.py`):

| prompt | argmax agreement | mean / max \|Δ logprob\| of SGLang's token | mean KL (SGLang top-20) | free-run first divergence |
| --- | ---: | ---: | ---: | ---: |
| short chat (17 tokens) | 64/64 | 0.008 / 0.11 | 1.8e-3 | none |
| 2048 tokens | 64/64 | 0.009 / 0.18 | 9.8e-4 | none |
| 8192 tokens | 63/64 | 0.019 / 0.57 | 3.9e-3 | step 48 |
| 16384 tokens | 63/64 | 0.017 / 0.14 | 1.8e-3 | step 29 |

Both disagreements are near-ties in both engines: the top-2 logprob gap is 0.25 in SGLang and 0.75
(8192) or 0 (16384) here, a few bf16 rounding steps of the logits. The free runs diverge exactly
there. The prompt is fed token by token here and prefilled in chunks by SGLang, so the two KV
caches already differ by rounding.

`tests/determinism.py`: per-step checksums of every layer's state and the head logits are identical
across two runs in one process and across two processes (512-token prompt), and
`tests/ring_stress.py` reports 0 of 5000 contended runs differing from the quiet reference.
