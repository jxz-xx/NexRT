# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Step time of the SGLang-pool decode (sgl_engine.py) across context lengths: hot back-to-back
replays of its step graph (5 rows x 40 replays after 5 warm-up replays, each row the maximum over
the TP ranks; the median row is reported), with the methodology of bench_step.py, which times the
BF16 decode (run it in a separate process for the matched baseline: each process holds one graph).

The weights are SGLang-shaped views of the BF16 engine's (tests/sgl_fixture.py; that engine is
built but never captured). The KV rows sit on a random permutation of the pool (page size 1,
SGLang's worst case for locality) unless BENCH_SCATTER=0. Contexts up to the real prompt length come
from a real-document chat prompt fed through the step (one budget-1 burst per token); longer
contexts repeat that real KV prefix (a timing fixture: the attention reads the same number of keys).
Timed replays decode on a record with a large budget, greedily or in the sampling modes of
BENCH_MODES (the sampling block of kernels/head/qwen3_5_35b_a3b_sgl_sampler_ctypes.cu):
  greedy | t1 (T = 1) | minp (T = 1, min_p 0.05) | topp (T = 1, top_p 0.95) |
  topk_topp (T = 1, top_k 20, top_p 0.8) | top20 (T = 1, 20 top log-probabilities) |
  all (T = 1, top_k 20, top_p 0.8, min_p 0.02, 20 top log-probabilities, 8 token ids)

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_bench_step
Env: BENCH_LENS (default 8192,32768,131072), BENCH_REAL (default 8192), BENCH_SCATTER (default 1),
BENCH_MODES (default greedy), OUT_JSON (optional results file).
"""

import json
import os

import torch

from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    STEP_WORDS,
    W_BUDGET,
    W_MAMBA,
    W_POS,
    W_REQ,
    W_SEED_LO,
    W_TEMPERATURE,
    W_TOKEN,
    SglDecodeEngine,
    _f32_bits,
)
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests.sgl_fixture import sglang_views

REQ, SLOT = 1, 1
MODES = {  # name -> (temperature, sampling block)
    "greedy": (0.0, {}),
    "t1": (1.0, {}),
    "minp": (1.0, dict(min_p=0.05)),
    "topp": (1.0, dict(top_p=0.95)),
    "topk_topp": (1.0, dict(top_k=20, top_p=0.8)),
    "top20": (1.0, dict(top_n=20)),
    "all": (1.0, dict(top_k=20, top_p=0.8, min_p=0.02, top_n=20, token_ids=list(range(8)))),
}


def main():
    rank, world, dev = rig.init()
    lens = [int(x) for x in os.environ.get("BENCH_LENS", "8192,32768,131072").split(",")]
    modes = os.environ.get("BENCH_MODES", "greedy").split(",")
    scatter = os.environ.get("BENCH_SCATTER", "1") != "0"
    stride = max(lens) + 512
    eng = rig.greedy_engine(rank, world, dev)  # the weights; its own graph is never captured
    model, _, _ = sglang_views(
        eng, rank, dev, torch.Generator().manual_seed(7), stride * 2 + 2, 2, 2, stride, scatter
    )
    sg = SglDecodeEngine(model, rank, world, dev)
    graph = sg.capture()
    n_real = int(os.environ.get("BENCH_REAL", "8192"))
    ids = [int(t) for t in build_real_prompt(n_real, rig.tokenizer())]
    rt = model.req_to_token[REQ]
    results, fed, last = [], 0, None
    for L in lens:
        real = L <= len(ids)
        if real:
            while fed < L:  # feed the prompt up to position L
                last = sg.burst(token=ids[fed], pos=fed, req=REQ, mamba_slot=SLOT, budget=1)[0][0]
                fed += 1
        else:  # repeat the real KV prefix up to L
            for ly in model.layers.values():
                if ly.linear:
                    continue
                for buf in (ly.k_buffer, ly.v_buffer):
                    w = fed
                    while w < L:
                        c = min(fed, L - w)
                        buf[rt[w : w + c].long()] = buf[rt[:c].long()]
                        w += c

        for mode in modes:
            temp, samp = MODES[mode]

            def at_context(L=L, tok=last, temp=temp, samp=samp):  # every row starts at context L
                words = [0] * STEP_WORDS
                words[W_TOKEN], words[W_POS], words[W_REQ], words[W_MAMBA] = tok, L, REQ, SLOT
                words[W_BUDGET] = 1 << 30
                words[W_TEMPERATURE], words[W_SEED_LO] = _f32_bits(temp), 12345
                sg._write_record(words)
                sg._write_samp(**samp)

            rows = rig.time_replays(graph, dev, before_row=at_context)
            torch.cuda.synchronize()
            sg.gen = sg.mirror.last_gen()  # raw replays bypassed burst(): resync the mirror count
            st = sg.status_max()
            results.append(
                {
                    "context": L,
                    "mode": mode,
                    "fixture": "real" if real else "repeated_kv",
                    "scatter": scatter,
                    "rows_us": rows,
                    "median_us": rows[2],
                    "status": st,
                }
            )
            if rank == 0:
                print(
                    f"[sgl-bench] S={L:>6} {mode:>9} ({'real prompt' if real else 'repeated KV'}, "
                    f"{'scattered' if scatter else 'contiguous'} rows): median {rows[2]:.1f} us/step "
                    f"= {1e6 / rows[2]:.0f} tok/s, rows {[round(r, 1) for r in rows]}, status {st}",
                    flush=True,
                )
        sg._write_samp()
    if rank == 0:
        gpu = torch.cuda.get_device_name(dev)
        print(f"[sgl-bench] {gpu}, torch {torch.__version__}, TP={world}, 1 graph", flush=True)
        if os.environ.get("OUT_JSON"):
            with open(os.environ["OUT_JSON"], "w") as f:
                json.dump({"gpu": gpu, "torch": torch.__version__, "results": results}, f, indent=1)
    rig.finish()


if __name__ == "__main__":
    main()
