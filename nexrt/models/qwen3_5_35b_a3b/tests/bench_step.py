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

"""1-batch step time across context lengths: hot back-to-back replays of the whole-step graph
(5 rows x 40 replays, each the maximum over the TP ranks; the median row is reported). Contexts up to
the real prompt length come from a real-document chat prompt fed through the step token by token
(real_prompts.py; build its pool with prep_english_docs.py); longer contexts repeat that real KV
prefix (a timing fixture: the attention reads the same number of keys).

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.bench_step
Env: BENCH_LENS (default 8192,16384,32768,65536,131072), BENCH_REAL (real prompt tokens, default
16384), OUT_JSON (optional results file).
"""

import json
import os

import torch

from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt
from nexrt.models.qwen3_5_35b_a3b.tests import rig


def main():
    rank, world, dev = rig.init()
    lens = [
        int(x) for x in os.environ.get("BENCH_LENS", "8192,16384,32768,65536,131072").split(",")
    ]
    eng = rig.greedy_engine(rank, world, dev)
    graph = eng.capture()
    ids = build_real_prompt(int(os.environ.get("BENCH_REAL", "16384")), rig.tokenizer())
    eng.reset()
    results, done = [], 0
    for L in lens:
        real = L <= len(ids)
        if real:
            while done < L:  # feed the prompt up to position L
                eng.slot[0] = ids[done]
                graph.replay()
                done += 1
            snap = int(eng.slot[0].item())
        else:  # repeat the real KV prefix up to L
            for b in eng.attn.values():
                for cache in (b.k_cache, b.v_cache):
                    w = len(ids)
                    while w < L:
                        c = min(len(ids), L - w)
                        cache[w : w + c].copy_(cache[:c])
                        w += c

        def at_context(L=L):
            eng.slot[1] = L  # every timed row starts at context L

        rows = rig.time_replays(graph, dev, before_row=at_context)
        st = eng.status_max()
        results.append(
            {
                "context": L,
                "fixture": "real" if real else "repeated_kv",
                "rows_us": rows,
                "median_us": rows[2],
                "status": st,
            }
        )
        if rank == 0:
            print(
                f"[bench] S={L:>6} ({'real prompt' if real else 'repeated KV'}): median "
                f"{rows[2]:.1f} us/step = {1e6 / rows[2]:.0f} tok/s, rows "
                f"{[round(r, 1) for r in rows]}, status {st}",
                flush=True,
            )
        if real:  # undo the timing replays' state drift before feeding further
            eng.slot[1] = L
            eng.slot[0] = snap
    if rank == 0:
        gpu = torch.cuda.get_device_name(dev)
        print(f"[bench] {gpu}, torch {torch.__version__}, TP={world}", flush=True)
        if os.environ.get("OUT_JSON"):
            with open(os.environ["OUT_JSON"], "w") as f:
                json.dump({"gpu": gpu, "torch": torch.__version__, "results": results}, f, indent=1)
    rig.finish()


if __name__ == "__main__":
    main()
