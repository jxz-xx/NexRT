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

"""Step time of the bs=2 step graph (sgl_b2.py) and, in the same process, of the 1-row step graph:
hot back-to-back replays (5 rows x 40 replays after 5 warm-up replays, each row the maximum over
the TP ranks, the median row reported), the methodology of sgl_bench_step.py. The process holds
both graphs, as a server that decodes two requests at a time; compare the 1-row figure with
sgl_bench_step.py (one graph) for the cost of the second graph.

Fixture: two requests on scattered page-1 KV rows (SGLang's worst case for locality), each
prefilled through the 1-row step with its own chat prompt: build_real_prompt(BENCH_REAL) and a different
task on a different text (other_prompt, ~BENCH_REAL - 1536 tokens), so the two rows route like two
unrelated requests; longer contexts repeat the request's real KV prefix (a timing fixture: the
attention reads the same number of keys). Context pairs BENCH_PAIRS (L0:L1,...). Sampling: T = 1.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b2_bench
Env: BENCH_PAIRS (default 8192:8192,32768:32768,131072:131072,258048:258048,8192:258048),
BENCH_REAL (default 8192), BENCH_SKIP_BS1=1 (no 1-row timing), OUT_JSON (optional results file).
"""

import json
import os

import torch

from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt
from nexrt.models.qwen3_5_35b_a3b.sgl_b2 import SglB2Engine
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    STEP_WORDS,
    W_BUDGET,
    W_EMITTED,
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

REQS = (1, 2)
SLOTS = (1, 2)


def other_prompt(n, tok):
    """About n tokens of a different task on a different text than build_real_prompt's: the second half
    of the same real-text pool, asked for as a Python program -- so the two rows decode unrelated
    text."""
    from nexrt.models.qwen3_5_35b_a3b.real_prompts import _as_ids, _text_pool

    pool = _text_pool(max(64, n * 12))
    body = _as_ids(tok(pool[len(pool) // 2 :]))[: max(16, n - 64)]
    ask = "Write a Python program that indexes the following text and answers keyword queries:\n\n"
    return _as_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": ask + tok.decode(body)}],
            add_generation_prompt=True,
            tokenize=True,
        )
    )


def main():
    rank, world, dev = rig.init()
    pairs = [
        tuple(int(v) for v in p.split(":"))
        for p in os.environ.get(
            "BENCH_PAIRS", "8192:8192,32768:32768,131072:131072,258048:258048,8192:258048"
        ).split(",")
    ]
    longest = max(max(p) for p in pairs)
    stride = longest + 512
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(
        eng, rank, dev, torch.Generator().manual_seed(7), stride * 3 + 2, 3, 3, stride, True
    )
    sg = SglDecodeEngine(model, rank, world, dev, bs2=False)
    sg.b2 = SglB2Engine(sg, out_capacity=4096)
    sg.capture()  # both graphs
    n_real = int(os.environ.get("BENCH_REAL", "8192"))
    tok = rig.tokenizer()
    last, fed = [], {}
    for req, slot, n in ((REQS[0], SLOTS[0], n_real), (REQS[1], SLOTS[1], n_real - 1536)):
        ids = [
            int(t) for t in (build_real_prompt(n, tok) if req == REQS[0] else other_prompt(n, tok))
        ]
        t1 = None
        for p, t in enumerate(ids):  # the request's own real prompt through the 1-row step
            t1 = sg.burst(token=t, pos=p, req=req, mamba_slot=slot, budget=1)[0][0]
        last.append(t1)
        fed[req] = len(ids)
    rt = model.req_to_token
    attn = [ly for ly in model.layers.values() if not ly.linear]

    def fill(req, L):
        """KV rows 0 .. L - 1 of request req = its real prefix, repeated."""
        for ly in attn:
            for buf in (ly.k_buffer, ly.v_buffer):
                w = fed[req]
                while w < L:
                    c = min(fed[req], L - w)
                    buf[rt[req, w : w + c].long()] = buf[rt[req, :c].long()]
                    w += c

    b2 = sg.b2
    results = []
    filled = dict(fed)
    for L0, L1 in pairs:
        for req, L in ((REQS[0], L0), (REQS[1], L1)):
            if filled[req] < L + 256:
                fill(req, L + 256)
                filled[req] = L + 256

        def at_context(L0=L0, L1=L1):
            for n, (req, slot, L) in enumerate(((REQS[0], SLOTS[0], L0), (REQS[1], SLOTS[1], L1))):
                w = [0] * STEP_WORDS
                w[W_TOKEN], w[W_POS], w[W_REQ], w[W_MAMBA] = last[n], L, req, slot
                w[W_BUDGET], w[W_EMITTED] = 1 << 30, 2048 * n
                w[W_TEMPERATURE], w[W_SEED_LO] = _f32_bits(1.0), 12345 + n
                b2.rec[n].copy_(torch.tensor(w, dtype=torch.int32))

        rows = rig.time_replays(b2.graph, dev, before_row=at_context)
        torch.cuda.synchronize()
        st = max(b2.status_max(), sg.status_max())
        results.append(
            {"pair": [L0, L1], "graph": "bs2", "rows_us": rows, "median_us": rows[2], "status": st}
        )
        if rank == 0:
            print(
                f"[b2-bench] bs=2 ({L0:>6}, {L1:>6}): median {rows[2]:.1f} us/step "
                f"= {2e6 / rows[2]:.0f} tok/s, rows {[round(r, 1) for r in rows]}, status {st}",
                flush=True,
            )
    skip1 = os.environ.get("BENCH_SKIP_BS1", "0") == "1"
    for L in (
        [] if skip1 else sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    ):  # 1-row, same process
        if filled[REQS[0]] < L + 256:
            fill(REQS[0], L + 256)
            filled[REQS[0]] = L + 256

        def at_context1(L=L):
            w = [0] * STEP_WORDS
            w[W_TOKEN], w[W_POS], w[W_REQ], w[W_MAMBA] = last[0], L, REQS[0], SLOTS[0]
            w[W_BUDGET] = 1 << 30
            w[W_TEMPERATURE], w[W_SEED_LO] = _f32_bits(1.0), 12345
            sg._write_record(w)
            sg._write_samp()

        rows = rig.time_replays(sg.graph, dev, before_row=at_context1)
        torch.cuda.synchronize()
        sg.gen = sg.mirror.last_gen()
        st = sg.status_max()
        results.append(
            {"pair": [L], "graph": "bs1", "rows_us": rows, "median_us": rows[2], "status": st}
        )
        if rank == 0:
            print(
                f"[b2-bench] bs=1 ({L:>6}) with both graphs captured: median {rows[2]:.1f} us/step, "
                f"rows {[round(r, 1) for r in rows]}, status {st}",
                flush=True,
            )
    if rank == 0:
        gpu = torch.cuda.get_device_name(dev)
        print(f"[b2-bench] {gpu}, torch {torch.__version__}, TP={world}, 2 graphs", flush=True)
        if os.environ.get("OUT_JSON"):
            with open(os.environ["OUT_JSON"], "w") as f:
                json.dump({"gpu": gpu, "torch": torch.__version__, "results": results}, f, indent=1)
    rig.finish()


if __name__ == "__main__":
    main()
