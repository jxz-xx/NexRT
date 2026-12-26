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

"""Step time of the bs=4 step graph (sgl_b4.py) and, in the same process, of the bs=3, bs=2 and 1-row
step graphs: hot back-to-back replays (5 rows x 40 replays after 5 warm-up replays, each row the
maximum over the TP ranks, the median row reported), the methodology of sgl_bench_step.py. The
process holds the four graphs, as a server that decodes up to four requests at a time.

Fixture (sgl_b3_bench's): four requests on scattered page-1 KV rows (SGLang's worst case for
locality), each prefilled through the 1-row step with its own chat prompt --
build_real_prompt(BENCH_REAL) and three different tasks on different parts of the text pool
(~BENCH_REAL - 1536 tokens), so the rows route like unrelated requests; longer contexts repeat the
request's real KV prefix (a timing fixture: the attention reads the same number of keys). Context
quadruples BENCH_QUADS (L0:L1:L2:L3,...); bs=3 runs requests 0..2 at (L0, L1, L2), bs=2 requests 0,
1 at (L0, L1), the 1-row graph request 0 at L0. Sampling: T = 1.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_b4_bench
Env: BENCH_QUADS (default 8192:8192:8192:8192,65536:65536:65536:65536,
131072:131072:131072:131072,8192:32768:65536:131072), BENCH_REAL (default 8192), BENCH_SKIP_SMALL=1
(no bs=3 / bs=2 / 1-row timing), OUT_JSON (optional results file).
"""

import json
import os

import torch

from nexrt.models.qwen3_5_35b_a3b.real_prompts import _as_ids, _text_pool, build_real_prompt
from nexrt.models.qwen3_5_35b_a3b.sgl_b2 import SglB2Engine
from nexrt.models.qwen3_5_35b_a3b.sgl_b3 import SglB3Engine
from nexrt.models.qwen3_5_35b_a3b.sgl_b4 import SglB4Engine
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

REQS = (1, 2, 3, 4)
SLOTS = (1, 2, 3, 4)
ASKS = (
    None,  # request 0: build_real_prompt
    "Write a Python program that indexes the following text and answers keyword queries:\n\n",
    "Translate the following text into French, then list its five most important claims:\n\n",
    "Summarize the following text as a table of its people, places and dates:\n\n",
)


def other_prompt(n, tok, k):
    """About n tokens of task k (1..3) on part k of the real-text pool: unrelated to request 0's."""
    pool = _text_pool(max(64, n * 16))
    body = _as_ids(tok(pool[k * len(pool) // 4 :]))[: max(16, n - 64)]
    return _as_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": ASKS[k] + tok.decode(body)}],
            add_generation_prompt=True,
            tokenize=True,
        )
    )


def main():
    rank, world, dev = rig.init()
    triples = [
        tuple(int(v) for v in p.split(":"))
        for p in os.environ.get(
            "BENCH_QUADS",
            "8192:8192:8192:8192,65536:65536:65536:65536,131072:131072:131072:131072,"
            "8192:32768:65536:131072",
        ).split(",")
    ]
    stride = max(max(t) for t in triples) + 512
    eng = rig.greedy_engine(rank, world, dev)
    model, conv, temporal = sglang_views(
        eng, rank, dev, torch.Generator().manual_seed(7), stride * 5 + 2, 5, 5, stride, True
    )
    sg = SglDecodeEngine(model, rank, world, dev, bs2=False)
    sg.b2 = SglB2Engine(sg, out_capacity=4096)
    sg.b3 = SglB3Engine(sg, out_capacity=4096)
    sg.b4 = SglB4Engine(sg, out_capacity=4096)
    sg.capture()  # the four graphs
    n_real = int(os.environ.get("BENCH_REAL", "8192"))
    tok = rig.tokenizer()
    last, fed = [], {}
    for k, (req, slot) in enumerate(zip(REQS, SLOTS)):
        n = n_real if k == 0 else n_real - 1536
        ids = [int(t) for t in (build_real_prompt(n, tok) if k == 0 else other_prompt(n, tok, k))]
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

    def record(n, L):
        w = [0] * STEP_WORDS
        w[W_TOKEN], w[W_POS], w[W_REQ], w[W_MAMBA] = last[n], L, REQS[n], SLOTS[n]
        w[W_BUDGET], w[W_EMITTED] = 1 << 30, 1024 * n  # 1024 output slots per row
        w[W_TEMPERATURE], w[W_SEED_LO] = _f32_bits(1.0), 12345 + n
        return torch.tensor(w, dtype=torch.int32)

    def at_bs1(L):
        w = record(0, L)
        w[W_EMITTED] = 0
        sg._write_record(w.tolist())
        sg._write_samp()

    results = []
    filled = dict(fed)
    skip = os.environ.get("BENCH_SKIP_SMALL", "0") == "1"
    for trip in triples:
        for req, L in zip(REQS, trip):
            if filled[req] < L + 256:
                fill(req, L + 256)
                filled[req] = L + 256
        arms = [
            ("bs4", sg.b4, trip),
            ("bs3", sg.b3, trip[:3]),
            ("bs2", sg.b2, trip[:2]),
            ("bs1", sg, trip[:1]),
        ]
        for name, e, ctx in arms[:1] if skip else arms:
            if name == "bs1":
                rows = rig.time_replays(sg.graph, dev, before_row=lambda L=ctx[0]: at_bs1(L))
            else:

                def at(e=e, ctx=ctx):
                    for n, L in enumerate(ctx):
                        e.rec[n].copy_(record(n, L))

                rows = rig.time_replays(e.graph, dev, before_row=at)
            torch.cuda.synchronize()
            if name == "bs1":
                sg.gen = sg.mirror.last_gen()
            st = e.status_max()
            results.append(
                {
                    "ctx": list(ctx),
                    "graph": name,
                    "rows_us": rows,
                    "median_us": rows[2],
                    "status": st,
                }
            )
            if rank == 0:
                print(
                    f"[b4-bench] {name} {str(tuple(ctx)):34s} median {rows[2]:.1f} us/step "
                    f"= {len(ctx) * 1e6 / rows[2]:.0f} tok/s, rows {[round(r, 1) for r in rows]}, "
                    f"status {st}",
                    flush=True,
                )
    if rank == 0:
        gpu = torch.cuda.get_device_name(dev)
        print(f"[b4-bench] {gpu}, torch {torch.__version__}, TP={world}, 4 graphs", flush=True)
        if os.environ.get("OUT_JSON"):
            with open(os.environ["OUT_JSON"], "w") as f:
                json.dump({"gpu": gpu, "torch": torch.__version__, "results": results}, f, indent=1)
    rig.finish()


if __name__ == "__main__":
    main()
