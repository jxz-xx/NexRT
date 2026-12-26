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

"""Decode accuracy against SGLang greedy references (sglang_reference.py).

Each prompt goes through the captured step token by token (exact from the zero state; SGLang
prefills it in chunks, so the two prefills differ by rounding only). The decode then follows SGLang's
greedy tokens (teacher forcing); at every output step both ranks' logits are gathered and compared
with SGLang's: argmax agreement, |logprob| difference of SGLang's token, KL over SGLang's top-20
support, top-20 overlap. Finally a free-running greedy decode from the same prompt reports its first
divergence from SGLang's tokens (expected wherever the top-2 gap is within rounding).

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.vs_sglang
Env: REF_JSON (required), CASES (comma list of case names, default all), OUT_JSON (optional).
"""

import json
import os

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.tests import rig


def main():
    rank, world, dev = rig.init()
    with open(os.environ["REF_JSON"]) as f:
        ref = json.load(f)
    only = [c for c in os.environ.get("CASES", "").split(",") if c]
    ref = [c for c in ref if not only or c["name"] in only]
    eng = rig.greedy_engine(rank, world, dev)
    graph = eng.capture()

    def full_logprobs():
        parts = [torch.empty_like(eng.head.logits) for _ in range(world)]
        dist.all_gather(parts, eng.head.logits)
        return torch.log_softmax(torch.cat(parts).double(), -1)

    summary = []
    for case in ref:
        ids, out = case["input_ids"], case["output_ids"]
        eng.prefill(ids[:-1], graph)
        agree, dlp, kls, overlap, worst = 0, [], [], [], (0.0, -1)
        inp = ids[-1]
        for i, tok in enumerate(out):
            eng.slot[0] = inp
            graph.replay()
            torch.cuda.synchronize()
            lp = full_logprobs()
            sgl_ids = torch.tensor([x[1] for x in case["top_logprobs"][i]], device=dev)
            sgl_lp = torch.tensor(
                [x[0] for x in case["top_logprobs"][i]], device=dev, dtype=torch.float64
            )
            agree += int(int(lp.argmax()) == int(tok))
            d = abs(float(lp[tok]) - float(case["token_logprobs"][i][0]))
            dlp.append(d)
            if d > worst[0]:
                worst = (d, i)
            ps = torch.softmax(sgl_lp, 0)
            po = torch.softmax(lp[sgl_ids], 0)
            kls.append(float((ps * (ps.log() - po.log())).sum()))
            overlap.append(len(set(sgl_ids.tolist()) & set(torch.topk(lp, 20).indices.tolist())))
            inp = tok
        # free run
        eng.prefill(ids[:-1], graph)
        eng.slot[0] = ids[-1]
        free = []
        for _ in range(len(out)):
            graph.replay()
            free.append(int(eng.slot[0].item()))
        div = next((i for i, (a, b) in enumerate(zip(free, out)) if a != b), -1)
        st = eng.status_max()
        n = len(out)
        row = dict(
            name=case["name"],
            prompt=len(ids),
            steps=n,
            argmax_agree=agree,
            mean_dlogprob=sum(dlp) / n,
            max_dlogprob=worst[0],
            worst_step=worst[1],
            mean_kl_top20=sum(kls) / n,
            max_kl_top20=max(kls),
            mean_top20_overlap=sum(overlap) / n,
            free_first_divergence=div,
            status=st,
        )
        summary.append(row)
        if rank == 0:
            print(
                f"[vs sglang] {case['name']}: prompt {len(ids)}, teacher-forced argmax {agree}/{n}, "
                f"|dlogprob| mean {row['mean_dlogprob']:.4f} max {worst[0]:.4f} (step {worst[1]}), "
                f"KL(top20) mean {row['mean_kl_top20']:.2e} max {row['max_kl_top20']:.2e}, "
                f"top-20 overlap {row['mean_top20_overlap']:.1f}, free-run first divergence {div}, "
                f"status {st}",
                flush=True,
            )
    if rank == 0 and os.environ.get("OUT_JSON"):
        with open(os.environ["OUT_JSON"], "w") as f:
            json.dump(summary, f, indent=1)
    rig.finish()


if __name__ == "__main__":
    main()
