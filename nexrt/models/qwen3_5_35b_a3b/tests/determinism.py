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

"""Run-to-run determinism of the step graph. The same real prompt is fed through the captured step
DET_RUNS times (state reset in between); after every step a checksum of each layer's stored state is
taken: GDN conv state and recurrent state, attention K/V rows at the step's position, and the head
logits. Every run must equal the first bit for bit. On a mismatch it prints the first differing step
and the differing states there, in forward order. With DET_OUT=<file> rank 0 also saves its
checksums, so two processes can be compared (DET_REF=<file> compares against a saved run).

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.determinism
Env: DET_LEN (prompt tokens, default 512), DET_RUNS (default 2), DET_OUT, DET_REF.
"""

import os
import sys

import torch

from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt
from nexrt.models.qwen3_5_35b_a3b.tests import rig


def main():
    rank, world, dev = rig.init()
    n_runs = int(os.environ.get("DET_RUNS", "2"))
    eng = rig.greedy_engine(rank, world, dev)
    ids = build_real_prompt(int(os.environ.get("DET_LEN", "512")), rig.tokenizer())
    graph = eng.capture()

    names, getters = [], []
    for layer in eng.layers:
        if eng.is_lin[layer]:
            b = eng.gdn[layer]
            names += [f"L{layer:02d} gdn conv", f"L{layer:02d} gdn state"]
            getters += [lambda b=b: b.conv_state4, lambda b=b: b.state_t]
        else:
            b = eng.attn[layer]
            names += [f"L{layer:02d} attn k", f"L{layer:02d} attn v"]
            getters += [
                lambda b=b: b.k_cache[int(eng.slot[1]) - 1],
                lambda b=b: b.v_cache[int(eng.slot[1]) - 1],
            ]
    names.append("head logits")
    getters.append(lambda: eng.head.logits)
    gen = torch.Generator(device=dev).manual_seed(1234)
    weights = {}

    def checksum(t):
        v = t.contiguous().view(-1)
        v = v.view(torch.int16 if v.element_size() == 2 else torch.int32).to(torch.int64)
        w = weights.get(v.numel())
        if w is None:
            w = weights[v.numel()] = torch.randint(
                1, 1 << 20, (v.numel(),), device=dev, generator=gen
            )
        return (v * w).sum()

    runs = []
    for _ in range(n_runs):
        eng.reset()
        sums = torch.empty(len(ids), len(names), dtype=torch.int64, device=dev)
        for i, t in enumerate(ids):
            eng.slot[0] = t
            graph.replay()
            sums[i] = torch.stack([checksum(fn()) for fn in getters])
        torch.cuda.synchronize()
        runs.append(sums.cpu())
    st = eng.status_max()
    ref_path = os.environ.get("DET_REF")
    if ref_path:
        runs.append(torch.load(ref_path)[rank])
    out_path = os.environ.get("DET_OUT")

    def report(label, other):
        diff = other != runs[0]
        bad = diff.any(1).nonzero().flatten().tolist()
        if not bad:
            print(f"[det] rank {rank} {label}: identical over {len(ids)} steps", flush=True)
            return True
        first = [names[j] for j in diff[bad[0]].nonzero().flatten().tolist()]
        print(
            f"[det] rank {rank} {label}: {len(bad)} of {len(ids)} steps differ; first step {bad[0]}: "
            f"{len(first)} states differ, in forward order: {first[:12]}",
            flush=True,
        )
        return False

    ok = st == 0
    for r in range(1, n_runs):
        ok &= report(f"run {r} vs run 0", runs[r])
    if ref_path:
        ok &= report(f"saved run {ref_path} vs run 0", runs[-1])
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, runs[0])
    if out_path and rank == 0:
        torch.save(gathered, out_path)
    flags = [None] * world
    torch.distributed.all_gather_object(flags, ok)
    if rank == 0:
        print(f"[det] status {st} | {'PASS' if all(flags) else 'FAIL'}", flush=True)
    rig.finish()
    sys.exit(0 if all(flags) else 1)


if __name__ == "__main__":
    main()
