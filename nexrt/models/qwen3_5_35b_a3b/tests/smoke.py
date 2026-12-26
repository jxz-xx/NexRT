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

"""Smoke test: a prompt through eager steps and through the captured step graph, greedy decode,
the two token streams compared, the text printed, every reduce's status checked, then the
generate() loop (host mirror, EOS stop) from the same prompt.

  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.smoke
Env: SMOKE_PROMPT (default "The capital of France is"), SMOKE_STEPS (default 24).
"""

import os
import sys
import time

import torch

from nexrt.models.qwen3_5_35b_a3b.tests import rig


def decode(eng, ids, steps, graph=None):
    """Greedy tokens after the prompt: eager steps, or replays of `graph`."""
    eng.prefill(ids, graph)
    run = graph.replay if graph is not None else eng.step
    out = []
    for _ in range(steps):
        out.append(int(eng.slot[0].item()))
        run()
    torch.cuda.synchronize()
    return out


def main():
    rank, world, dev = rig.init()
    t0 = time.time()
    eng = rig.greedy_engine(rank, world, dev)
    if rank == 0:
        print(
            f"[smoke] engine built in {time.time() - t0:.0f} s, "
            f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB/rank",
            flush=True,
        )
    tok = rig.tokenizer()
    prompt = os.environ.get("SMOKE_PROMPT", "The capital of France is")
    steps = int(os.environ.get("SMOKE_STEPS", "24"))
    ids = tok.encode(prompt)

    eager = decode(eng, ids, steps)
    st_eager = eng.status_max()
    graph = eng.capture()
    replayed = decode(eng, ids, steps, graph)
    st_graph = eng.status_max()
    eng.prefill(ids, graph)
    generated = eng.generate(graph, max_new_tokens=steps)
    eng.prefill(ids, graph)
    stop = generated[min(3, len(generated) - 1)]
    stopped = eng.generate(graph, max_new_tokens=steps, eos_id=stop)
    st_gen = eng.status_max()

    ok = (
        eager == replayed
        and generated == replayed[: len(generated)]
        and stopped[-1] == stop
        and stop not in stopped[:-1]
        and st_eager == st_graph == st_gen == 0
    )
    if rank == 0:
        print(f"[smoke] text: {prompt!r} -> {tok.decode(eager)!r}", flush=True)
        print(f"[smoke] eager tokens   : {eager}", flush=True)
        print(f"[smoke] graph tokens   : {replayed} (equal: {eager == replayed})", flush=True)
        print(
            f"[smoke] generate()     : {generated} (prefix of graph: {generated == replayed[: len(generated)]})",
            flush=True,
        )
        print(f"[smoke] EOS stop at {stop}: {stopped}", flush=True)
        print(f"[smoke] status eager {st_eager} graph {st_graph} generate {st_gen}", flush=True)
        print(f"[smoke] {'PASS' if ok else 'FAIL'}", flush=True)
    rig.finish()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
