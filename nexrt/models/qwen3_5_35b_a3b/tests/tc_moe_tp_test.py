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

"""The template-component MoE L2's LL reduce across the TP group (TP = the torchrun world: 2, 4 or 8),
bM = 1..4 and 8, synthetic weights (the router replicated, each rank its own expert shard):

each rank's L2 with num_ranks = 1 on a zero residual gives its bf16 partial sums -- the wire's payloads;
the all-gathered partials summed in rank order in fp32, bf16, plus the residual, bf16, must equal the
TP-rank L2 bitwise, on every rank. Eight launches per bM run back to back (the per-CTA epochs advance,
the parities alternate; the residual rows change each launch), with PDL, then once more in a CUDA graph.

torchrun --nproc_per_node=<2|4|8> -m nexrt.models.qwen3_5_35b_a3b.tests.tc_moe_tp_test
"""

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import LlInbox
from nexrt.models.qwen3_5_35b_a3b.tests import rig
from nexrt.models.qwen3_5_35b_a3b.tests import tc_moe_kernels_test as kt
from nexrt.models.qwen3_5_35b_a3b.tests.tc_moe_kernels_test import H, E, VP, Tc, p, rnd

LAUNCHES = 8


def main():
    rank, world, dev = rig.init()
    kt.dev = dev  # the shared helpers allocate on this rank's device
    stream = VP(torch.cuda.current_stream().cuda_stream)
    tc = Tc(stream)
    lib = tc.lib
    inter = 512 // world
    gr = torch.Generator(device=dev).manual_seed(5)  # replicated: inputs, router
    ge = torch.Generator(device=dev).manual_seed(100 + rank)  # this rank's expert shard
    norm_w = rnd(H, scale=0.1, g=gr)
    gate_w, sgate_w = rnd(E, H, scale=0.02, g=gr), rnd(1, H, scale=0.02, g=gr)
    w13, sw13 = rnd(E, 2 * inter, H, scale=0.02, g=ge), rnd(2 * inter, H, scale=0.02, g=ge)
    w2, sw2 = rnd(E, H, inter, scale=0.02, g=ge), rnd(H, inter, scale=0.02, g=ge)
    fails = []
    for m in (1, 2, 3, 4, 8, 16, 32):
        box = LlInbox(lib.Qwen35A3bTcMoeInboxBytes(m, world), dev)
        status = torch.zeros(1, dtype=torch.int32, device=dev)
        xs = [rnd(m, H, scale=3.0, g=gr) for _ in range(LAUNCHES)]
        res = [rnd(m, H, g=gr) for _ in range(LAUNCHES)]
        ins = []
        for x in xs:
            lg, xn = tc.router(x, norm_w, gate_w, sgate_w)
            ins.append((lg, tc.l1(world, lg, xn, w13, sw13)))
        torch.cuda.synchronize()

        def wire_run(outs):
            for (lg, h), out in zip(ins, outs):
                rc = lib.Qwen35A3bTcMoeL2Launch(
                    m,
                    world,
                    p(lg),
                    p(h),
                    p(w2),
                    p(sw2),
                    p(box.peers),
                    p(status),
                    p(box.ctr),
                    rank,
                    world,
                    p(out),
                    1,
                    stream,
                )
                assert rc == 0, rc

        outs = [r.clone() for r in res]
        dist.barrier()
        wire_run(outs)
        torch.cuda.synchronize()
        # expected: the gathered num_ranks = 1 partials
        ok = True
        for (lg, h), r, out in zip(ins, res, outs):
            part = tc.l2(world, lg, h, w2, sw2, torch.zeros_like(r))
            gathered = [torch.empty_like(part) for _ in range(world)]
            dist.all_gather(gathered, part)
            acc = gathered[0].float()
            for g in gathered[1:]:
                acc = acc + g.float()
            want = (r.float() + acc.to(torch.bfloat16).float()).to(torch.bfloat16)
            ok &= torch.equal(out, want)
        # once more inside a CUDA graph (the epochs continue)
        outs_g = [r.clone() for r in res]
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            gstream = VP(s.cuda_stream)
            with torch.cuda.graph(g, stream=s):
                for (lg, h), out in zip(ins, outs_g):
                    rc = lib.Qwen35A3bTcMoeL2Launch(
                        m,
                        world,
                        p(lg),
                        p(h),
                        p(w2),
                        p(sw2),
                        p(box.peers),
                        p(status),
                        p(box.ctr),
                        rank,
                        world,
                        p(out),
                        1,
                        gstream,
                    )
                    assert rc == 0, rc
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        g.replay()
        torch.cuda.synchronize()
        ok &= all(torch.equal(a, b) for a, b in zip(outs_g, outs))
        ok &= int(status[0]) == 0
        flag = torch.tensor([1 if ok else 0], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        good = bool(flag.item())
        if rank == 0:
            print(
                f"[tc-moe-tp] TP {world} bM {m}: L2 LL reduce == gathered partials (bitwise, every "
                f"rank, {LAUNCHES} launches + graph): {'ok' if good else 'FAIL'}",
                flush=True,
            )
        if not good:
            fails.append(m)
        del g
    if rank == 0:
        print(f"[tc-moe-tp] TP {world} {'PASS' if not fails else f'FAIL: bM {fails}'}", flush=True)
    rig.finish()
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
