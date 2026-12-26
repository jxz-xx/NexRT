#!/usr/bin/env python3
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

"""nexrt qwen3_5_35b_a3b DecodeEngine (BF16 checkpoint, TP=2): token ID in -> token ID out in one
whole-step CUDA graph.

Whole-step pipeline:
  embed(slot[0]) -> [GDN/full-attention mixer + MoE for each layer] -> final norm -> head
  -> sampler (writes slot[0] = next token, bumps slot[1] = S + 1).

The [token_id, S] device slot carries the whole feedback loop: embed reads slot[0], the full-attention
kernels read slot[1] = S (the KV position), the sampler writes slot[0] and bumps slot[1]. Every block
takes the raw residual stream x and fuses its RMSNorm and its residual add, so the replayed graph has
no torch op and no host work.

Prefill: prefill() feeds the prompt through the same step, one token at a time, from the zero
state -- exact (the decode arithmetic itself) but slow for long prompts. A serving system prefills
with its own engine and writes the KV caches (attn[L].k_cache / v_cache) and GDN states
(gdn[L].conv_state4 / state_t) before seeding the slot.

Run (from the repository root; NEXRT_MODEL_DIR = the BF16 checkpoint):
  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.decode_engine --prompt "..." --steps 64
"""

import argparse
import ctypes
import os

import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import (
    CACHE_LEN,
    KERNELS,
    FullAttnBf16,
    GdnBf16,
    HeadBf16,
    MoeBf16,
)
from nexrt.models.qwen3_5_35b_a3b.config import BS1_PDL, HID, LAYER_IS_LINEAR, LAYERS, check_checkpoint
from nexrt.models.qwen3_5_35b_a3b.ctl_mirror import CtlMirror
from nexrt.models.qwen3_5_35b_a3b.kernel_build import build_kernel
from nexrt.models.qwen3_5_35b_a3b.weights import TP, load_embedding


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def _sp():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


class DecodeEngine:
    def __init__(self, rank, world, dev):
        if world != TP:
            raise ValueError(
                f"the qwen3_5_35b_a3b BF16 backend runs TP={TP}, got world size {world}"
            )
        check_checkpoint()
        self.rank, self.world, self.dev = rank, world, dev
        self.slot = torch.zeros(
            2, dtype=torch.int32, device=dev
        )  # [token_id, S]: the feedback slot
        self.x = torch.empty(HID, dtype=torch.bfloat16, device=dev)  # replicated residual stream

        self.layers = LAYERS  # full 40-layer model by default
        self.is_lin = LAYER_IS_LINEAR  # L -> True (GDN) / False (full attention)
        # All blocks of a type share one LL peer-inbox set: the reduces run one after another and
        # the per-CTA epochs advance per launch, so every launch gets a unique tag with no host reset.
        self.gdn, self.attn, self.moe = {}, {}, {}
        gdn0 = attn0 = moe0 = None
        for L in self.layers:
            if self.is_lin[L]:
                self.gdn[L] = GdnBf16(L, rank, world, dev, share_from=gdn0)
                gdn0 = gdn0 or self.gdn[L]
            else:
                self.attn[L] = FullAttnBf16(L, rank, world, dev, share_from=attn0)
                attn0 = attn0 or self.attn[L]
                self.attn[L].slot = self.slot  # share the [token, S] slot with every full attention
            self.moe[L] = MoeBf16(L, rank, world, dev, share_from=moe0)
            moe0 = moe0 or self.moe[L]
        # Wait-window prefetch, baked into the captured graph: each mixer's o_proj L2-warms the
        # same layer's MoE router weights while it waits for the peer's partials.
        for L in self.layers:
            gw = self.moe[L].k["gate_w"]
            blk = self.gdn[L] if self.is_lin[L] else self.attn[L]
            blk.wait_pf = (gw.data_ptr(), gw.numel() * gw.element_size())
        self.head = HeadBf16(rank, dev)

        # [vocab, 2048] bf16, replicated per rank
        self.embed_w = load_embedding(dev)
        self.embl = ctypes.CDLL(
            str(build_kernel(KERNELS / "embed", "qwen3_5_35b_a3b_embed_gather_ctypes"))
        )
        self.embl.Qwen35A3bEmbedGatherLaunch.argtypes = [ctypes.c_void_p] * 4
        self.slot_mirror = CtlMirror(self.slot, dev, pdl=BS1_PDL)  # last node of step()
        torch.cuda.synchronize()
        dist.barrier()

    def blocks(self):
        return (self.head, *self.gdn.values(), *self.attn.values(), *self.moe.values())

    def reset(self):
        """Zero the decode state (slot, KV caches, GDN conv and recurrent states, status flags)."""
        self.slot.zero_()
        for b in self.gdn.values():
            b.conv_state4.zero_()
            b.state_t.zero_()
        for b in self.attn.values():
            b.k_cache.zero_()
            b.v_cache.zero_()
        for b in self.blocks():
            b.status.zero_()

    def step(self):
        """One decode token: reads slot[0] / slot[1], writes slot[0] = next token, slot[1] = S + 1.
        Each block's residual add is fused into its cross-rank reduce."""
        self.embl.Qwen35A3bEmbedGatherLaunch(_p(self.embed_w), _p(self.slot), _p(self.x), _sp())
        for L in self.layers:
            if self.is_lin[L]:
                self.gdn[L].forward(self.x, resid=self.x)
            else:
                self.attn[L].forward_dyn(self.x, resid=self.x)
            self.moe[L].forward(self.x, resid=self.x)
        self.head.forward_slot(self.x, self.slot)  # final norm + head + sampler -> slot
        self.slot_mirror.launch()  # publish [token, S] to the host

    def status_max(self):
        """The largest sticky error flag across blocks and ranks (0 = every reduce completed)."""
        s = torch.tensor([int(b.status.item()) for b in self.blocks()], device=self.dev)
        dist.all_reduce(s, op=dist.ReduceOp.MAX)
        return int(s.max().item())

    def capture(self, warmup=3):
        """Warm up step() (real execution), then capture the whole step() as one CUDA graph. The
        warm-up advances the state; the caller resets it (reset() / prefill()) before replaying."""
        for _ in range(warmup):
            self.step()
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step()
        torch.cuda.synchronize()
        dist.barrier()
        return g

    def prefill(self, ids, graph=None):
        """Feed the prompt token by token through the decode step from the zero state (graph replays
        when `graph` is given, else eager steps). Leaves slot = [first output token, len(ids)] and
        returns the first output token."""
        if not 1 <= len(ids) < CACHE_LEN:
            raise ValueError(f"prompt length {len(ids)} outside [1, {CACHE_LEN})")
        self.reset()
        run = graph.replay if graph is not None else self.step
        for t in ids:
            self.slot[0] = int(t)
            run()
        return int(self.slot[0].item())

    def generate(self, graph, max_new_tokens=256, eos_id=None, on_tokens=None):
        """Decode loop: replay the step graph per token until EOS or the KV budget, reading the
        in-graph sampler's token from the [token, S] slot. The slot is replicated across the ranks
        (the head reduce gathers the global candidates), so every rank runs this same loop and stops
        on the same step. Each step publishes [token, S] to a host mirror as its last node
        (ctl_mirror.py); the host reads it from host memory and keeps the NEXT step queued while it
        does, so the GPU never drains between steps. Only an EOS stop is learned one step late (the
        speculative step completes and its token is not emitted). `eos_id` is one id or a collection
        of stop ids. Assumes slot = [first_token, S] (prefill()). Returns the token stream incl. the
        first token. ``on_tokens`` receives each later token after the host mirror publishes it."""
        stop_ids = (
            set()
            if eos_id is None
            else {int(eos_id)}
            if isinstance(eos_id, int)
            else {int(t) for t in eos_id}
        )
        mirror = self.slot_mirror
        tok, S = self.slot.tolist()
        out = [tok]
        max_s = min(CACHE_LEN, S + max_new_tokens)  # never write past the KV budget
        steps = max_new_tokens - 1  # the first token already counts as 1
        if steps <= 0 or tok in stop_ids:
            return out
        gen = mirror.last_gen()
        graph.replay()
        steps -= 1
        queued = 1
        while True:
            ahead = steps > 0 and S + 1 < max_s  # step k lands at S + 1: it cannot hit the budget
            if ahead:
                graph.replay()  # step k + 1 queued behind step k
                steps -= 1
                queued = 2
            gen += 1
            tok, S = mirror.wait(gen)  # step k's [token, S], from host memory
            queued -= 1
            if tok < 0:
                if queued:
                    torch.cuda.current_stream().synchronize()
                raise RuntimeError("sampling failed: invalid logits or sampling parameters")
            out.append(tok)
            if on_tokens is not None:
                on_tokens([tok])
            if S >= max_s or tok in stop_ids:
                break
            if not ahead:
                if steps <= 0:
                    break
                graph.replay()
                steps -= 1
                queued = 1
        if queued:  # a speculative step may still be running
            torch.cuda.current_stream().synchronize()
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    ap.add_argument("--steps", type=int, default=64, help="max new tokens")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    cli = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl")

    from transformers import AutoTokenizer

    from nexrt.models.qwen3_5_35b_a3b.config import MODEL_DIR

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    if cli.chat:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": cli.prompt}], add_generation_prompt=True, tokenize=True
        )
        ids = ids if isinstance(ids, list) else ids["input_ids"]
    else:
        ids = tok.encode(cli.prompt)
    eng = DecodeEngine(rank, world, dev)
    eng.head.set_sampling_config(temperature=cli.temperature)
    graph = eng.capture()
    eng.prefill(ids, graph)
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    out = eng.generate(graph, max_new_tokens=cli.steps, eos_id=tok.eos_token_id)
    e1.record()
    e1.synchronize()
    us = torch.tensor([e0.elapsed_time(e1) * 1e3 / max(1, len(out) - 1)], device=dev)
    dist.all_reduce(us, op=dist.ReduceOp.MAX)
    st = eng.status_max()
    if rank == 0:
        print(f"prompt ({len(ids)} tokens): {cli.prompt!r}", flush=True)
        print(f"output ({len(out)} tokens): {tok.decode(out)!r}", flush=True)
        print(
            f"status {st} | {us.item():.1f} us/token (generate() loop, host reads included)",
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
