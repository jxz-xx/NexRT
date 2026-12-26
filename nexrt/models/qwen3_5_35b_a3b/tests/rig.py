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

"""Shared setup for the torchrun tests: process group, engine, tokenizer, step timing."""

import os

import torch
import torch.distributed as dist


def init():
    """Initialize the NCCL process group from the torchrun environment; return (rank, world, dev)."""
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl")
    return rank, world, dev


def finish():
    dist.barrier()
    dist.destroy_process_group()


def tokenizer():
    from transformers import AutoTokenizer

    from nexrt.models.qwen3_5_35b_a3b.config import MODEL_DIR

    return AutoTokenizer.from_pretrained(str(MODEL_DIR))


def greedy_engine(rank, world, dev):
    from nexrt.models.qwen3_5_35b_a3b.decode_engine import DecodeEngine

    eng = DecodeEngine(rank, world, dev)
    eng.head.set_sampling_config(temperature=0)
    return eng


def time_replays(graph, dev, rows=5, warmup=5, iters=40, before_row=None):
    """Hot back-to-back replays of the step graph: `rows` timed groups of `iters` replays, each after
    `warmup` untimed ones. Returns the sorted per-step times in microseconds, each the maximum over
    the TP ranks (the step ends when the slower rank does)."""
    out = []
    for _ in range(rows):
        if before_row is not None:
            before_row()
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            graph.replay()
        e1.record()
        e1.synchronize()
        t = torch.tensor([e0.elapsed_time(e1) * 1e3 / iters], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        out.append(t.item())
    return sorted(out)
