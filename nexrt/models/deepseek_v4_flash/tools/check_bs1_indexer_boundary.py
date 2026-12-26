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

"""Replay BS1 M6 across the last position where all six queries can bypass CSA scoring."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


def digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fixture", type=Path, required=True, help="BS1 M6 251-token prefix")
    parser.add_argument("--owner-start-position", type=int, choices=(251, 8192), default=251,
                        help="Capture with a key stream (251) or Q-ready epochs (8192)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Directory of baseline rank digests")
    args = parser.parse_args()
    root = args.runtime.resolve()
    repo_root = Path(__file__).resolve().parents[4]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
    from nexrt.models.deepseek_v4_flash.dspark import DSparkM8
    from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import live_checkpoint

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8
    prefill = torch.load(args.fixture / f"prefill-rank{rank}.pt", map_location=device, weights_only=True)
    assert prefill["context"] == 251
    with live_checkpoint(device) as weights:
        model = DSparkM8(weights, device, start_pos=args.owner_start_position,
                         max_position=max(2555, args.owner_start_position + 2048),
                         max_new_tokens=1900, ignore_eos=True, rows=6)
    csa = [b.attention for b in model.target.blocks if b.attention.ratio == 4]
    assert len(csa) == 21
    assert all((a.q_ready is not None) == (args.owner_start_position == 8192) for a in csa)
    states = {i: item["attention"].copy() for i, item in prefill["layers"].items()}
    for i, state in states.items():
        for name, value in state.items():
            dest = getattr(model.target.blocks[i].attention, name)
            if value.shape != dest.shape:
                assert name in ("cache", "icache", "ik_payload", "ik_scale")
                assert len(value) <= len(dest) and value.shape[1:] == dest.shape[1:]
                padded = torch.zeros_like(dest)
                padded[:len(value)].copy_(value)
                state[name] = padded
    count = torch.full((1,), 4, dtype=torch.int32, device=device)
    launch = model.launch

    def fixed(name, tensors, *ints):
        if name == "Decide":
            tensors = (tensors[0], count, *tensors[2:])
        return launch(name, tensors, *ints)

    model.launch = fixed

    def reset():
        model.import_prefix(states, prefill["draft_rings"], prefill["anchor"], position=prefill["context"])

    reset()
    model()
    torch.cuda.synchronize()
    reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model()
    reset()
    position = 251
    records = {}
    while position <= 2050:
        accepted = 4 if position < 2043 else 1
        if position == 2043:
            count.fill_(1)
        graph.replay()
        control = model.control.tolist()
        assert control[0] == position + accepted and control[5] == 0 and control[6] == accepted
        if position >= 2043:
            selections = [digest(a.selected[:6]) for a in csa]
            records[str(position)] = {
                "verify_ids": digest(model.verify_ids[:6]),
                "logits": digest(model.target.logits[:6]),
                "sampled": digest(model.target.sampler.sampled[:6]),
                "target_taps": digest(model.draft.main_hidden[:6]),
                "history": digest(model.tokens[:control[2]]),
                "csa_selections": selections,
            }
        position = control[0]
    graph.reset()
    assert len(records) == 8
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"rank{rank}.json"
    (args.output / name).write_text(json.dumps(records, indent=2) + "\n")
    if args.reference:
        assert records == json.loads((args.reference / name).read_text()), f"boundary mismatch on rank {rank}"
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
