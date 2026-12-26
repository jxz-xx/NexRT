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

"""Time co-resident fixed DSpark graphs sharing SGLang parameters and a TP arena."""

import argparse
import hashlib
import inspect
import json
import os
import statistics
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bs1-prefix", type=int, choices=(251, 8192, 65536, 262144),
                    help="Time only the BS1 M4/M6 graphs at this SGLang prefill length")
parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[1],
                    help="deepseek_v4_flash source directory, for paired runs against a baseline checkout")
args = parser.parse_args()
SOURCE = args.runtime.resolve()
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from nexrt.models.deepseek_v4_flash.reproduce.fixtures import evidence, fixture_root, verify_prompts
import torch
import torch.distributed as dist
from nexrt.models.deepseek_v4_flash.tools.reference_gate import reference_gate, first_reference, prefixes
from nexrt.models.deepseek_v4_flash.tools.check_batch2 import pad_prefix, layer_metrics, gate
from nexrt.models.deepseek_v4_flash.tools.check_sglang import metrics
from nexrt.models.deepseek_v4_flash.reproduce import ipc_bank
from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import import_layers, import_globals
from nexrt.models.deepseek_v4_flash.batch2_dspark import DSparkBatch
from nexrt.models.deepseek_v4_flash.dspark import DSparkM8
from nexrt.models.deepseek_v4_flash.shared_setup import SharedSetup, SharedCheckpoint
from nexrt.models.deepseek_v4_flash.weights import Checkpoint

from nexrt.models.deepseek_v4_flash import expert_mega

assert Path(expert_mega.__file__).resolve().parent == SOURCE
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
torch.set_num_threads(1)
device = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=device)
d = Path(os.environ["NEXRT_OUT"])
d.mkdir(parents=True, exist_ok=True)
layers, receipt = import_layers(rank, device)
gl, peers = import_globals(rank, device)
ckpt_kwargs = dict(humming_experts=layers, shared_globals=gl, embedding_shards=peers)
if (
    "shared_nonrouted" in inspect.signature(Checkpoint).parameters
    and hasattr(ipc_bank, "import_nonrouted")
    and os.environ.get("NEXRT_DISABLE_NONROUTED_IPC") != "1"
):
    ckpt_kwargs["shared_nonrouted"] = ipc_bank.import_nonrouted(rank, device)
batches = (1,) if args.bs1_prefix is not None else range(1, 5)
cases = [(b, m) for b in batches for m in (4, 6)]
prefix = args.bs1_prefix or 8192
rounds = 95 if prefix == 8192 else 41
measured_rounds = rounds - 5
fixed_al = 4
owners = {}
graphs = {}
events = {}
items = {}
refs = {}
gates = {}
nodes = {}
with (
    Checkpoint(**ckpt_kwargs) as ckpt,
    SharedSetup(device, capacity_bytes=4 * 1024**3) as arena,
):
    shared = SharedCheckpoint(ckpt)
    for b, m in cases:
        if prefix == 8192:
            verify_prompts(b, m)
        if prefix >= 65536:
            fixture = Path(os.environ["NEXRT_LONG_FIXTURES"]) / f"m{m}-reference"
        else:
            fixture = fixture_root(b, m)
        if b == 1:
            fixture = fixture / f"dsv4-dspark-fixture-{prefix}"
            pref = [
                torch.load(
                    fixture / f"prefill-rank{rank}.pt",
                    map_location=device,
                    weights_only=True,
                )
            ]
            rids = None
        else:
            rids, pref = prefixes(fixture, prefix, b, rank, device)
        pos = [p["context"] for p in pref]
        assert pos == [prefix] * b
        opts = dict(
            rows=m, max_position=prefix + (512 if prefix == 8192 else 256),
            max_new_tokens=401 if prefix == 8192 else 201, ignore_eos=True
        )
        model = (
            DSparkM8(shared, device, start_pos=prefix, **opts)
            if b == 1
            else DSparkBatch(shared, device, start_positions=pos, **opts)
        )
        owners[b, m] = model
        refs[b, m] = fixture, rids
        if b > 1:
            states = pad_prefix(model, pref)
        else:
            states = [{i: s["attention"] for i, s in pref[0]["layers"].items()}]
            for i, block in enumerate(model.target.blocks):
                for name, t in list(states[0][i].items()):
                    dest = getattr(block.attention, name)
                    if dest.shape != t.shape:
                        assert (
                            name in ("cache", "icache", "ik_payload", "ik_scale")
                            and dest.shape[1:] == t.shape[1:]
                        )
                        padded = torch.zeros_like(dest)
                        padded[: len(t)].copy_(t)
                        states[0][i][name] = padded
        items[b, m] = (
            states,
            [p["draft_rings"] for p in pref],
            [p["anchor"] for p in pref],
        )
        if rank == 0:
            print("owner", b, m, flush=True)
shared.cache.clear()


def reset(k):
    states, rings, anchors = items[k]
    model = owners[k]
    if k[0] == 1:
        model.import_prefix(states[0], rings[0], anchors[0])
    else:
        model.import_prefix(states, rings, anchors)


for k, model in owners.items():
    b, m = k
    for i, block in enumerate(model.target.blocks + model.draft.blocks):
        a = block.moe.mega.args
        l = layers[i]
        assert (a.w1, a.g1, a.w2, a.g2) == tuple(
            getattr(l, n).data_ptr()
            for n in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        )
    assert (
        model.target.head.projection.weight.data_ptr() == gl["head.weight"].data_ptr()
    )
    for t, key in (
        (model.draft.w1, "mtp.2.markov_head.markov_w1.weight"),
        (model.draft.w2, "mtp.2.markov_head.markov_w2.weight"),
        (model.draft.main_proj.weight, "mtp.0.main_proj.weight"),
        (model.target.embedding.weight, "embed.weight"),
    ):
        assert t.data_ptr() == gl[key].data_ptr()
    count = torch.full((b,), fixed_al, dtype=torch.int32, device=device)
    ordinary = model.launch

    def fixed(name, tensors, *ints, call=ordinary, n=count):
        if name == "Decide":
            tensors = (tensors[0], n, *tensors[2:])
        return call(name, tensors, *ints)

    model.launch = fixed
    reset(k)
    model()
    torch.cuda.synchronize()
    reset(k)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    start, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    with torch.cuda.graph(graph):
        start.record()
        model()
        end.record()
    import ctypes as ct

    rt = ct.CDLL("libcudart.so")
    ptr = ct.c_void_p(graph.raw_cuda_graph())
    size = ct.c_size_t()
    assert rt.cudaGraphGetNodes(ptr, None, ct.byref(size)) == 0
    arr = (ct.c_void_p * size.value)()
    assert rt.cudaGraphGetNodes(ptr, arr, ct.byref(size)) == 0
    for node in arr:
        typ = ct.c_int()
        assert (
            rt.cudaGraphNodeGetType(ct.c_void_p(node), ct.byref(typ)) == 0
            and typ.value != 3
        )
    nodes[str(k)] = size.value
    graph.instantiate()
    graphs[k] = graph
    events[k] = start, end
    reset(k)
    graph.replay()
    torch.cuda.synchronize()
    fixture, rids = refs[k]
    if b > 1:
        _, ref = first_reference(fixture, rids, [prefix] * b, rank, device)
        gates[str(k)] = reference_gate(model, ref, rids, m)
    else:
        ref = torch.load(
            fixture / f"round000-rank{rank}.pt", map_location=device, weights_only=True
        )
        ref["batch_size"] = 1
        scores = layer_metrics(model, ref, 0, 0, m)
        scores["logits"] = metrics(
            model.target.logits[:m], ref["target_logits"].reshape(m, -1)
        )
        assert all(gate(x) for x in scores.values()) and torch.equal(
            model.verify_ids[:m], ref["verify_ids"].flatten()
        )
        assert torch.equal(
            model.target.sampler.sampled[:m],
            ref["target_logits"].reshape(m, -1).argmax(-1),
        )
        assert int(model.target.sampler.count.item()) == int(ref["accepted"].item())
        gates[str(k)] = [
            dict(
                relative_l2=max(x["relative_l2"] for x in scores.values()),
                max_over_peak=max(x["max_over_peak"] for x in scores.values()),
                exact_discrete=True,
            )
        ]
    del ref
cold_rows = {}
trash = torch.empty(256 * 1024**2, device=device, dtype=torch.uint8)
for k in cases:
    reset(k)
    model = owners[k]
    controls, tokens = model.control.clone(), model.tokens.clone()
    states, rings, anchors = items[k]

    def restore_cold():
        for i in range(k[0]):
            for layer, block in enumerate(model.target.blocks):
                a = block.attention if k[0] == 1 else block.attention.owners[i]
                for name, v in states[i][layer].items():
                    getattr(a, name).copy_(v)
            for block, v in zip(model.draft.blocks, rings[i]):
                a = block.attention if k[0] == 1 else block.attention.owners[i]
                a.ring.copy_(v)
        model.control.copy_(controls)
        model.tokens.copy_(tokens)

    reset_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reset_graph):
        restore_cold()
    a, e = events[k]
    obs = []
    for i in range(60):
        reset_graph.replay()
        trash.zero_()
        graphs[k].replay()
        e.synchronize()
        if i >= 6:
            obs.append(a.elapsed_time(e) * 1000)
    cold_rows[str(k)] = [statistics.mean(obs[j : j + 6]) for j in range(0, len(obs), 6)]
    reset_graph.reset()
for k in cases:
    reset(k)
for k in cases + cases[::-1]:
    before = {key: owner.control.clone() for key, owner in owners.items()}
    graphs[k].replay()
    for other, model in owners.items():
        if other != k:
            assert torch.equal(model.control, before[other])
        else:
            old = before[k].view(k[0], -1)
            now = model.control.view(k[0], -1)
            assert (
                torch.equal(now[:, 0], old[:, 0] + 4)
                and now[:, 5].tolist() == [0] * k[0]
            )
if rank == 0:
    print(f"{len(cases)} graph gates and interleaving passed", flush=True)
times = {str(k): [] for k in cases}
trajectory = {}
for trial in range(4):
    for k in cases[:: 1 if trial % 2 == 0 else -1]:
        reset(k)
        torch.cuda.synchronize()
        dist.barrier()
        b, m = k
        start, end = events[k]
        model = owners[k]
        samples = []
        for step in range(rounds):
            graphs[k].replay()
            end.synchronize()
            if step >= 5:
                samples.append(start.elapsed_time(end) * 1000)
            ctl = model.control.view(b, -1)
            assert (
                ctl[:, 0].tolist() == [prefix + fixed_al * (step + 1)] * b
                and ctl[:, 5].tolist() == [0] * b
                and ctl[:, 6].tolist() == [4] * b
            )
        assert len(samples) == measured_rounds
        digest = hashlib.sha256(
            model.tokens.view(b, -1)[:, :1 + fixed_al * rounds].contiguous().cpu().numpy().tobytes()
        ).hexdigest()
        assert trajectory.setdefault(str(k), digest) == digest
        times[str(k)].extend(
            statistics.mean(samples[i : i + 6]) for i in range(0, measured_rounds, 6)
        )
    if rank == 0:
        print("trajectory", trial + 1, flush=True)
ranks = [None] * 8
dist.all_gather_object(
    ranks, dict(gates=gates, times=times, cold=cold_rows, trajectory=trajectory,
                nodes=nodes, expert_ipc_count=len(receipt), expert_ipc_bytes=sum(x[2] for x in receipt))
)
if rank == 0:
    out = {str(k): {} for k in cases}
    for k in cases:
        rows = [max(r["times"][str(k)][j] for r in ranks) for j in range(len(times[str(k)]))]
        out[str(k)] = dict(
            median_us=statistics.median(rows),
            min_us=min(rows),
            max_us=max(rows),
            rows=rows,
        )
    for k in cases:
        assert len({r["trajectory"][str(k)] for r in ranks}) == 1
    archive = evidence() if prefix == 8192 else None
    if archive is not None:
        recorded = archive["shapes"]
        assert all(
            r["trajectory"][str((b, m))]
            == recorded[f"b{b}m{m}"]["fixed_token_trajectory_sha256"]
            for r in ranks
            for b, m in cases
        )
    (d / "final-trajectory.json").write_text(
        json.dumps(
            dict(
                summary=out, ranks=ranks, arena_bytes=arena.used * 8, node_counts=nodes,
                prefix=prefix, fixed_al=fixed_al, rounds_per_trajectory=rounds
            )
        )
    )
    print("PASS", [(k, round(v["median_us"], 2)) for k, v in out.items()], flush=True)
for graph in graphs.values():
    graph.reset()
dist.barrier()
dist.destroy_process_group()
