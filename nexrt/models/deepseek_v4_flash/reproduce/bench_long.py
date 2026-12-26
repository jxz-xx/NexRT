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

"""Time an advancing BS4/M6 graph using real SGLang prefill and shared weights."""

import argparse
import ctypes as ct
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import sys


def graph_nodes(graph):
    runtime = ct.CDLL("libcudart.so")
    handle = ct.c_void_p(graph.raw_cuda_graph())
    count = ct.c_size_t()
    assert runtime.cudaGraphGetNodes(handle, None, ct.byref(count)) == 0
    nodes = (ct.c_void_p * count.value)()
    assert runtime.cudaGraphGetNodes(handle, nodes, ct.byref(count)) == 0
    for node in nodes:
        kind = ct.c_int()
        assert runtime.cudaGraphNodeGetType(ct.c_void_p(node), ct.byref(kind)) == 0
        assert kind.value != 3, "host node in the decode graph"
    return count.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(__file__).resolve().parents[1],
                        help="deepseek_v4_flash directory of the checkout to measure")
    parser.add_argument("--contexts", type=int, nargs=4, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file for this pass")
    parser.add_argument("--two-live", action="store_true", help="finish slots 1 and 3 after round one")
    parser.add_argument("--active-pairs", action="store_true",
                        help="gate all BS4/M6 survivor pairs, then compare full and compact replays")
    parser.add_argument("--regular-reference", type=Path,
                        help="also gate the original 4→3→2→1 natural trajectory for the same prompts")
    args = parser.parse_args()
    if args.regular_reference and not args.active_pairs:
        parser.error("--regular-reference requires --active-pairs")
    runtime = args.runtime.resolve()
    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch
    import torch.distributed as dist
    from nexrt.models.deepseek_v4_flash.batch2_dspark import DSparkBatch
    from nexrt.models.deepseek_v4_flash.tools.check_batch2 import pad_prefix
    from nexrt.models.deepseek_v4_flash.reproduce import ipc_bank
    from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import import_globals, import_layers
    from nexrt.models.deepseek_v4_flash.tools.reference_gate import first_reference, reference_gate
    from nexrt.models.deepseek_v4_flash.shared_setup import SharedCheckpoint, SharedSetup
    from nexrt.models.deepseek_v4_flash.weights import Checkpoint

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8
    layers, receipt = import_layers(rank, device)
    assert len(receipt) == 184 and sum(item[2] for item in receipt) == 19679674368
    globals_, peers = import_globals(rank, device)
    ckpt_kwargs = dict(humming_experts=layers, shared_globals=globals_, embedding_shards=peers)
    if (
        "shared_nonrouted" in inspect.signature(Checkpoint).parameters
        and hasattr(ipc_bank, "import_nonrouted")
        and os.environ.get("NEXRT_DISABLE_NONROUTED_IPC") != "1"
    ):
        ckpt_kwargs["shared_nonrouted"] = ipc_bank.import_nonrouted(rank, device)

    generation = args.reference / ("generation-" + "-".join(map(str, args.contexts)) + ".json")
    rids = json.loads(generation.read_bytes())["request"]["rid"]
    assert len(rids) == len(set(rids)) == 4
    start = args.reference / "pair-start"
    root = start if (start / rids[0]).is_dir() else args.reference
    prefills = [torch.load(root / rid / f"prefill-rank{rank}.pt", weights_only=True,
                           map_location="cpu", mmap=True) for rid in rids]
    positions = [p["context"] for p in prefills]
    budgets = [200, 5, 200, 5] if args.two_live else [200] * 4
    with (
        Checkpoint(**ckpt_kwargs) as bank,
        SharedSetup(device, capacity_bytes=(1536 if args.active_pairs else 1024) * 1024**2) as arena,
    ):
        shared = SharedCheckpoint(bank)
        model = DSparkBatch(shared, device, start_positions=positions,
                            max_position=min(262400, max(positions) + 512),
                            max_new_tokens=budgets, rows=6, ignore_eos=True)
        if args.active_pairs:
            from nexrt.models.deepseek_v4_flash.reproduce.bench_active_pair import TimedPairs
            base_arena = arena.used
            family = TimedPairs(model, shared)
            family.extra_mailbox_bytes = (arena.used - base_arena) * 8
    shared.cache.clear()
    for i, block in enumerate(model.target.blocks + model.draft.blocks):
        weights = block.moe.mega.args
        assert (weights.w1, weights.g1, weights.w2, weights.g2) == tuple(
            getattr(layers[i], name).data_ptr()
            for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
        )
    for prefix in prefills:
        for layer in prefix["layers"].values():
            layer["attention"] = {k: v.to(device) for k, v in layer["attention"].items()}
        prefix["draft_rings"] = [v.to(device) for v in prefix["draft_rings"]]
    states = pad_prefix(model, prefills)
    rings = [p["draft_rings"] for p in prefills]
    anchors = [p["anchor"] for p in prefills]
    del prefills, prefix, layer

    if args.active_pairs:
        from nexrt.models.deepseek_v4_flash.reproduce.bench_active_pair import evaluate
        evaluate(family, states, rings, anchors, rids, args.reference, generation, args.output,
                 regular_reference=args.regular_reference)
        dist.destroy_process_group()
        return

    def reset():
        model.import_prefix(states, rings, anchors)

    reset()
    model()
    torch.cuda.synchronize()
    _, reference = first_reference(args.reference, rids, positions, rank, device)
    gates = reference_gate(model, reference, rids, 6)
    del reference
    hca = [b.attention for b in model.target.blocks if b.attention.ratio == 128]
    assert len(hca) == 20

    def hca_hash():
        data = torch.stack([a.core_output for a in hca]).contiguous()
        return hashlib.sha256(data.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    first_hca = hca_hash()
    cp_sizes = {owner.cp_size for block in model.target.blocks if block.attention.ratio == 4
                for owner in block.attention.owners}
    assert len(cp_sizes) == 1
    counts = torch.full((4,), 4, dtype=torch.int32, device=device)
    launch = model.launch

    def fixed(name, tensors, *ints):
        if name == "Decide":
            tensors = (tensors[0], counts, *tensors[2:])
        return launch(name, tensors, *ints)

    model.launch = fixed
    reset()
    model()
    torch.cuda.synchronize()
    reset()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    start_event, end_event = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    with torch.cuda.graph(graph):
        start_event.record()
        model()
        end_event.record()
    nodes = graph_nodes(graph)
    graph.instantiate()

    windows = []
    digests = []
    for _ in range(4):
        reset()
        torch.cuda.synchronize()
        dist.barrier()
        sample = []
        for step in range(41):
            graph.replay()
            end_event.synchronize()
            if step >= 5:
                sample.append(start_event.elapsed_time(end_event))
            control = model.control.view(4, -1)
            assert control[:, 0].tolist() == [
                p + min(4 * (step + 1), budget - 1) for p, budget in zip(positions, budgets)
            ]
            assert control[:, 6].tolist() == [4 if 4 * step < b - 1 else 0 for b in budgets]
        tokens = model.tokens.view(4, -1)[:, :165].contiguous()
        digests.append(hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest())
        windows.extend(statistics.mean(sample[i:i + 6]) for i in range(0, 36, 6))
    assert len(set(digests)) == 1
    ranks = [None] * 8
    dist.all_gather_object(ranks, dict(windows_ms=windows, nodes=nodes, first_reference=gates,
                                       tokens_sha256=digests[0], first_hca=first_hca, last_hca=hca_hash()))
    if rank == 0:
        assert len({r["tokens_sha256"] for r in ranks}) == 1
        assert len({r["nodes"] for r in ranks}) == 1
        tp_max = list(map(max, zip(*(r["windows_ms"] for r in ranks), strict=True)))
        report = dict(runtime=str(runtime), contexts=args.contexts, positions=positions, budgets=budgets,
                      cp=cp_sizes.pop(), hca_plan=getattr(model.target, "hca_plan", None) is not None,
                      ranks=ranks, windows_ms=tp_max, median_ms=statistics.median(tp_max))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(report, output)
        print(f"{args.output}  {report['median_ms']:.4f} ms", flush=True)
    graph.reset()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
