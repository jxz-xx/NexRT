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

"""Paired BS4/M6 vs compact complete rounds on identical live GPU allocations."""
import hashlib
import json
import statistics
from copy import copy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.active_pair import ActivePairRounds
from nexrt.models.deepseek_v4_flash.reproduce.bench_long import graph_nodes
from nexrt.models.deepseek_v4_flash.tools.check_batch2 import gate
from nexrt.models.deepseek_v4_flash.tools.check_dspark import finish_cache_check, stage_cache_check
from nexrt.models.deepseek_v4_flash.tools.check_sglang import metrics
from nexrt.models.deepseek_v4_flash.tools.reference_gate import first_reference, reference_gate


class TimedPairs(ActivePairRounds):
    def __init__(self, full, checkpoint):
        used = torch.cuda.memory_allocated(full.device)
        super().__init__(full, checkpoint)
        self.extra_bytes = torch.cuda.memory_allocated(full.device) - used
        self.timing = False
        self.events = {}
        self.nodes = {}
        self.natural_nodes = {}

    def _capture_graph(self, mask, forward):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        if self.timing:
            begin, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
            with torch.cuda.graph(graph):
                begin.record()
                forward()
                end.record()
            self.events[mask] = begin, end
            self.nodes[mask] = graph_nodes(graph)
        else:
            with torch.cuda.graph(graph):
                forward()
            self.natural_nodes[mask] = graph_nodes(graph)
        graph.instantiate()
        self.graphs[mask] = graph


def mask_of(slots):
    return sum(1 << i for i in slots)


def frozen_slot(full, slot):
    """Snapshot every byte of the retired row, including unpublished cache capacity."""
    values = [full.tokens[slot], full.control[slot, :6], full.control[slot, 7:]]
    for block in full.target.blocks + full.draft.blocks:
        owner = block.attention.owners[slot]
        for name in ("ring", "cache", "past_u", "past_g", "past_iu", "past_ig",
                     "icache", "ik_payload", "ik_scale"):
            tensor = getattr(owner, name)
            if tensor is not None:
                values.append(tensor)
    return [(v.view(torch.uint8), v.view(torch.uint8).clone()) for v in values]


def cache_proxy(full, model, slot, compact_row):
    # Captured graphs bind fixed physical caches. Python owner attributes still
    # describe the last binding captured, while compute scratch is per width.
    blocks = []
    for original, compact in zip(full.target.blocks, model.target.blocks, strict=True):
        owner = copy(original.attention.owners[slot])
        scratch = compact.attention
        if hasattr(scratch, "owners"):
            scratch = scratch.owners[compact_row]
        for name in ("window", "u", "g", "iu", "ig"):
            setattr(owner, name, getattr(scratch, name))
        blocks.append(SimpleNamespace(attention=owner))
    return SimpleNamespace(device=full.device, rows=full.rows, target=SimpleNamespace(blocks=blocks))


def check_natural(family, rings, rids, fixture, expected, restore):
    full = family.full
    rank, device = dist.get_rank(), full.device
    full.budgets = tuple(map(len, expected))
    restore()
    natural = []
    frozen = {}
    committed_rings = [[ring.clone() for ring in req] for req in rings]
    while True:
        control = full.control.tolist()
        live = [i for i, c in enumerate(control) if not c[4]]
        if not live:
            break
        assert len(natural) < sum(full.budgets)
        mask = mask_of(live)
        model = family.models[len(live) - 1]
        name, ref = first_reference(fixture, [rids[i] for i in live],
                                    [control[i][0] for i in live], rank, device)
        for i in range(4):
            if i not in live and i not in frozen:
                frozen[i] = frozen_slot(full, i)
        proxies = [cache_proxy(full, model, i, row) for row, i in enumerate(live)]
        caches = [stage_cache_check(p, control[i][0]) for p, i in zip(proxies, live)]
        family.replay(mask)
        checks = reference_gate(model, ref, [rids[i] for i in live], 6)
        after = full.control.tolist()
        for i, row in enumerate(after):
            count = row[6]
            assert row[5] == 0
            if i in live:
                j = ref["rids"].index(rids[i])
                assert count == min(int(ref["accepted"][j]), control[i][3] - control[i][2])
                assert row[0] == control[i][0] + count and row[2] == control[i][2] + count
                k = live.index(i)
                cache = finish_cache_check(proxies[k], caches[k], control[i][0], count)
                assert all(all(v.values()) for v in cache), ("target cache", i, row[0])
                written = torch.arange(control[i][0], row[0], device=device) % 128
                for stage, kv in enumerate(model.draft.context_kv):
                    edge = ref["context_kv"][stage].reshape(len(live), 6, 512)[j]
                    assert gate(metrics(kv[k * 6:(k + 1) * 6], edge)), ("context KV", i, stage)
                    committed_rings[i][stage][written] = ref["draft_rings"][j][stage][written]
                    actual = full.draft.blocks[stage].attention.owners[i].ring
                    assert gate(metrics(actual, committed_rings[i][stage])), ("draft ring", i, stage)
            else:
                assert count == 0 and all(torch.equal(v, saved) for v, saved in frozen[i])
            assert full.tokens[i, :row[2]].tolist() == expected[i][:row[2]]
        natural.append({"mask": mask, "live": live, "before": control, "after": after, "reference": name,
                            "checks": checks, "cache_exact": True})
        del ref, caches
    assert [row[2] for row in full.control.tolist()] == list(full.budgets)
    return natural


def check_eos_masks(family, states, rings, anchors, rids, traces):
    """Place a recorded survivor batch at every physical binding of its width."""
    full = family.full
    results = {}
    for width in (1, 2, 3):
        # Prefer the earliest real SGLang round of exactly this width. For a
        # fixture that skips it, gate the same requests against a wider oracle.
        choices = [(len(row["live"]), step == 0, step, t)
                   for t, (_, _, trace) in enumerate(traces) for step, row in enumerate(trace)
                   if len(row["live"]) >= width]
        _, _, step, t = min(choices)
        fixture, outputs, trace = traces[t]
        goal = trace[step]
        semantic = goal["live"][:width]
        ref = torch.load(fixture / "rounds" / goal["reference"], map_location=full.device,
                         weights_only=True)
        same_target = (len(goal["live"]) * 6 > 16) == (width * 6 > 16)
        same_draft = (len(goal["live"]) * 5 > 16) == (width * 5 > 16)
        canonical = None
        for slots in combinations(range(4), width):
            stopped = [i for i in range(4) if i not in slots]
            others = [i for i in range(4) if i not in semantic]
            order = dict(zip((*slots, *stopped), (*semantic, *others), strict=True))
            full.budgets = tuple(len(outputs[order[i]]) for i in range(4))
            # Exercise the prefill EOS path if the oracle has no later round
            # wide enough. Preserve the owner's configured policy for reuse.
            eos, ignore_eos = full.eos, full.ignore_eos
            full.eos = tuple(anchors[order[i]] if step == 0 and i in stopped else eos[order[i]]
                             for i in range(4))
            full.ignore_eos = tuple(False if step == 0 and i in stopped else ignore_eos[order[i]]
                                    for i in range(4))
            try:
                full.import_prefix(
                    [states[order[i]] for i in range(4)], [rings[order[i]] for i in range(4)],
                    [anchors[order[i]] for i in range(4)],
                    positions=[full.start_positions[order[i]] for i in range(4)])
            finally:
                full.eos, full.ignore_eos = eos, ignore_eos
            # Retire with a real sampled EOS at each recorded transition. One
            # accepted token suffices on a retiring row, peers follow the oracle.
            for n, row in enumerate(trace[:step]):
                live = [i for i in range(4) if order[i] in row["live"]]
                following = semantic if n + 1 == step else trace[n + 1]["live"]
                retiring = [i for i in live if order[i] not in following]
                for i in retiring:
                    j = order[i]
                    full.control[i, 3] = full.max_new_tokens
                    full.control[i, 8] = outputs[j][row["before"][j][2]]
                    full.control[i, 9] = 0
                family.replay(mask_of(live))
                control = full.control.tolist()
                assert all(control[i][4] and control[i][6] == 1 and control[i][1] == control[i][8]
                           for i in retiring)
            before = full.control.tolist()
            assert [i for i in range(4) if not before[i][4]] == list(slots)
            assert all(before[i][0] == goal["before"][order[i]][0] for i in slots)
            frozen = [v for i in stopped for v in frozen_slot(full, i)]
            model = family.models[width - 1]
            proxies = [cache_proxy(full, model, i, k) for k, i in enumerate(slots)]
            caches = [stage_cache_check(p, before[i][0]) for p, i in zip(proxies, slots)]
            draft = [[b.attention.owners[i].ring.clone() for b in full.draft.blocks] for i in slots]
            family.replay(mask_of(slots))
            if same_target and same_draft:
                checks = reference_gate(model, ref, [rids[j] for j in semantic], 6)
            else:
                # SGLang switches router GEMM tactics above 16 live tokens (BS2->BS3 in
                # target at 6 tok/req, BS3->BS4 in draft at 5 tok/req). Enforce discrete
                # or causal-anchor SGLang gates plus bit-exact slot-placement invariance.
                checks = []
                ref_bs = len(ref["rids"])
                for k, j in enumerate(semantic):
                    idx = ref["rids"].index(rids[j])
                    lo = k * 6
                    logits = ref["target_logits"].reshape(ref_bs, 6, 129280)[idx]
                    ref_verify = ref["verify_ids"].reshape(ref_bs, 6)[idx]
                    if same_draft:
                        assert torch.equal(model.verify_ids[lo:lo + 6], ref_verify)
                        assert torch.equal(model.target.sampler.sampled[lo:lo + 6], logits.argmax(-1))
                        assert int(model.target.sampler.count[k]) == int(ref["accepted"][idx])
                        m = metrics(model.target.logits[lo:lo + 6], logits)
                        assert m["finite"] and m["cosine"] > 0.995, ("cross-width logits", slots, k, m)
                        checks.append({"logits": m, "exact_discrete": True, "cross_router_boundary": "target"})
                    else:
                        assert int(model.verify_ids[lo]) == int(ref_verify[0])
                        assert 1 <= int(model.target.sampler.count[k]) <= 6
                        m0 = metrics(model.target.logits[lo:lo + 1], logits[:1])
                        assert m0["finite"] and m0["cosine"] > 0.995, ("cross-draft anchor logits", slots, k, m0)
                        checks.append({"anchor_logits": m0, "exact_anchor": True, "cross_router_boundary": "draft"})
            assert all(torch.equal(v, saved) for v, saved in frozen)
            after = full.control.tolist()
            assert all(after[i][6] == 0 for i in stopped)
            snap = {
                "verify": model.verify_ids[:width * 6].clone(),
                "logits": model.target.logits[:width * 6].clone(),
                "sampled": model.target.sampler.sampled[:width * 6].clone(),
                "count": model.target.sampler.count[:width].clone(),
                "after": [after[i][:11] for i in slots],
                "tokens": [full.tokens[i].clone() for i in slots],
                "rings": [[b.attention.owners[i].ring.clone() for b in full.draft.blocks] for i in slots],
            }
            if canonical is None:
                canonical = snap
            else:
                assert torch.equal(snap["verify"], canonical["verify"]), ("slot verify", slots)
                assert torch.equal(snap["logits"], canonical["logits"]), ("slot logits", slots)
                assert torch.equal(snap["sampled"], canonical["sampled"]), ("slot sampled", slots)
                assert torch.equal(snap["count"], canonical["count"]), ("slot count", slots)
                assert snap["after"] == canonical["after"], ("slot control", slots)
                assert all(torch.equal(a, b) for a, b in zip(snap["tokens"], canonical["tokens"])), ("slot tokens", slots)
                assert all(torch.equal(a, b) for ra, rb in zip(snap["rings"], canonical["rings"])
                           for a, b in zip(ra, rb)), ("slot draft rings", slots)
            for k, i in enumerate(slots):
                j = order[i]
                committed = finish_cache_check(proxies[k], caches[k], before[i][0], after[i][6])
                assert all(all(v.values()) for v in committed), ("target cache", slots, i)
                if same_target and same_draft:
                    written = torch.arange(before[i][0], after[i][0], device=full.device) % 128
                    ref_index = ref["rids"].index(rids[j])
                    for stage, block in enumerate(full.draft.blocks):
                        draft[k][stage][written] = ref["draft_rings"][ref_index][stage][written]
                        assert gate(metrics(block.attention.owners[i].ring, draft[k][stage]))
                if same_draft:
                    assert after[i][:11] == goal["after"][j][:11]
                    assert full.tokens[i, :after[i][2]].tolist() == outputs[j][:after[i][2]]
                else:
                    assert 1 <= after[i][6] <= int(model.target.sampler.count[k])
                    assert after[i][0] == before[i][0] + after[i][6]
                    assert after[i][2] == before[i][2] + after[i][6]
                    assert after[i][1] == int(full.tokens[i, after[i][2] - 1])
                    assert full.tokens[i, :before[i][2]].tolist() == outputs[j][:before[i][2]]
                assert full.tokens[i, after[i][2]:].eq(-1).all()
            results[mask_of(slots)] = {
                "checks": checks, "reference": goal["reference"], "reference_width": len(goal["live"]),
                "eos_isolation_exact": True, "target_commit_exact": True, "slot_invariant_exact": True}
            del frozen, caches, draft, snap
        del ref, canonical
    return results


def time_mask(family, mask, restore, *, arms=None):
    full = family.full
    full.budgets = tuple(200 if mask & (1 << i) else 5 for i in range(4))
    if arms is None:
        arms = ("full", "compact", "compact", "full")
        if mask == 5:
            arms += ("compact", "full", "full", "compact")
    result = {arm: {"windows": [], "first": [], "switch": []} for arm in arms}
    digest = None
    for arm in arms:
        restore()
        torch.cuda.synchronize()
        dist.barrier()
        live, samples = 15, []
        for step in range(41):
            key = live if arm == "compact" else 15
            family.replay(key)
            begin, end = family.events[key]
            end.synchronize()
            elapsed = begin.elapsed_time(end)
            if step < 2:
                result[arm]["first" if step == 0 else "switch"].append(elapsed)
            if step >= 5:
                samples.append(elapsed)
            controls = full.control.tolist()
            for i, c in enumerate(controls):
                assert c[0] == full.start_positions[i] + min(4 * (step + 1), full.budgets[i] - 1)
                assert c[6] == (4 if step == 0 or mask & (1 << i) else 0) and c[5] == 0
            live = mask_of(i for i, c in enumerate(controls) if not c[4])
            assert live == mask
        result[arm]["windows"].extend(statistics.mean(samples[i:i + 6]) for i in range(0, 36, 6))
        for i, row in enumerate(controls):
            generated = min(165, full.budgets[i])
            assert row[2] == generated and row[1] == full.tokens[i, generated - 1].item()
            assert full.tokens[i, generated:].eq(-1).all()
        tokens = full.tokens[:, :165].contiguous().cpu().numpy().tobytes()
        current = hashlib.sha256(tokens).hexdigest()
        assert digest is None or digest == current, ("fixed-AL trajectory diverged", mask, arm)
        digest = current
    return {"order": arms, "arms": result, "sha256": digest}


def evaluate(family, states, rings, anchors, rids, fixture, generation, output, *, regular_reference=None):
    full = family.full
    rank, device = dist.get_rank(), full.device

    def restore():
        full.import_prefix(states, rings, anchors)

    persisted = full.target.blocks + full.draft.blocks
    for model in family.models[:3]:
        for compact, original in zip(model.target.blocks + model.draft.blocks, persisted, strict=True):
            left, right = compact.moe.mega.args, original.moe.mega.args
            assert all(getattr(left, n) == getattr(right, n) for n in ("w1", "w2", "g1", "g2"))
    cp_sizes = []
    for model in family.models:
        sizes = {owner.args.cp_size for b in model.target.blocks if b.attention.ratio == 4
                 for owner in getattr(b.attention, "owners", (b.attention,))}
        assert len(sizes) == 1
        cp_sizes.append(sizes.pop())
    assert cp_sizes == [8 if max(full.start_positions) >= limit else 1
                        for limit in (262144, 262144, 262144, 131072)]

    full.budgets = (200,) * 4
    family.capture(states, rings, anchors)
    traces = []
    request = None
    roots = (fixture,) if regular_reference is None else (fixture, regular_reference)
    for root in roots:
        path = root / generation.name
        served = json.loads(path.read_bytes())
        assert served["request"]["rid"] == rids
        if request is not None:
            assert served["request"]["input_ids"] == request["input_ids"]
        request = served["request"]
        expected = [v["output_ids"] for v in served["response"]]
        trace = check_natural(family, rings, rids, root, expected, restore)
        traces.append((root, expected, trace))
    masks = check_eos_masks(family, states, rings, anchors, rids, traces)
    family.close()

    for width, model in enumerate(family.models, 1):
        counts = torch.full((width,), 4, device=device, dtype=torch.int32)
        launch = model.launch

        def fixed(name, tensors, *ints, counts=counts, launch=launch):
            if name == "Decide":
                tensors = (tensors[0], counts, *tensors[2:])
            return launch(name, tensors, *ints)
        model.launch = fixed
    full.budgets = (200,) * 4
    family.timing = True
    before_capture = torch.cuda.memory_allocated(device)
    family.capture(states, rings, anchors)
    capture_bytes = torch.cuda.memory_allocated(device) - before_capture
    assert set(family.nodes) == set(family.natural_nodes) == set(range(1, 16))
    timings = {mask: time_mask(family, mask, restore) for mask in (15, 7, 13, 5, 1, 4)}
    pair = timings[5]["arms"]
    arena = full.target.blocks[0].attention.inbox.handle.owner
    record = {"timings": timings, "masks": {mask: data["checks"] for mask, data in masks.items()},
                  "mask_isolation": {mask: {k: v for k, v in data.items() if k != "checks"}
                                  for mask, data in masks.items()}, "natural": traces[0][2],
                  "regular": traces[1][2] if len(traces) == 2 else [],
                  "nodes": family.nodes, "natural_nodes": family.natural_nodes, "host_nodes": 0,
                  "cp_sizes_bs1_to_4": cp_sizes, "pair_tensor_bytes": family.extra_bytes,
                  "family_capture_tensor_bytes": capture_bytes,
                  "pair_mailbox_bytes": family.extra_mailbox_bytes,
                  "nvls_reserved_bytes": arena.total_allocated_words * 8, "nvls_used_bytes": arena.used * 8,
                  "nvls_slab_bytes": [s.numel() * 8 for s, _ in arena.slabs],
                  "fixed_tokens_match": True}
    # Preserve bench_long's historical two-live and four-live result fields.
    record.update({field: {a: pair[a][field] for a in pair} for field in ("windows", "first", "switch")})
    record["token_sha256"] = {"full": timings[5]["sha256"], "compact": timings[5]["sha256"],
                                  "four_live": timings[15]["sha256"]}
    record["four_live"] = [sample for arm in timings[15]["arms"].values() for sample in arm["windows"]]
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, record)
    family.close()
    if rank == 0:
        summary = {}
        for mask in timings:
            assert len({r["timings"][mask]["sha256"] for r in ranks}) == 1
            arms = {}
            for arm in ("full", "compact"):
                arms[arm] = {}
                for field in ("windows", "first", "switch"):
                    values = [r["timings"][mask]["arms"][arm][field] for r in ranks]
                    tp_max = list(map(max, zip(*values, strict=True)))
                    arms[arm][field] = {"median_ms": statistics.median(tp_max), "tp_max_ms": tp_max}
                arms[arm]["tok_s"] = 4000 * mask.bit_count() / arms[arm]["windows"]["median_ms"]
            summary[mask] = dict(**arms, throughput_gain=arms["compact"]["tok_s"] / arms["full"]["tok_s"] - 1)
        assert all(r["nodes"] == record["nodes"] and r["natural_nodes"] == record["natural_nodes"]
                   for r in ranks)
        report = {"contexts": full.start_positions, "by_mask": summary, "ranks": ranks,
                      "stats": {arm: summary[5][arm] for arm in pair},
                      "four_live_ms": statistics.median(map(max, zip(*(r["four_live"] for r in ranks), strict=True)))}
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with Path(output).open("x") as stream:
            json.dump(report, stream)
        print({m: summary[m]["compact"]["windows"]["median_ms"] for m in timings}, flush=True)
    dist.barrier()
