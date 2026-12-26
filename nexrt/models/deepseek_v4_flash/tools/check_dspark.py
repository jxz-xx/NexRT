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

"""Compare one continuous fixed-width DSpark graph against real SGLang multi-round decode."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
import torch.distributed as dist
from nexrt.models.deepseek_v4_flash.tools.check_sglang import metrics
from nexrt.models.deepseek_v4_flash.dspark import DSparkM8
from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import live_checkpoint


def gate(m):
    return m["finite"] and m["relative_l2"] <= 0.01 and m["max_over_peak"] <= 0.04


def stage_cache_check(model, position):
    """Snapshot committed state and poison only unpublished compressed rows."""
    snapshots = []
    for block in model.target.blocks:
        a = block.attention
        names = ["ring"]
        if a.ratio:
            names += ["past_u", "past_g"]
        if a.ratio == 4:
            names += ["past_iu", "past_ig"]
        state = {name: getattr(a, name).clone() for name in names}
        visible = position // (a.ratio or 1)
        prefix = {}
        if a.ratio:
            stop = min(a.capacity, (position + model.rows) // a.ratio + 2)
            for name, sentinel in [("cache", 9984.0)] + (
                [("icache", 9984.0), ("ik_payload", 112), ("ik_scale", 111.0)]
                if a.ratio == 4
                else []
            ):
                value = getattr(a, name)
                prefix[name] = value[:visible].clone()
                value[visible:stop].fill_(sentinel)
        snapshots.append((state, prefix))
    return snapshots


def finish_cache_check(model, snapshots, position, accepted):
    """Independent accepted-row scatter; rejected rows must leave history intact."""
    positions = torch.arange(position, position + accepted, device=model.device)
    checks = []
    for block, (state, prefix) in zip(model.target.blocks, snapshots):
        a = block.attention
        state["ring"][positions % 128] = a.window[127 : 127 + accepted]
        if a.ratio:
            for tag, weight in [("", "attn.compressor.ape")] + (
                [("i", "attn.indexer.compressor.ape")] if a.ratio == 4 else []
            ):
                u, g = "past_" + tag + "u", "past_" + tag + "g"
                slots = positions % state[u].shape[0]
                state[u][slots] = getattr(a, tag + "u")[:accepted]
                state[g][slots] = (
                    getattr(a, tag + "g")[:accepted]
                    + a.weights[weight][positions % a.ratio]
                )
        checks.append(
            {
                "committed_state_exact": all(
                    torch.equal(getattr(a, name), expected)
                    for name, expected in state.items()
                ),
                "published_prefix_unchanged": all(
                    torch.equal(getattr(a, name)[: expected.shape[0]], expected)
                    for name, expected in prefix.items()
                ),
            }
        )
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", type=int, choices=(4, 6), default=4)
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--max-position", type=int, help="Setup-only capacity larger than the reference prefix")
    p.add_argument("--owner-start-position", type=int,
                   help="Construct at this prefix, then exercise supported request reset to the fixture prefix")
    p.add_argument("--check-cache-state", action="store_true")
    p.add_argument("--require-hca-crossing", action="store_true",
                   help="Require publication and a later round consuming the next HCA row")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    prefill = torch.load(
        a.fixture / f"prefill-rank{rank}.pt", map_location=device, weights_only=True
    )
    refs = [
        torch.load(f, map_location=device, weights_only=True)
        for f in sorted(a.fixture.glob(f"round*-rank{rank}.pt"))
    ]
    assert refs and prefill["sglang_taps"] == [40, 41, 42]
    # A layer gate is mandatory; missing captures must not pass silently.
    for reference in refs:
        for kind, count in (("target", 43), ("draft", 3)):
            layers = reference[kind + "_layers"]
            assert set(layers) == set(range(count)), (kind, sorted(layers))
            for layer in layers.values():
                assert {"attn_input", "attn_output", "ffn_input", "ffn_output", "output"} <= set(layer)
    assert all(r["verify_ids"].numel() == a.rows for r in refs), "fixture verify size differs"
    reference_tokens = [prefill["anchor"]]
    for r in refs:
        reference_tokens += (
            r["emitted"].reshape(-1)[: int(r["accepted"].item())].tolist()
        )
    reference_tokens = reference_tokens[: a.tokens]
    assert len(reference_tokens) == a.tokens
    served = json.loads(
        (a.fixture.parent / f"generation-{prefill['context']}.json").read_text()
    )
    assert reference_tokens == served["response"]["output_ids"][: a.tokens]
    with live_checkpoint(device) as ckpt:
        if rank == 0:
            print("Loading target + three DSpark stages", flush=True)
        model = DSparkM8(
            ckpt,
            device,
            start_pos=prefill["context"] if a.owner_start_position is None else a.owner_start_position,
            max_position=a.max_position or prefill["context"] + 256,
            max_new_tokens=a.tokens,
            ignore_eos=True,
            rows=a.rows,
        )

    if a.max_position:
        for layer, block in enumerate(model.target.blocks):
            state = prefill["layers"][layer]["attention"]
            for name, value in list(state.items()):
                dest = getattr(block.attention, name)
                if value.shape != dest.shape:
                    assert name in ("cache", "icache", "ik_payload", "ik_scale")
                    assert value.shape[0] <= dest.shape[0] and value.shape[1:] == dest.shape[1:]
                    padded = torch.zeros_like(dest)
                    padded[:value.shape[0]].copy_(value)
                    state[name] = padded

    def reset():
        model.import_prefix(
            {i: s["attention"] for i, s in prefill["layers"].items()},
            prefill["draft_rings"],
            prefill["anchor"],
            position=prefill["context"],
        )

    reset()
    model()
    torch.cuda.synchronize()
    reset()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model()
    reset()
    records, passed = [], True
    expected_rings = [r.clone() for r in prefill["draft_rings"]]
    for i in range(a.tokens):
        if model.control[4].item():
            break
        position = int(model.control[0].item())
        remaining = a.tokens - int(model.control[2].item())
        snapshots = stage_cache_check(model, position) if a.check_cache_state else None
        graph.replay()
        torch.cuda.synchronize()
        actual = model.tokens[: int(model.control[2].item())].tolist()
        row = {
            "round": i,
            "position": position,
            "control": model.control.tolist(),
            "verify_ids": model.verify_ids.tolist(),
            "token_prefix_exact": actual == reference_tokens[: len(actual)],
        }
        if snapshots is not None:
            row["cache_state"] = finish_cache_check(
                model, snapshots, position, int(model.control[6].item())
            )
            passed &= all(all(check.values()) for check in row["cache_state"])
        reference = next((r for r in refs if r["position"] == position), None)
        if reference is not None:
            for kind, blocks in (
                ("target", model.target.blocks),
                ("draft", model.draft.blocks),
            ):
                if kind + "_layers" in reference:
                    row[kind + "_layers"] = {}
                    nrows = a.rows if kind == "target" else a.rows - 1
                    for layer, block in enumerate(blocks):
                        expected = reference[kind + "_layers"][layer]
                        row[kind + "_layers"][str(layer)] = {
                            key: metrics(value[:nrows], expected[key])
                            for key, value in (
                                ("attn_input", block.attn_hc.normalized),
                                ("attn_output", block.attention.output),
                                ("ffn_input", block.ffn_hc.normalized),
                                ("ffn_output", block.moe.output),
                                ("output", block.ffn_hc.residual_out),
                            )
                        }
                    passed &= all(
                        gate(m)
                        for layer in row[kind + "_layers"].values()
                        for m in layer.values()
                    )
            row["draft_residual"] = metrics(
                model.draft.blocks[-1].ffn_hc.residual_out[: a.rows - 1],
                reference["draft_residual"].reshape(a.rows - 1, 4, 4096),
            )
            row["draft_base"] = metrics(
                model.draft.base[: a.rows - 1].bfloat16().float(),
                reference["base_logits"].reshape(a.rows - 1, 16160),
            )
            features = reference["confidence_features"].reshape(a.rows - 1, 4096)
            row["confidence_features"] = metrics(model.draft.head.raw[: a.rows - 1], features)
            confidence = torch.nn.functional.linear(
                torch.cat(
                    (features, model.draft.w1[model.verify_ids[: a.rows - 1]]), dim=-1
                ).float(),
                model.draft.confidence_weight,
            )
            row["confidence"] = metrics(
                model.draft.confidence_raw[:, None], confidence[:, None]
            )
            row["draft_top1_exact"] = torch.equal(
                model.verify_ids[1:a.rows], reference["draft_tokens"].flatten()
            )
            row["same_verify_ids"] = torch.equal(
                model.verify_ids[:a.rows], reference["verify_ids"].flatten()
            )
            accepted = min(int(reference["accepted"].item()), remaining)
            row["accept_exact"] = (
                model.control[6].item() == accepted
                and model.control[0].item() == position + accepted
            )
            row["target_top1_exact"] = torch.equal(
                model.target.sampler.sampled[:a.rows],
                reference["target_logits"].reshape(a.rows, 129280).argmax(-1),
            )
            passed &= (
                row["draft_top1_exact"]
                and row["same_verify_ids"]
                and row["accept_exact"]
                and row["target_top1_exact"]
            )
            if row["same_verify_ids"]:
                row["target_logits"] = metrics(
                    model.target.logits[:a.rows], reference["target_logits"].reshape(a.rows, 129280)
                )
                row["target_taps"] = metrics(
                    model.draft.main_hidden[:a.rows],
                    reference["verify_hidden"].reshape(a.rows, 12288),
                )
                row["context_kv"] = [
                    metrics(k[:a.rows], v)
                    for k, v in zip(model.draft.context_kv, reference["context_kv"])
                ]
                positions = (
                    torch.arange(position, position + accepted, device=device) % 128
                )
                for before, after in zip(expected_rings, reference["draft_rings"]):
                    before[positions] = after[positions]
                row["draft_cache"] = [
                    metrics(b.attention.ring, v)
                    for b, v in zip(model.draft.blocks, expected_rings)
                ]
                passed &= all(
                    gate(m)
                    for m in (
                        row["target_logits"],
                        row["target_taps"],
                        *row["context_kv"],
                        *row["draft_cache"],
                    )
                )
            passed &= gate(row["draft_residual"]) and gate(row["draft_base"])
            passed &= gate(row["confidence_features"]) and gate(row["confidence"])
        else:
            passed = False
        passed &= row["token_prefix_exact"] and model.control[5].item() == 0
        records.append(row)
        if rank == 0:
            print(
                f"Round {i}: pos={position}, accepted={model.control[6].item()}, pass={passed}",
                flush=True,
            )
        agreed = torch.tensor(int(passed), device=device)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
        if not agreed.item():
            torch.save(
                {
                    "layers": {
                        kind: [
                            {
                                "attn_input": b.attn_hc.normalized.cpu(),
                                "attn_output": b.attention.output.cpu(),
                                "ffn_residual": b.attn_hc.residual_out.cpu(),
                                "ffn_input": b.ffn_hc.normalized.cpu(),
                                "ffn_output": b.moe.output.cpu(),
                                "output": b.ffn_hc.residual_out.cpu(),
                                "router_logits": b.moe.logits.cpu(),
                                "route_weights": b.moe.route_weights.cpu(),
                                "indices": b.moe.indices.cpu(),
                            }
                            for b in blocks
                        ]
                        for kind, blocks in (
                            ("target", model.target.blocks),
                            ("draft", model.draft.blocks),
                        )
                    },
                    "draft_hidden": model.draft.blocks[-1].ffn_hc.residual_out.cpu(),
                    "base": model.draft.base.cpu(),
                    "verify_ids": model.verify_ids.cpu(),
                    "main_hidden": model.draft.main_hidden.cpu(),
                    "target_logits": model.target.logits.cpu(),
                    "context_kv": [k.cpu() for k in model.draft.context_kv],
                },
                a.output / f"failure-rank{rank}.pt",
            )
            passed = False
            break
    passed &= model.tokens.tolist() == reference_tokens and model.control[4].item() == 1
    boundary = (prefill["context"] // 128 + 1) * 128
    crossing = {
        "boundary": boundary,
        "prefix_position": prefill["context"],
        "final_position": int(model.control[0]),
        "published": int(model.control[0]) >= boundary,
        "consumer_rounds": [r["round"] for r in records if r["position"] >= boundary],
    }
    if a.require_hca_crossing:
        passed &= crossing["published"] and bool(crossing["consumer_rounds"])
    result = {
        "rank": rank,
        "owner_start_position": model.start_pos,
        "verify_rows": a.rows,
        "passed": bool(passed),
        "rounds": records,
        "tokens": model.tokens.tolist(),
        "sglang_tokens": reference_tokens,
        "poison_future_and_check_commit": a.check_cache_state,
        "hca_crossing": crossing,
        "thresholds": {
            "relative_l2": 0.01,
            "max_over_peak": 0.04,
            "tokens_exact": True,
        },
    }
    ready = torch.tensor(int(passed), device=device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if ready.item():
        # Stop on an actual generated token with the same graph and cache commit.
        # This exercises EOS after partial accepts, then a replay after completion.
        eos = reference_tokens[min(10, a.tokens - 1)]
        end_at = reference_tokens.index(eos) + 1
        reset()
        model.control[8], model.control[9] = eos, 0
        if end_at == 1:
            model.control[4] = 1
        while not model.control[4].item():
            graph.replay()
            torch.cuda.synchronize()
        generated = int(model.control[2].item())
        eos_passed = (
            generated == end_at
            and model.tokens[:generated].tolist() == reference_tokens[:end_at]
        )
        eos_passed &= model.control[0].item() == prefill["context"] + end_at - 1
        rings = [
            b.attention.ring.clone() for b in model.target.blocks + model.draft.blocks
        ]
        control, tokens = model.control.clone(), model.tokens.clone()
        graph.replay()
        torch.cuda.synchronize()
        eos_passed &= torch.equal(model.control[:6], control[:6]) and torch.equal(
            model.tokens, tokens
        )
        eos_passed &= all(
            torch.equal(b.attention.ring, ring)
            for b, ring in zip(model.target.blocks + model.draft.blocks, rings)
        )
        result["eos"] = {
            "passed": bool(eos_passed),
            "id": eos,
            "generated": generated,
            "post_done_replay_unchanged": bool(eos_passed),
        }
        passed &= eos_passed
        result["passed"] = bool(passed)
        ready.fill_(int(passed))
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if ready.item() and model.target.indexer_cp is not None:
        # One rank's CP failure must suppress the entire TP8 round, including
        # token emission and committed target/draft state. This uses the same
        # captured full graph and its production status propagation.
        reset()
        snapshots = stage_cache_check(model, prefill["context"])
        draft_rings = [b.attention.ring.clone() for b in model.draft.blocks]
        tokens_before = model.tokens.clone()
        count_before = int(model.control[2])
        if rank == 3:
            model.target.indexer_cp.status.fill_(1)
        dist.barrier()
        failure_checks = []
        for _ in range(2):
            graph.replay()
            torch.cuda.synchronize()
            cache_checks = finish_cache_check(model, snapshots, prefill["context"], 0)
            failure_checks.append(
                int(model.control[0]) == prefill["context"]
                and int(model.control[2]) == count_before
                and int(model.control[5]) != 0
                and int(model.control[6]) == 0
                and torch.equal(model.tokens, tokens_before)
                and all(all(c.values()) for c in cache_checks)
                and all(torch.equal(b.attention.ring, ring)
                        for b, ring in zip(model.draft.blocks, draft_rings))
            )
        reset_rejected = True
        if rank == 3:
            try:
                model.target.import_prefix(
                    {i: state["attention"] for i, state in prefill["layers"].items()},
                    prefill["context"],
                )
                reset_rejected = False
            except RuntimeError as error:
                reset_rejected = "CP mailbox failed" in str(error)
        result["cp_failure"] = {
            "passed": all(failure_checks) and reset_rejected,
            "two_replays_no_emission_or_commit": failure_checks,
            "failed_owner_reset_rejected": reset_rejected,
        }
        passed &= result["cp_failure"]["passed"]
        result["passed"] = bool(passed)
        ready.fill_(int(passed))
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    gathered = [None] * 8
    dist.all_gather_object(gathered, result)
    if rank == 0:
        (a.output / "results.json").write_text(json.dumps(gathered, indent=2) + "\n")
        print("Complete DSpark correctness:", bool(ready.item()), flush=True)
    graph.reset()
    dist.barrier()
    dist.destroy_process_group()
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
