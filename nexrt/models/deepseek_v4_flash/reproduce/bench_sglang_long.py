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

"""Measure fixed-AL BS4/M6 SGLang rounds from real long-context requests."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path
from urllib.request import Request, urlopen


MIXED = (262144, 131072, 8192, 251)
CASES = {
    "64k": ("mid", (65536,) * 4),
    "128k": ("mid", (131072,) * 4),
    "256k": ("long", (262144,) * 4),
    "mixed": ("mixed", MIXED),
    "two-live": ("mixed", MIXED),
}


def generate(rids, prompts, budgets):
    payload = {
        "rid": rids,
        "input_ids": prompts,
        "sampling_params": [
            dict(temperature=0, top_k=1, ignore_eos=True, max_new_tokens=n)
            for n in budgets
        ],
    }
    req = Request(
        "http://127.0.0.1:31885/generate",
        json.dumps(payload, separators=(",", ":")).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=1200) as response:
        items = json.load(response)
    assert [item["meta_info"]["completion_tokens"] for item in items] == budgets


def run_trial(fixtures, out, case, trial):
    group, lengths = CASES[case]
    name = "generation-" + "-".join(map(str, lengths)) + ".json"
    prompts = json.loads((fixtures / group / "b4/m6" / name).read_bytes())["request"]["input_ids"]
    assert tuple(map(len, prompts)) == lengths
    rids = [f"bench-{out.name}-{case}-{trial}-r{i}" for i in range(4)]
    budgets = [200, 5, 200, 5] if case == "two-live" else [200] * 4
    generate(rids, prompts, budgets)
    hashes = [
        hashlib.sha256(json.dumps(p, separators=(",", ":")).encode()).hexdigest()
        for p in prompts
    ]
    with (out / f"{case}-trial-{trial}.json").open("x") as f:
        json.dump(dict(rids=rids, context=lengths, budgets=budgets, prompt_sha256=hashes), f)


def rank_windows(records, sample):
    rids = sample["rids"]
    positions = dict(zip(rids, sample["context"], strict=True))
    live = {rid for rid, budget in zip(rids, sample["budgets"], strict=True) if budget == 200}
    times = {}
    for event in records:
        batch = event["rids"]
        if rids[0] not in batch:
            continue
        actual = dict(zip(batch, event["positions"], strict=True))
        step, remainder = divmod(actual[rids[0]] - positions[rids[0]], 4)
        assert remainder == 0 and step >= 0
        if step >= 41:
            continue
        # Overlap can dispatch one extra BS4 graph before the short requests retire.
        if step == 0 or (step == 1 and len(batch) == 4):
            expected = set(rids)
        else:
            expected = live
        assert actual == {rid: positions[rid] + 4 * step for rid in expected}
        assert len(batch) == event["bs"] == len(expected)
        assert event["M"] == 6 and event["cache"] == "hot"
        assert event["draft_cuda_graph"] and event["target_cuda_graph"]
        assert event["accepted"] == [4] * len(batch)
        assert event["next_positions"] == [p + 4 for p in event["positions"]]
        assert step not in times
        times[step] = event["scheduler_gpu_ms"]
    assert times.keys() == set(range(41))
    return [
        statistics.mean(times[j] for j in range(start, start + 6))
        for start in range(5, 41, 6)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--fixtures", type=Path, help="Parent of {mid,long,mixed}/b4/m6")
    parser.add_argument("--trials", type=int, choices=(2, 4), default=4)
    parser.add_argument("--report-only", action="store_true", help="Read saved trials and per-rank events")
    args = parser.parse_args()
    out = Path(os.environ["NEXRT_OUT"])
    if not args.report_only:
        if args.fixtures is None:
            parser.error("--fixtures is required for live measurement")
        if any(out.glob("*-trial-*.json")):
            parser.error("Use a fresh NEXRT_OUT for a live pass, or --report-only for an existing pass")
        out.mkdir(parents=True, exist_ok=True)
        for trial in range(args.trials):
            order = args.cases if trial % 2 == 0 else reversed(args.cases)
            for case in order:
                run_trial(args.fixtures, out, case, trial)
        # A final short request drains asynchronous worker events from the last trial.
        generate([f"flush-{out.name}-0", f"flush-{out.name}-1"], [[1] * 32, [2] * 32], [9, 9])

    records = [
        list(map(json.loads, (out / "events-m6" / f"rank{i}.jsonl").read_text().splitlines()))
        for i in range(8)
    ]
    results = {}
    for case in args.cases:
        samples = [
            json.loads((out / f"{case}-trial-{i}.json").read_text()) for i in range(args.trials)
        ]
        _, lengths = CASES[case]
        budgets = [200, 5, 200, 5] if case == "two-live" else [200] * 4
        for sample in samples:
            assert sample["context"] == list(lengths) and sample["budgets"] == budgets
            assert len(set(sample["rids"])) == 4 and sample["prompt_sha256"] == samples[0]["prompt_sha256"]
        ranks = [
            [value for sample in samples for value in rank_windows(rows, sample)]
            for rows in records
        ]
        windows = list(map(max, zip(*ranks, strict=True)))
        ms = statistics.median(windows)
        active = budgets.count(200)
        results[case] = dict(
            median_ms=ms, windows_ms=windows, rank_windows_ms=ranks, initial_bs=4,
            active_bs=active, al_per_active=4, contexts=list(lengths),
            tok_s=active * 4000 / ms, prompt_sha256=samples[0]["prompt_sha256"],
        )
        print(f"{case}: {ms:.4f} ms, {active * 4000 / ms:.1f} tok/s")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
