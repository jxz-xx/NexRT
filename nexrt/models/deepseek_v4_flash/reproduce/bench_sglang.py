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

"""Time a static-width SGLang server at BS1–4 and validate all TP-local windows."""

import argparse
import json
import os
from pathlib import Path
import statistics
from urllib.request import Request, urlopen

import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.reproduce.fixtures import request


def send(batch, width, trial, budget):
    ids = request(batch, width)["input_ids"]
    ids = [ids] if batch == 1 else ids
    assert list(map(len, ids)) == [8192] * batch
    payload = dict(
        input_ids=ids,
        rid=[f"perf-m{width}-b{batch}-t{trial}-r{i}" for i in range(batch)],
        sampling_params=dict(
            temperature=0, top_k=1, max_new_tokens=budget, ignore_eos=True
        ),
    )
    req = Request(
        "http://127.0.0.1:31885/generate",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=240) as response:
        result = json.load(response)
    assert len(result) == batch and all(
        v["meta_info"]["completion_tokens"] == budget for v in result
    )


def rank_windows(path, width):
    rows = {}
    with path.open() as file:
        for line in file:
            rec = json.loads(line)
            rids = rec["rids"]
            batch = len(rids)
            if not rids or not rids[0].startswith(f"perf-m{width}-b{batch}-t"):
                continue
            trial = int(rids[0].split("-t")[1].split("-")[0])
            if not 0 <= trial < 4:
                continue
            if set(rids) != {
                f"perf-m{width}-b{batch}-t{trial}-r{i}" for i in range(batch)
            }:
                continue
            pos = rec["positions"][0]
            if not 8212 <= pos < 8572:
                continue
            assert rec["positions"] == [pos] * batch and rec["accepted"] == [4] * batch
            assert (
                rec["M"] == width
                and rec["draft_cuda_graph"]
                and rec["target_cuda_graph"]
            )
            key = batch, trial, pos
            assert rec["cache"] == "hot" and key not in rows
            rows[key] = rec["scheduler_gpu_ms"]
    return {
        b: [
            statistics.mean(rows[b, t, 8192 + 4 * i] for i in range(off, off + 6))
            for t in range(4)
            for off in range(5, 95, 6)
        ]
        for b in range(1, 5)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=(4, 6))
    parser.add_argument(
        "--events",
        type=Path,
        help="Reduce events from an existing server run without sending requests",
    )
    args = parser.parse_args()
    out = Path(os.environ["NEXRT_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    width = args.width
    if args.events is None:
        for trial in range(4):
            for batch in (1, 2, 3, 4) if trial % 2 == 0 else (4, 3, 2, 1):
                send(batch, width, trial, 381)
        # A final short request drains the asynchronous worker's last completion.
        send(1, width, 99, 9)
    events = args.events or out / f"events-m{width}"
    rank_data = [rank_windows(events / f"rank{r}.jsonl", width) for r in range(8)]
    stats = {}
    for b in range(1, 5):
        per_rank = [r[b] for r in rank_data]
        windows = list(map(max, zip(*per_rank)))
        stats[b] = dict(
            median=statistics.median(windows), windows=windows, rank_windows=per_rank
        )
    (out / f"sglang-m{width}.json").write_text(json.dumps(stats))
    print(width, [(b, o["median"]) for b, o in stats.items()])


if __name__ == "__main__":
    main()
