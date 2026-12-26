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

"""Read the actual TP-local SGLang round for the matching batch and positions."""

import json
import torch
import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.tools.check_sglang import metrics
from nexrt.models.deepseek_v4_flash.tools.check_batch2 import layer_metrics, gate, reference_to_device


def first_reference(root, rids, positions, rank, device):
    """Read metadata lazily on the GPU host, then transfer only the matched round."""
    wanted = dict(zip(rids, positions))
    for path in sorted((root / "rounds").glob(f"round*-rank{rank}.pt")):
        value = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        actual = dict(zip(value["rids"], value["position"].tolist()))
        if actual == wanted:
            return path.name, reference_to_device(value, device)
    raise RuntimeError(f"No actual batched reference for {wanted}")


def reference_gate(batch, reference, rids, rows, *, model_slots=None):
    checks = []
    slots = range(len(rids)) if model_slots is None else model_slots
    batch_size = len(reference["rids"])
    for request, rid in zip(slots, rids, strict=True):
        index = reference["rids"].index(rid)
        lo = request * rows
        values = layer_metrics(batch, reference, index, request, rows)
        logits = reference["target_logits"].reshape(batch_size, rows, 129280)[index]
        values["logits"] = metrics(batch.target.logits[lo : lo + rows], logits)
        discrete = (
            torch.equal(
                batch.verify_ids[lo : lo + rows],
                reference["verify_ids"].reshape(batch_size, rows)[index],
            )
            and torch.equal(
                batch.target.sampler.sampled[lo : lo + rows], logits.argmax(-1)
            )
            and int(batch.target.sampler.count[request])
            == int(reference["accepted"][index])
        )
        assert discrete and all(gate(value) for value in values.values()), (
            "timing-arm SGLang gate",
            request,
            discrete,
            [(k, v) for k, v in values.items() if not gate(v)][:3],
        )
        checks.append(
            dict(
                request=request,
                passed=True,
                exact_discrete=True,
                relative_l2=max(v["relative_l2"] for v in values.values()),
                max_over_peak=max(v["max_over_peak"] for v in values.values()),
            )
        )
    return checks


def prefixes(root, context, batch, rank, device):
    generation = root / ("generation-" + "-".join([str(context)] * batch) + ".json")
    rids = json.loads(generation.read_text())["request"]["rid"]
    base = root / "pair-start" if (root / "pair-start" / rids[0]).exists() else root
    return rids, [
        torch.load(
            base / rid / f"prefill-rank{rank}.pt",
            weights_only=True,
            map_location=device,
        )
        for rid in rids
    ]
