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

"""Exact 8K prompt requests, reference locations, and optional recorded benchmark digests."""

import gzip
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def evidence():
    """Load an optional recorded baseline archive specified by NEXRT_DSV4_EVIDENCE."""
    raw = os.environ.get("NEXRT_DSV4_EVIDENCE", "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_file():
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def request(batch, width):
    with gzip.open(HERE / "requests-8k.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)[f"b{batch}m{width}"]


def fixture_root(batch, width):
    return Path(os.environ["NEXRT_FIXTURES"]) / f"b{batch}" / f"m{width}"


def generation_name(batch):
    return "generation-" + "-".join(["8192"] * batch) + ".json"


def verify_prompts(batch, width):
    wanted = request(batch, width)
    actual = json.loads(
        (fixture_root(batch, width) / generation_name(batch)).read_text(encoding="utf-8")
    )["request"]
    assert actual == wanted, f"reference request mismatch, BS={batch} M={width}"
    ids = wanted["input_ids"] if batch > 1 else [wanted["input_ids"]]
    assert list(map(len, ids)) == [8192] * batch
    archive = evidence()
    if archive is not None:
        hashes = [
            hashlib.sha256(json.dumps(p, separators=(",", ":")).encode()).hexdigest()
            for p in ids
        ]
        assert hashes == archive["shapes"][f"b{batch}m{width}"]["prompt_sha256_json"]
