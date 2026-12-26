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

"""Send the recorded request to the matching natural SGLang capture server."""

import argparse
import json
from urllib.request import Request, urlopen
import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.reproduce.fixtures import request, fixture_root, generation_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=int, choices=range(1, 5))
    parser.add_argument("width", type=int, choices=(4, 6))
    args = parser.parse_args()
    batch, width = args.batch, args.width
    out = fixture_root(batch, width) / generation_name(batch)
    if out.exists():
        raise FileExistsError(out)
    payload = request(batch, width)
    req = Request(
        "http://127.0.0.1:31884/generate",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=3600) as response:
        result = json.load(response)
    items = [result] if batch == 1 else result
    params = payload["sampling_params"]
    budgets = [
        p["max_new_tokens"]
        for p in (params if isinstance(params, list) else [params] * batch)
    ]
    assert [len(i["output_ids"]) for i in items] == budgets
    out.write_text(json.dumps(dict(request=payload, response=result)))
    print(out)


if __name__ == "__main__":
    main()
