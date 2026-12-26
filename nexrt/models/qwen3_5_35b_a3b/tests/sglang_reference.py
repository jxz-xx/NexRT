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

"""Greedy references from a running SGLang server for vs_sglang.py: output tokens with their
logprobs and the top-20 logprobs per step, for a short chat prompt and real-document chat prompts of
exact lengths (real_prompts.py). Start the server on the same BF16 checkpoint first, e.g.

  python3 -m sglang.launch_server --model-path $NEXRT_MODEL_DIR --tp 2 --port 31455 \\
      --disable-radix-cache
  python3 -m nexrt.models.qwen3_5_35b_a3b.tests.sglang_reference --port 31455 --out ref.json
"""

import argparse
import json
import urllib.request

from transformers import AutoTokenizer

from nexrt.models.qwen3_5_35b_a3b.config import MODEL_DIR
from nexrt.models.qwen3_5_35b_a3b.real_prompts import build_real_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31455)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="2048,8192,16384", help="real-prompt lengths (tokens)")
    ap.add_argument("--new-tokens", type=int, default=64)
    cli = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    short = tok.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True,
        tokenize=True,
    )
    cases = [("short", short if isinstance(short, list) else short["input_ids"])]
    cases += [(f"real{L}", build_real_prompt(int(L), tok)) for L in cli.lengths.split(",") if L]
    res = []
    for name, ids in cases:
        ids = [int(x) for x in ids]
        body = {
            "input_ids": ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": cli.new_tokens},
            "return_logprob": True,
            "top_logprobs_num": 20,
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{cli.port}/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1200) as r:
            o = json.loads(r.read())
        m = o["meta_info"]
        res.append(
            {
                "name": name,
                "input_ids": ids,
                "output_ids": o["output_ids"],
                "token_logprobs": [[x[0], x[1]] for x in m["output_token_logprobs"]],
                "top_logprobs": [[[y[0], y[1]] for y in step] for step in m["output_top_logprobs"]],
                "text": o["text"],
            }
        )
        print(
            f"[sglang ref] {name}: prompt {len(ids)}, {len(o['output_ids'])} tokens: {o['text'][:80]!r}"
        )
    with open(cli.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
