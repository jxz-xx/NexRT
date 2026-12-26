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

"""8xH200 End-to-End Parity Test: M=1 vs M=6 Self-Consistency, Natural AL, and SGLang Token Match."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import DSparkV41Engine
from nexrt.models.deepseek_v4_1_flash.prefill import PrefillRunner
from nexrt.models.deepseek_v4_1_flash.weights import load_weights


def run_generation(engine: DSparkV41Engine, prompt: list[int], max_new_tokens: int) -> tuple[list[int], float, list[int]]:
    # Capture CUDA Graph BEFORE prefill so warmup rounds never touch real KV caches!
    if engine._graph is None:
        engine.capture_graph()
    pr = PrefillRunner(engine)
    first_pred = pr.prefill([prompt])[0]

    # Set budget = max_new_tokens - 1 (since first_pred is token 0 at pos L!)
    engine.ctrl[:, 3] = max_new_tokens - 1
    engine.ctrl[:, 7] = 0  # natural greedy acceptance
    engine.ctrl[:, 9] = 1  # ignore_eos=1
    engine.output_tokens.zero_()

    accept_lens: list[int] = []
    stream = engine._graph_stream
    assert stream is not None

    while int(engine.ctrl[0, 4].item()) == 0:  # while not done
        with torch.cuda.stream(stream):
            engine.replay_round(stream)
        stream.synchronize()
        assert int(engine.status.item()) == 0, f"Status error: {engine.status.item()}"
        al = int(engine.ctrl[0, 5].item())
        accept_lens.append(al)
        if len(accept_lens) > max_new_tokens + 5:
            break

    n_gen = int(engine.ctrl[0, 2].item())
    out = [first_pred] + engine.output_tokens[0, :n_gen].cpu().tolist()
    # Note: first round of M=6 starts with NOISE proposals (accept_len=1), so steady AL is accept_lens[1:]!
    steady_al = sum(accept_lens[1:]) / max(1, len(accept_lens[1:])) if len(accept_lens) > 1 else float(accept_lens[0])
    return out[:max_new_tokens], steady_al, accept_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--ref-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device(f"cuda:{local_rank}")

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    prompts_file = Path(os.environ.get("DSV41_PROMPTS_FILE", str(fixtures_dir / "prompts_8k.json")))
    prompt = json.loads(prompts_file.read_text())["prompts"][0][: args.prompt_len]

    mw = load_weights(C.CKPT_DIR, device=dev, load_draft=True, load_engram=True)

    # 1. Pure autoregressive M=1
    eng_m1 = DSparkV41Engine(mw, batch_size=1, verify_width=1, max_seq_len=args.prompt_len + 256, max_out_tokens=256)
    toks_m1, _, _ = run_generation(eng_m1, prompt, args.max_new_tokens)
    del eng_m1
    torch.cuda.empty_cache()
    dist.barrier()

    # 2. Full 0-host-node CUDA Graph DSpark M=6 (natural greedy acceptance!)
    eng_m6 = DSparkV41Engine(mw, batch_size=1, verify_width=6, max_seq_len=args.prompt_len + 256, max_out_tokens=256)
    toks_m6, steady_al, als = run_generation(eng_m6, prompt, args.max_new_tokens)
    del eng_m6
    torch.cuda.empty_cache()
    dist.barrier()

    if local_rank == 0:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(C.CKPT_DIR), trust_remote_code=True)
        exact_match = (toks_m1 == toks_m6)
        first_diff = next((i for i, (a, b) in enumerate(zip(toks_m1, toks_m6)) if a != b), -1)
        print(f"\n=== E2E Greedy Parity (prompt_len={args.prompt_len}, gen={args.max_new_tokens}) ===", flush=True)
        print(f"  M=1 vs M=6 exact match: {exact_match} (first_diff={first_diff})", flush=True)
        print(f"  M=6 natural steady AL:  {steady_al:.3f} (per-round ALs: {als})", flush=True)
        print(f"  Generated text:\n{tok.decode(toks_m6)}", flush=True)

        if args.ref_json and args.ref_json.exists():
            ref = json.loads(args.ref_json.read_text())
            ref_toks = ref["tokens"][: args.max_new_tokens]
            n_match = sum(a == b for a, b in zip(toks_m6, ref_toks))
            first_ref_diff = next((i for i, (a, b) in enumerate(zip(toks_m6, ref_toks)) if a != b), -1)
            print(f"  vs SGLang ref match: {n_match}/{len(ref_toks)} (first_diff={first_ref_diff})", flush=True)

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({
                "prompt_len": args.prompt_len,
                "max_new_tokens": args.max_new_tokens,
                "toks_m1": toks_m1,
                "toks_m6": toks_m6,
                "exact_m1_m6": exact_match,
                "steady_al": steady_al,
                "als": als,
                "text": tok.decode(toks_m6),
            }, indent=2) + "\n")
        assert exact_match, f"M=1 vs M=6 diverged at index {first_diff}: {toks_m1[first_diff]} vs {toks_m6[first_diff]}"

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
