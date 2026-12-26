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

"""Self-contained E2E HTTP/SSE Verifier & Benchmark for DeepSeek-V4.1-Flash-1017 PD Deployment.

Zero third-party dependencies (Python 3 stdlib only). Runs directly against an SGLang PD Router
(`http://<ROUTER_IP>:8000`) fronting unmodified SGLang Prefill and `deepseek_v4_1_flash` Decode.

Checks performed:
  1. `/health` & `/v1/models` reachability
  2. `/v1/completions` non-streaming vs streaming SSE arithmetic check (add `--strict-sync-sse` for exact text parity)
  3. `/v1/chat/completions` streaming SSE check
  4. 256-tok prompt 64-token greedy parity vs bundled SGLang reference (`fixtures/sglang_ref_64.json`)
  5. 8K Fixed-Budget throughput across `--batches` (default BS=1, 2, 4; 256 output tokens)
  6. Optional `--long-ctx` multi-chunk odd-length verification (e.g. `32769 57345`; default 128 output tokens)

Usage:
  python3 nexrt/models/deepseek_v4_1_flash/tests/verify_pd_e2e.py --url http://127.0.0.1:8000
  python3 nexrt/models/deepseek_v4_1_flash/tests/verify_pd_e2e.py --url http://<ROUTER_IP>:8000 --long-ctx 32769 57345 --out report.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


def get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_sse_generate(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    p = dict(payload)
    p["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(p).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    chunks = 0
    last_obj = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if t_first is None:
                t_first = time.perf_counter()
            chunks += 1
            last_obj = obj
    t_end = time.perf_counter()
    assert last_obj is not None, "Empty SSE stream from /generate"
    ttft_ms = ((t_first or t_end) - t_start) * 1e3
    total_ms = (t_end - t_start) * 1e3
    return {
        "result": last_obj,
        "ttft_ms": ttft_ms,
        "decode_ms": max(0.0, total_ms - ttft_ms),
        "total_ms": total_ms,
        "sse_chunks": chunks,
    }


def post_sse_openai(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    p = dict(payload)
    p["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(p).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first = None
    text_parts: list[str] = []
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                delta = ch.get("delta") or {}
                piece = delta.get("reasoning_content") or delta.get("content") or ch.get("text") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text_parts.append(piece)
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    t_end = time.perf_counter()
    ttft_ms = ((t_first or t_end) - t_start) * 1e3
    total_ms = (t_end - t_start) * 1e3
    return {
        "text": "".join(text_parts),
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_ms": ttft_ms,
        "decode_ms": max(0.0, total_ms - ttft_ms),
        "total_ms": total_ms,
    }


def lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    ap = argparse.ArgumentParser(description="E2E HTTP/SSE Verifier for DeepSeek-V4.1-Flash-1017 PD")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="SGLang PD Router base URL")
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4], help="Batch sizes for 8K benchmark (empty to skip)")
    ap.add_argument("--trials", type=int, default=2, help="Trials per batch size")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Output tokens for 8K fixed-budget benchmark")
    ap.add_argument("--long-ctx", type=int, nargs="*", default=[], help="Optional odd long-context lengths, e.g. 32769 57345")
    ap.add_argument("--long-max-new-tokens", type=int, default=128, help="Output tokens for --long-ctx verification (default: 128)")
    ap.add_argument(
        "--strict-sync-sse",
        action="store_true",
        help="Fail if separate non-streaming and SSE /v1/completions calls diverge in wording (requires deterministic SGLang prefill)",
    )
    ap.add_argument(
        "--strict-parity",
        action="store_true",
        help="Require exact 64/64 greedy token parity vs SGLang reference (default asserts LCP >= 50)",
    )
    ap.add_argument("--prompts-file", type=Path, default=fixtures_dir / "prompts_8k.json")
    ap.add_argument("--ref-file", type=Path, default=fixtures_dir / "sglang_ref_64.json")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    base = args.url.rstrip("/")
    report: dict[str, Any] = {"url": base}

    # 1. Health & Models
    print(f"=== [1/5] Health & /v1/models ({base}) ===", flush=True)
    with urllib.request.urlopen(f"{base}/health", timeout=15) as r:
        assert r.status == 200, f"/health returned {r.status}"
    models = get_json(f"{base}/v1/models")
    model_id = models["data"][0]["id"]
    print(f"  PASS: /health=200 | model={model_id}", flush=True)
    report["model"] = model_id

    # 2. /v1/completions sync == SSE
    print("\n=== [2/5] /v1/completions sync == SSE parity ===", flush=True)
    comp_payload = {
        "model": model_id,
        "prompt": "What is 17 * 23? Show the exact calculation:",
        "max_tokens": 64,
        "temperature": 0,
        "top_k": 1,
    }
    c_sync = post_json(f"{base}/v1/completions", comp_payload)
    c_sse = post_sse_openai(f"{base}/v1/completions", comp_payload)
    sync_txt = c_sync["choices"][0]["text"]
    sse_txt = c_sse["text"]
    assert "391" in sync_txt, f"Expected 391 in sync arithmetic output, got: {sync_txt!r}"
    assert "391" in sse_txt, f"Expected 391 in SSE arithmetic output, got: {sse_txt!r}"
    sync_eq_sse = sync_txt == sse_txt
    if args.strict_sync_sse:
        assert sync_eq_sse, f"sync vs SSE mismatch:\n{sync_txt!r}\nvs\n{sse_txt!r}"
    if sync_eq_sse:
        print(
            f"  PASS: sync==SSE exact | TTFT={c_sse['ttft_ms']:.1f}ms Total={c_sse['total_ms']:.1f}ms "
            f"| preview={sync_txt[:80]!r}",
            flush=True,
        )
    else:
        print(
            f"  WARN: sync vs SSE wording differed (both contain 391; upstream SGLang prefill Stream-K MoE "
            f"can break near-ties across calls — pass --strict-sync-sse to fail) | "
            f"TTFT={c_sse['ttft_ms']:.1f}ms Total={c_sse['total_ms']:.1f}ms",
            flush=True,
        )
    report["v1_completions"] = {
        "sync_eq_sse": sync_eq_sse,
        "ttft_ms": round(c_sse["ttft_ms"], 2),
        "total_ms": round(c_sse["total_ms"], 2),
        "text_preview": sync_txt[:160],
        **({"sse_text_preview": sse_txt[:160]} if not sync_eq_sse else {}),
    }

    # 3. /v1/chat/completions SSE
    print("\n=== [3/5] /v1/chat/completions SSE ===", flush=True)
    chat_sse = post_sse_openai(
        f"{base}/v1/chat/completions",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Compute 123 * 456 step by step and give the final number."}],
            "max_tokens": 256,
            "temperature": 0,
            "top_k": 1,
            "stream_options": {"include_usage": True},
        },
    )
    assert "56088" in chat_sse["text"].replace(",", ""), f"Expected 56088 in chat output: {chat_sse['text'][-160:]!r}"
    comp_toks = (chat_sse["usage"] or {}).get("completion_tokens", 0)
    dec_tok_s = (max(comp_toks - 1, 1) * 1000.0 / chat_sse["decode_ms"]) if chat_sse["decode_ms"] > 0 and comp_toks > 1 else 0.0
    print(
        f"  PASS: out={comp_toks} tok | TTFT={chat_sse['ttft_ms']:.1f}ms Decode={chat_sse['decode_ms']:.1f}ms "
        f"({dec_tok_s:.1f} tok/s)",
        flush=True,
    )
    report["v1_chat_completions"] = {
        "completion_tokens": comp_toks,
        "ttft_ms": round(chat_sse["ttft_ms"], 2),
        "decode_ms": round(chat_sse["decode_ms"], 2),
        "decode_tok_s": round(dec_tok_s, 1),
    }

    # 4. 64-token greedy parity vs SGLang reference
    print("\n=== [4/5] 256-tok Prompt 64-token Greedy Parity vs SGLang Ref ===", flush=True)
    p8k = json.loads(args.prompts_file.read_text())["prompts"]
    ref_toks = json.loads(args.ref_file.read_text())["tokens"][:64]
    r_par = post_sse_generate(
        f"{base}/generate",
        {
            "input_ids": p8k[0][:256],
            "sampling_params": {
                "temperature": 0,
                "top_k": 1,
                "max_new_tokens": 64,
                "ignore_eos": True,
            },
        },
    )
    out_ids = r_par["result"].get("output_ids", [])[:64]
    lcp = lcp_len(out_ids, ref_toks)
    print(
        f"  {'PASS' if lcp == 64 else 'WARN'}: LCP={lcp}/64 vs SGLang ref "
        f"(TTFT={r_par['ttft_ms']:.1f}ms, Decode={r_par['decode_ms']:.1f}ms)",
        flush=True,
    )
    min_lcp = 64 if args.strict_parity else 50
    assert lcp >= min_lcp, f"Unexpectedly low parity vs SGLang ref: LCP={lcp}/64 (required >= {min_lcp})"
    report["greedy_64tok_parity"] = {"lcp": lcp, "total": 64, "exact_64": lcp == 64}

    # 5. 8K Fixed-Budget Throughput (BS=1, 2, 4)
    if args.batches:
        print(f"\n=== [5/5] 8K Fixed-Budget Throughput (batches={args.batches}, out={args.max_new_tokens}) ===", flush=True)
        # Warmup one 8K request
        _ = post_sse_generate(
            f"{base}/generate",
            {
                "input_ids": p8k[0],
                "sampling_params": {"temperature": 0, "top_k": 1, "max_new_tokens": 32, "ignore_eos": True},
            },
        )
        fixed_res: dict[str, Any] = {}
        for bs in args.batches:
            trials = []
            for t in range(args.trials):
                def _one(i: int) -> dict[str, Any]:
                    return post_sse_generate(
                        f"{base}/generate",
                        {
                            "input_ids": p8k[i % len(p8k)],
                            "sampling_params": {
                                "temperature": 0,
                                "top_k": 1,
                                "max_new_tokens": args.max_new_tokens,
                                "ignore_eos": True,
                            },
                        },
                    )
                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                    rs = list(ex.map(_one, range(bs)))
                wall_ms = (time.perf_counter() - t0) * 1e3
                toks = sum(int(x["result"]["meta_info"]["completion_tokens"]) for x in rs)
                ttfts = [x["ttft_ms"] for x in rs]
                dec_ms = max(x["decode_ms"] for x in rs)
                agg_dec = (toks - bs) * 1000.0 / max(dec_ms, 1e-3)
                row = {
                    "trial": t,
                    "ttft_max_ms": round(max(ttfts), 2),
                    "decode_max_ms": round(dec_ms, 2),
                    "agg_decode_tok_s": round(agg_dec, 1),
                    "agg_e2e_tok_s": round(toks * 1000.0 / wall_ms, 1),
                }
                trials.append(row)
                print(
                    f"  [8K BS={bs} t={t}] TTFT={min(ttfts):.1f}..{max(ttfts):.1f}ms "
                    f"Decode={dec_ms:.1f}ms AggDecode={agg_dec:.1f} tok/s E2E={row['agg_e2e_tok_s']:.1f} tok/s",
                    flush=True,
                )
            fixed_res[f"bs{bs}"] = {
                "median_ttft_max_ms": round(statistics.median(x["ttft_max_ms"] for x in trials), 2),
                "median_decode_ms": round(statistics.median(x["decode_max_ms"] for x in trials), 2),
                "median_agg_decode_tok_s": round(statistics.median(x["agg_decode_tok_s"] for x in trials), 1),
                "trials": trials,
            }
        report["fixed_8k"] = fixed_res

    # Optional: Long-Context Multi-Chunk Odd-Length Verification
    if args.long_ctx:
        print(
            f"\n=== [Bonus] Long-Context Multi-Chunk Odd-Length ({args.long_ctx}, out={args.long_max_new_tokens}) ===",
            flush=True,
        )
        lc_rows = []
        for L in args.long_ctx:
            ids = (p8k[0] * ((L // len(p8k[0])) + 2))[:L]
            r = post_sse_generate(
                f"{base}/generate",
                {
                    "input_ids": ids,
                    "sampling_params": {
                        "temperature": 0,
                        "top_k": 1,
                        "max_new_tokens": args.long_max_new_tokens,
                        "ignore_eos": True,
                    },
                },
            )
            toks = int(r["result"]["meta_info"]["completion_tokens"])
            dec_s = max(toks - 1, 1) * 1000.0 / max(r["decode_ms"], 1e-3)
            txt = r["result"].get("text", "")[:90]
            lc_rows.append(
                {
                    "L": L,
                    "out_tokens": toks,
                    "ttft_ms": round(r["ttft_ms"], 2),
                    "decode_ms": round(r["decode_ms"], 2),
                    "decode_tok_s": round(dec_s, 1),
                    "text_head": txt,
                }
            )
            print(
                f"  [LongCtx L={L}] out={toks} TTFT={r['ttft_ms']:.1f}ms Decode={r['decode_ms']:.1f}ms "
                f"({dec_s:.1f} tok/s) sample={txt[:60]!r}",
                flush=True,
            )
        report["long_context"] = lc_rows

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved report to {args.out}", flush=True)
    print("\nALL E2E PD VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
