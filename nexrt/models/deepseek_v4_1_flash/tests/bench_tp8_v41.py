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

"""8xH200 TP8 Bring-Up, Zero-Host-Node Audit, Unprofiled Benchmark, and CUPTI Profiler for dsv41_flash."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from nexrt.models.deepseek_v4_1_flash import config as C
from nexrt.models.deepseek_v4_1_flash.engine import DSparkV41Engine
from nexrt.models.deepseek_v4_1_flash.weights import load_weights


def audit_graph_nodes(graph: torch.cuda.CUDAGraph) -> dict[str, int]:
    """Query CUDA runtime for exact node counts inside captured CUDAGraph (must have 0 host nodes!)."""
    # PyTorch exposes raw cudaGraph_t via graph.raw_cuda_graph() on recent builds, or fallback gracefully.
    if not hasattr(graph, "raw_cuda_graph"):
        return {"supported": 0}
    raw = graph.raw_cuda_graph()
    cudart = ctypes.CDLL("libcudart.so")
    n_nodes = ctypes.c_size_t(0)
    rc = cudart.cudaGraphGetNodes(ctypes.c_void_p(raw), None, ctypes.byref(n_nodes))
    if rc != 0:
        return {"error": rc}
    arr = (ctypes.c_void_p * n_nodes.value)()
    rc = cudart.cudaGraphGetNodes(ctypes.c_void_p(raw), arr, ctypes.byref(n_nodes))
    if rc != 0:
        return {"error": rc}
    counts: dict[str, int] = defaultdict(int)
    type_names = {
        0: "kernel",
        1: "memcpy",
        2: "memset",
        3: "host",
        4: "graph",
        5: "empty",
        6: "event_wait",
        7: "event_record",
    }
    ntype = ctypes.c_int(0)
    for i in range(n_nodes.value):
        cudart.cudaGraphNodeGetType(arr[i], ctypes.byref(ntype))
        counts[type_names.get(ntype.value, f"type_{ntype.value}")] += 1
    counts["total"] = n_nodes.value
    counts.setdefault("host", 0)
    return dict(counts)


def seed_realistic_kv(engine: DSparkV41Engine, prefix_len: int) -> None:
    """Populate realistic replicated quantized SWA rings, NVFP4 compressed KV, and MXFP4 index K."""
    torch.manual_seed(1234)  # MLA KV is identical across all 8 TP ranks!
    dev = engine.device
    # SWA rings: modest magnitude BF16
    engine.target_rings.normal_(0.0, 0.25)
    engine.draft_rings.normal_(0.0, 0.25)
    # Compressed KV (NVFP4): random packed nibbles + E4M3 scale ~ 0.125 (byte 0x20)
    for s_idx, src_l in enumerate(C.KV_SOURCES):
        ratio = C.COMPRESS_RATIOS[src_l]
        clen = min(engine.max_comp_cap, prefix_len // ratio)
        engine.ckv_data[s_idx, :, :clen].random_(0, 256)
        engine.ckv_scale[s_idx, :, :clen].fill_(0x20)  # E4M3 0.125
        engine.ik_data[s_idx, :, :clen].random_(0, 256)
        engine.ik_scale[s_idx, :, :clen].fill_(124)  # E8M0 2^-3 = 0.125
    engine.pending_kv.zero_()
    engine.pending_sc.fill_(float("-inf"))


def reset_ctrl(engine: DSparkV41Engine, prefix_len: int, budget: int, fixed_al: int, prompts: list[list[int]]) -> None:
    engine.ctrl.zero_()
    engine.ctrl[:, 0] = prefix_len
    engine.ctrl[:, 3] = budget
    engine.ctrl[:, 7] = fixed_al
    engine.ctrl[:, 8] = C.EOS_ID
    engine.ctrl[:, 9] = 1  # ignore_eos=1 for steady benchmark windows
    engine.ctrl[:, 10] = engine.max_seq_len
    engine.ctrl[:, 12] = engine.max_out_tokens
    engine.seq_lens.fill_(prefix_len)
    engine.status.zero_()
    # Seed anchor & initial draft tokens + Engram history from real prompts
    vids = []
    hist = []
    tmap = engine.weights.engram_meta["token_map"].cpu() if engine.weights.engram_meta else None
    for b in range(engine.bs):
        p = prompts[b % len(prompts)]
        anchor = p[min(prefix_len - 1, len(p) - 1)]
        engine.ctrl[b, 1] = anchor
        for m in range(engine.M):
            vids.append(p[(prefix_len - 1 + m) % len(p)])
        if tmap is not None:
            hist.append([int(tmap[p[(prefix_len - 4 + k) % len(p)]]) for k in range(3)])
        else:
            hist.append([0, 0, 0])
    engine.verify_ids.copy_(torch.tensor(vids, dtype=torch.int64, device=engine.device))
    engine.engram_history.copy_(torch.tensor(hist, dtype=torch.int32, device=engine.device))


def bench_one_config(
    mw,
    bs: int,
    width: int,
    prefix_len: int,
    prompts: list[list[int]],
    trials: int = 2,
    cold_l2: bool = False,
    do_profile: bool = False,
    out_dir: Path | None = None,
) -> dict:
    max_seq = max(prefix_len + 1024, 16384)
    engine = DSparkV41Engine(
        mw, batch_size=bs, verify_width=width, max_seq_len=max_seq, max_out_tokens=1024
    )
    seed_realistic_kv(engine, prefix_len)
    engine.capture_graph()
    graph_stats = audit_graph_nodes(engine._graph)
    if engine.rank == 0:
        print(f"[BS={bs} M={width} seq={prefix_len}] Captured CUDA Graph nodes: {graph_stats}", flush=True)
    if graph_stats.get("host", 0) != 0:
        raise RuntimeError(f"FORBIDDEN host nodes in CUDA Graph: {graph_stats}")

    l2_flush_buf = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device=engine.device) if cold_l2 else None

    # Unprofiled TP8 rank-MAX 20-window median (exact parity with SGLang bench_client.py!)
    # 5 warmup rounds + 60 steady rounds = 10 windows of 6 rounds per trial x 2 trials = 20 windows!
    n_warmup = 5
    n_steady = 60
    win_size = 6
    local_windows: list[float] = []
    stream = engine._graph_stream
    assert stream is not None

    for t in range(trials):
        reset_ctrl(engine, prefix_len, budget=400, fixed_al=4 if width >= 4 else 1, prompts=prompts)
        dist.barrier()
        begins = [torch.cuda.Event(enable_timing=True) for _ in range(n_steady)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_steady)]
        with torch.cuda.stream(stream):
            for _ in range(n_warmup):
                if l2_flush_buf is not None:
                    l2_flush_buf.fill_(1)
                engine.replay_round(stream)
            for i in range(n_steady):
                if l2_flush_buf is not None:
                    l2_flush_buf.fill_(i)
                begins[i].record(stream)
                engine.replay_round(stream)
                ends[i].record(stream)
        stream.synchronize()
        assert int(engine.status.item()) == 0, f"NVLS/kernel status error on rank {engine.rank}: {engine.status.item()}"
        times = [begins[i].elapsed_time(ends[i]) for i in range(n_steady)]
        for off in range(0, n_steady, win_size):
            local_windows.append(statistics.mean(times[off : off + win_size]))

    # Gather across all 8 ranks and take per-window TP8 rank-MAX!
    win_tensor = torch.tensor(local_windows, dtype=torch.float64, device=engine.device)
    all_wins = [torch.empty_like(win_tensor) for _ in range(8)]
    dist.all_gather(all_wins, win_tensor)
    rank_max_wins = torch.stack(all_wins, dim=0).max(dim=0).values.cpu().tolist()
    med_ms = statistics.median(rank_max_wins)
    p10_ms = sorted(rank_max_wins)[max(0, len(rank_max_wins) // 10)]
    p90_ms = sorted(rank_max_wins)[min(len(rank_max_wins) - 1, (len(rank_max_wins) * 9) // 10)]
    al = 4 if width >= 4 else 1
    tok_s = (al * 1000.0 * bs) / med_ms

    res = {
        "bs": bs,
        "M": width,
        "prefix_len": prefix_len,
        "cold_l2": cold_l2,
        "median_ms": med_ms,
        "p10_ms": p10_ms,
        "p90_ms": p90_ms,
        "tok_s_al4": tok_s,
        "n_windows": len(rank_max_wins),
        "graph_nodes": graph_stats,
    }
    if engine.rank == 0:
        mode_s = "COLD-L2" if cold_l2 else "WARM"
        print(
            f"  [{mode_s}] BS={bs} M={width} seq={prefix_len}: "
            f"median={med_ms:.4f} ms/round (p10={p10_ms:.4f}, p90={p90_ms:.4f}) | "
            f"{tok_s:.1f} tok/s @ AL={al}",
            flush=True,
        )

    # Optional CUPTI CUDA Graph breakdown on rank 0
    if do_profile:
        reset_ctrl(engine, prefix_len, budget=400, fixed_al=4 if width >= 4 else 1, prompts=prompts)
        dist.barrier()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    engine.replay_round(stream)
            stream.synchronize()
        if engine.rank == 0:
            rows_ev = prof.key_averages()
            # Aggregate by kernel family
            buckets: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
            tot_us = 0.0
            for e in rows_ev:
                if e.device_time_total <= 0:
                    continue
                us = e.device_time_total / 3.0
                cnt = e.count // 3
                tot_us += us
                k = e.key
                if "ExpertL1" in k:
                    b = "MoE_L1 (W13+Act)"
                elif "ExpertL2" in k:
                    b = "MoE_L2 (W2)"
                elif "Router" in k:
                    b = "MoE_Router+Plan"
                elif "SparseAttn" in k or "CombineAttn" in k:
                    b = "Attn_SparseCore+Combine"
                elif "IndexScore" in k or "SelectTop512" in k or "SelectCandidate" in k or "IndexQPrepare" in k or "IndexKFinish" in k:
                    b = "Indexer (Q+Score+TopK)"
                elif "CompressFinish" in k:
                    b = "Compressor"
                elif "WoBPublish" in k:
                    b = "WoB_Publish_NVLS"
                elif "TpLlInbox" in k:
                    b = "TpLlInbox (AR+mHC)"
                elif "HcMix" in k:
                    b = "HcMix (SideStream)"
                elif "RmsQuant" in k or "QNormQuant" in k or "Quantize32" in k:
                    b = "Norm+Quant32"
                elif "WindowKVFinish" in k:
                    b = "WindowKVFinish"
                elif "DenseK32" in k or "SplitFold" in k:
                    b = "DenseK32 (wq/wkv/wo_a/main)"
                elif "Bf16Split" in k:
                    b = "Bf16Split (comp/idx/head)"
                elif "Engram" in k:
                    b = "Engram"
                elif "Markov" in k or "Confidence" in k or "TargetTaps" in k or "CommitDraft" in k or "Verify" in k or "Prepare" in k or "Advance" in k or "CommitRatio2" in k:
                    b = "DSpark_Verify+Commit+Markov"
                elif "EmbedPeers" in k:
                    b = "EmbedPeers"
                else:
                    b = f"Other({k[:40]})"
                pu, pc = buckets[b]
                buckets[b] = (pu + us, pc + cnt)
            print(f"\n  === CUPTI Breakdown (BS={bs} M={width} seq={prefix_len}, sum_kernel_us={tot_us:.1f} us, wall={med_ms*1000:.1f} us) ===", flush=True)
            for b, (us, cnt) in sorted(buckets.items(), key=lambda x: -x[1][0]):
                print(f"    {b:32s}: {us:8.1f} us ({100.0*us/(med_ms*1000):5.1f}%) | {cnt:4d} calls", flush=True)
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                prof.export_chrome_trace(str(out_dir / f"trace_bs{bs}_m{width}_seq{prefix_len}.json"))

    # Release CUDA graph and scratch before next BS
    del engine
    torch.cuda.empty_cache()
    dist.barrier()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--prefix-len", type=int, default=8192)
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--cold-l2", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--no-engram", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device(f"cuda:{local_rank}")

    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    prompts_file = Path(os.environ.get("DSV41_PROMPTS_FILE", str(fixtures_dir / "prompts_8k.json")))
    prompts = json.loads(prompts_file.read_text())["prompts"]

    mw = load_weights(
        C.CKPT_DIR, device=dev, load_draft=(args.width > 1), load_engram=(not args.no_engram)
    )

    results = []
    for bs in args.batches:
        r = bench_one_config(
            mw, bs, args.width, args.prefix_len, prompts,
            trials=args.trials, cold_l2=args.cold_l2, do_profile=args.profile,
            out_dir=args.out.parent if args.out else None,
        )
        results.append(r)

    if local_rank == 0 and args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
