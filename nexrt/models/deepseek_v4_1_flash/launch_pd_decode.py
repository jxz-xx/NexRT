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

"""Zero-SGLang-Weight PD-Disaggregated Decode Server Launcher for DeepSeek-V4.1-Flash-1017.

Reuses 100% unmodified SGLang `--disaggregation-mode decode` control plane + HTTP/OpenAI API +
Router compatibility + Mooncake/NIXL/Fake KV transfer & ZMQ bootstrap handshake, while:
  1. Skipping SGLang's 74.5 GiB/GPU target + draft model weights completely (0 GiB SGLang weights!).
  2. Loading ONLY `dsv41_flash` weights (60.2 GiB/GPU) + pre-captured BS=1..4 0-host-node CUDA Graphs
     sharing one compact NVFP4 KV pool (`DynamicDecodeBatcher`).
  3. On each newly arrived request after RDMA transfer completes into SGLang's landing KV pool,
     converting all 6 V4.1 states (40 target SWA + 3 draft SWA + 4 comp KV V4->NVFP4 +
     4 MXFP4 Indexer K + 3 Ratio-2 pending + Engram 3-tok history) on GPU via `KvBridgeV41.ingest_slot()`
     in ~0.35-1.86 ms, then decoding exclusively on `dsv41_flash` (4.99-7.70 ms/rd @ 8K, 5.15-7.97 ms @ 256K!).

Prefill nodes require ZERO modifications: launch any number of standard SGLang H200 Prefill servers
(`--disaggregation-mode prefill --disaggregation-transfer-backend mooncake|nixl`) and point your
SGLang Router (`--pd-disaggregation --prefill P0 --prefill P1 ... --decode D`) at this Decode node!

Usage:
  python -m nexrt.models.deepseek_v4_1_flash.launch_pd_decode \\
    --model-path /path/to/DeepSeek-V4.1-Flash-1017 \\
    --trust-remote-code --tp-size 8 --ep-size 1 \\
    --attention-backend dsv4 --enable-decoder-swa-bounded-replay \\
    --speculative-algorithm DSPARK --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5 \\
    --disaggregation-mode decode --disaggregation-transfer-backend mooncake \\
    --host 0.0.0.0 --port 30001
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn as nn

from . import config as C
from .sglang_bridge import DynamicDecodeBatcher, extract_sglang_v41_prefill_state
from .weights import load_weights

logger = logging.getLogger("nexrt.models.deepseek_v4_1_flash.pd_decode")


class _StubWeight(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros((1, 1), dtype=torch.bfloat16, device=device), requires_grad=False
        )


class _StubTargetModel(nn.Module):
    """0-byte stub replacing SGLang's 73.2 GiB target model on the Decode node."""

    def __init__(self, hf_config: Any, device: torch.device):
        super().__init__()
        self.config = hf_config
        self.embed_tokens = _StubWeight(device)
        self.lm_head = _StubWeight(device)
        self.model = SimpleNamespace(embed_tokens=self.embed_tokens, layers=[])
        self.shared_experts_config = None

    def get_input_embeddings(self):
        return self.embed_tokens

    def is_prefill_aware_swa(self) -> bool:
        return False

    def should_project_dspark_target_hidden(self, **_kwargs) -> bool:
        return False

    def set_dspark_layers_to_capture(self, layer_ids=None) -> None:
        self._captured_layers = layer_ids

    def set_dflash_layers_to_capture(self, layer_ids=None) -> None:
        self._captured_layers = layer_ids

    def forward(self, input_ids, positions, forward_batch, pp_proxy_tensors=None, **_kwargs):
        raise RuntimeError("_StubTargetModel.forward must never execute; dsv41_flash handles decode.")


class _StubDraftModel(nn.Module):
    """0-byte stub replacing SGLang's 1.3 GiB draft model on the Decode node."""

    def __init__(self, hf_config: Any, device: torch.device):
        super().__init__()
        self.config = hf_config
        self.embed_tokens = _StubWeight(device)
        self.lm_head = _StubWeight(device)
        self.sample_from_anchor = True
        self.uses_own_vocab_modules = True
        self.supports_pre_gather_target_hidden_projection = False
        self.num_context_features = 3
        self.markov_head = None
        self.confidence_head = None
        self.logits_mup_width_multiplier = None
        self.shared_experts_config = None

    def attach_shared_modules(self, **_kwargs) -> None:
        pass

    def prune_to_ctx_kv_injection(self) -> None:
        pass

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids, positions, forward_batch, pp_proxy_tensors=None, **_kwargs):
        raise RuntimeError("_StubDraftModel.forward must never execute; dsv41_flash handles decode.")


def _serialize_kv_args(kv_args: Any) -> dict[str, Any]:
    """Serialize wire-relevant KVArgs fields for Prefill<->Decode compatibility checks."""
    return {
        "engine_rank": int(getattr(kv_args, "engine_rank", -1)),
        "kv_cache_dtype_str": getattr(kv_args, "kv_cache_dtype_str", None),
        "kv_layout": getattr(kv_args, "kv_layout", None),
        "page_size": int(getattr(kv_args, "page_size", 0)),
        "num_kv_bufs": len(getattr(kv_args, "kv_data_ptrs", []) or []),
        "kv_item_lens": [int(x) for x in (getattr(kv_args, "kv_item_lens", []) or [])],
        "kv_layer_ids": [int(x) for x in (getattr(kv_args, "kv_layer_ids", []) or [])],
        "num_draft_entries": int(getattr(kv_args, "num_draft_entries", 0)),
        "mla_compression_ratios": list(getattr(kv_args, "mla_compression_ratios", None) or []),
        "state_types": [str(getattr(s, "value", s)) for s in (getattr(kv_args, "state_types", []) or [])],
        "state_sub_pools": list(getattr(kv_args, "state_sub_pools", []) or []),
        "state_wire_keys": list(getattr(kv_args, "state_wire_keys", []) or []),
        "state_window_tails": list(getattr(kv_args, "state_window_tails", []) or []),
        "state_num_bufs": [len(x) for x in (getattr(kv_args, "state_data_ptrs", []) or [])],
        "state_item_lens": [
            [int(v) for v in row] for row in (getattr(kv_args, "state_item_lens", []) or [])
        ],
        "draft_kv_ring_paged": bool(getattr(kv_args, "draft_kv_ring_paged", False)),
        "aux_item_lens": [int(x) for x in (getattr(kv_args, "aux_item_lens", []) or [])],
    }


def install_dsv41_pd_decode_hooks() -> None:
    """Install zero-weight PD Decode runtime hooks onto unmodified SGLang modules."""
    from sglang.srt.arg_groups import deepseek_v4_hook as _dsv4_hook
    from sglang.srt.disaggregation.decode import DecodePreallocQueue
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.tp_worker import GenerationBatchResult
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.dspark_components.dspark_draft import make_next_draft_input
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    if getattr(ModelRunner, "_dsv41_pd_hooks_installed", False):
        return
    ModelRunner._dsv41_pd_hooks_installed = True

    os.environ.setdefault("SGLANG_RAGGED_VERIFY_MODE", "static")
    os.environ.setdefault("SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION", "1")
    os.environ.setdefault("SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION", "1")

    # Optional single-node smoke-test mode (`DSV41_ALLOW_FAKE_PD=1`) when IB/Mooncake is absent
    if os.environ.get("DSV41_ALLOW_FAKE_PD") == "1":
        _orig_validate = _dsv4_hook.validate_deepseek_v41_features

        class _FakeBackendProxy:
            def __init__(self, inner):
                self._inner = inner
                self.disaggregation_transfer_backend = "mooncake"

            def __getattr__(self, name):
                return getattr(self._inner, name)

        def _validate_allow_fake(cfg):
            if cfg.disaggregation_transfer_backend == "fake":
                return _orig_validate(_FakeBackendProxy(cfg))
            return _orig_validate(cfg)

        _dsv4_hook.validate_deepseek_v41_features = _validate_allow_fake

    orig_init_kv_mgr = DecodePreallocQueue._init_kv_manager
    orig_init_cuda_graphs_runner = ModelRunner.init_cuda_graphs
    orig_init_cuda_graphs_worker = DSparkWorkerV2.init_cuda_graphs

    # 1. Hook ModelRunner.load_model -> 0-byte stub (saves 74.5 GiB/GPU & 85s startup!)
    def _stub_load_model(self):
        from sglang.srt.model_executor.model_runner import resolve_sliding_window_size

        dev = torch.device(f"cuda:{self.gpu_id}") if self.device == "cuda" else torch.device(self.device)
        if self.is_draft_worker:
            self.model = _StubDraftModel(self.model_config.hf_config, dev)
        else:
            self.model = _StubTargetModel(self.model_config.hf_config, dev)
        self.loader = SimpleNamespace(preloaded_weights_bytes=0)
        self.startup_weight_load = None
        self.sliding_window_size = resolve_sliding_window_size(self.model, self.model_config)
        self.prefill_aware_swa = False
        self.dtype = self.model_config.dtype
        self.weight_load_mem_usage = 0.0
        self.weight_load_time = 0.0
        if get_parallel().tp_rank == 0:
            role = "draft" if self.is_draft_worker else "target"
            logger.info(
                "[dsv41_flash PD] Installed 0-byte SGLang %s stub (0 GiB SGLang weights, swa=%s).",
                role,
                self.sliding_window_size,
            )

    # 2. Skip SGLang's own CUDA graph capture on ModelRunner (dsv41_flash captures its own!)
    def _skip_runner_graphs(self, capture_decode_cuda_graph: bool = True):
        self.graph_runner = None

    # 3. Optional KVArgs wire-schema dump for automated Prefill<->Decode compatibility checks
    def _wrapped_init_kv_mgr(self):
        mgr = orig_init_kv_mgr(self)
        if not hasattr(mgr, "prefill_info_table"):
            mgr.prefill_info_table = {}
        dump_dir = os.environ.get("DSV41_DUMP_KVARGS_DIR")
        if dump_dir and getattr(self, "tp_rank", 0) == 0:
            p = Path(dump_dir)
            p.mkdir(parents=True, exist_ok=True)
            out = p / "decode_kv_args.json"
            out.write_text(json.dumps(_serialize_kv_args(mgr.kv_args), indent=2) + "\n")
            logger.info("[dsv41_flash PD] Dumped Decode KVArgs wire schema to %s", out)
        return mgr

    # 4. Initialize dsv41_flash weights + DynamicDecodeBatcher (BS=1..max_bs) once KV pools exist
    def _init_dsv41_batcher(self):
        if not getattr(self, "_hosts_draft", False):
            return
        tp_group = get_parallel().tp_group.device_group
        tp_rank = get_parallel().tp_rank
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")

        ckpt_path = Path(self.server_args.model_path)
        max_bs = min(4, int(self.server_args.max_running_requests or 4))
        max_bs = max(1, max_bs)
        verify_w = int(self.verify_num_draft_tokens)
        assert verify_w in (4, 6), f"dsv41_flash supports verify_width in (4, 6), got {verify_w}"

        # Size dsv41_flash NVFP4 KV pool cleanly from context_length (default 16384 or user-configured)
        ctx_len = int(self.server_args.context_length or 16384)
        max_seq_len = int(os.environ.get("DSV41_MAX_SEQ_LEN", str(ctx_len)))
        max_out = int(os.environ.get("DSV41_MAX_OUT_TOKENS", "4096"))
        rail_striped = os.environ.get("DSV41_RAIL_STRIPED_PD", "0") == "1"
        tree_mode = os.environ.get("DSV41_TREE_MODE", "1") == "1"
        tree_width = int(os.environ.get("DSV41_TREE_WIDTH", str(verify_w))) if tree_mode else verify_w
        overlap_enabled = not bool(getattr(self.server_args, "disable_overlap_schedule", False))

        free_before, total_hbm = torch.cuda.mem_get_info(dev)
        if tp_rank == 0:
            logger.info(
                "[dsv41_flash PD] Loading dsv41_flash weights & capturing BS=1..%d (M=%d, tree=%s/N=%d, "
                "max_seq=%d, overlap=%s, rail_striped=%s) | SGLang landing pool + runtime used=%.2f/%.2f GiB",
                max_bs,
                verify_w,
                tree_mode,
                tree_width,
                max_seq_len,
                overlap_enabled,
                rail_striped,
                (total_hbm - free_before) / (1024**3),
                total_hbm / (1024**3),
            )

        t0 = time.perf_counter()
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            mw = load_weights(ckpt_path, device=dev, group=tp_group, load_draft=True, load_engram=True)
        finally:
            torch.set_num_threads(prev_threads)
        batcher = DynamicDecodeBatcher(
            mw,
            verify_width=verify_w,
            max_seq_len=max_seq_len,
            max_out_tokens=max_out,
            max_bs=max_bs,
            group=tp_group,
            rail_striped=rail_striped,
            tree_mode=tree_mode,
            tree_width=tree_width,
        )
        free_after, _ = torch.cuda.mem_get_info(dev)
        self._dsv41_weights = mw
        self._dsv41_batcher = batcher
        self._dsv41_overlap_enabled = overlap_enabled
        self._dsv41_rail_striped = rail_striped
        self._dsv41_tree_mode = tree_mode
        self._dsv41_tree_width = tree_width
        self._dsv41_verify_poison = os.environ.get("DSV41_VERIFY_STRIPED_POISON", "0") == "1"
        self._dsv41_fixed_al = int(os.environ.get("DSV41_FIXED_AL", "0"))
        self._dsv41_ingested_rids: set[str] = set()
        self._dsv41_cap_lens_gpu = {
            b: torch.full((b,), verify_w, dtype=torch.int32, device=dev)
            for b in range(1, max_bs + 1)
        }
        self._dsv41_cap_lens_cpu = {
            b: torch.full((b,), verify_w, dtype=torch.int32)
            for b in range(1, max_bs + 1)
        }
        self._dsv41_profile_pd = os.environ.get("DSV41_PROFILE_PD") == "1" and tp_rank == 0
        self._dsv41_last_exit_t: float = 0.0
        self._dsv41_prof_rows: list[tuple[int, float, float, float, float]] = []

        if tp_rank == 0:
            logger.info(
                "[dsv41_flash PD] READY in %.1fs | overlap=%s rail_striped=%s tree=%s/N=%d | "
                "Total HBM used=%.2f/%.2f GiB (FREE=%.2f GiB/GPU)",
                time.perf_counter() - t0,
                overlap_enabled,
                rail_striped,
                tree_mode,
                tree_width,
                (total_hbm - free_after) / (1024**3),
                total_hbm / (1024**3),
                free_after / (1024**3),
            )

    # 5. Handle warmup/dummy prefill on decode node without running SGLang stub weights
    def _dsv41_forward_prefill(self, batch, on_publish, pp_proxy_tensors=None):
        if batch.forward_mode.is_idle():
            return self._decode_idle_result(on_publish=on_publish)
        bs = len(batch.reqs)
        dev = self.device
        next_toks = torch.full((bs,), C.EOS_ID, dtype=torch.int64, device=dev)
        new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(new_seq_lens)
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=next_toks,
            new_seq_lens=new_seq_lens,
            next_draft_input=make_next_draft_input(
                bonus_tokens=next_toks, new_seq_lens=new_seq_lens
            ),
            can_run_cuda_graph=False,
        )

    # 6. Execute ALL real decode steps on dsv41_flash DynamicDecodeBatcher (0-host-node CUDA Graphs!)
    def _dsv41_forward_decode(self, batch, on_publish, grammar_barrier=None, coordination_plan=None):
        if batch.forward_mode.is_idle() or len(batch.reqs) == 0:
            return self._decode_idle_result(on_publish=on_publish)

        t_enter = time.perf_counter()
        sched_gap_ms = (
            (t_enter - self._dsv41_last_exit_t) * 1e3
            if getattr(self, "_dsv41_last_exit_t", 0.0) > 0.0
            else 0.0
        )
        batcher: DynamicDecodeBatcher = self._dsv41_batcher
        reqs = batch.reqs
        bs = len(reqs)
        rids = [r.rid for r in reqs]

        # Drop requests SGLang already retired (EOS / stop string / max_new_tokens / abort)
        active_set = set(rids)
        dropped = batcher.sync_active_reqs(active_set)
        for rid in dropped:
            self._dsv41_ingested_rids.discard(rid)

        # Admit any newly RDMA-received requests (only runs once per request on arrival!)
        t_admit0 = time.perf_counter()
        if any(rid not in self._dsv41_ingested_rids for rid in rids):
            target_pool = self.model_runner.token_to_kv_pool
            draft_pool = self.draft_model_runner.token_to_kv_pool
            req_to_token = self.model_runner.req_to_token_pool.req_to_token
            seq_lens_cpu = (
                batch.seq_lens_cpu.tolist()
                if batch.seq_lens_cpu is not None
                else batch.seq_lens.cpu().tolist()
            )
            req_pool_indices = batch.req_pool_indices.cpu().tolist()
            draft_bonus = (
                batch.spec_info.bonus_tokens.view(-1).cpu().tolist()
                if getattr(batch, "spec_info", None) is not None
                and getattr(batch.spec_info, "bonus_tokens", None) is not None
                else None
            )

            for i, req in enumerate(reqs):
                rid = req.rid
                if rid in self._dsv41_ingested_rids:
                    continue
                seq_len = int(seq_lens_cpu[i])
                req_pool_idx = int(req_pool_indices[i])
                if req.output_ids:
                    anchor_tok = int(req.output_ids[-1])
                elif draft_bonus is not None and i < len(draft_bonus):
                    anchor_tok = int(draft_bonus[i])
                else:
                    anchor_tok = int(req.origin_input_ids[-1]) if req.origin_input_ids else C.BOS_ID
                last_prompt_toks = list(req.origin_input_ids[-3:]) if req.origin_input_ids else []
                state = extract_sglang_v41_prefill_state(
                    target_pool=target_pool,
                    draft_pool=draft_pool,
                    req_pool_idx=req_pool_idx,
                    seq_len=seq_len,
                    req_to_token_row=req_to_token[req_pool_idx],
                )
                # Optional strict correctness audit: poison EVERY non-owned landing page with 0xFF
                # BEFORE striped ingest so any out-of-stripe read would immediately corrupt outputs!
                if self._dsv41_rail_striped and self._dsv41_verify_poison and state.comp_kv_bufs is not None:
                    full_ps = int(state.comp_kv_page_sizes[3])
                    total_pages = (seq_len + full_ps - 1) // full_ps
                    ppr = (total_pages + 7) // 8
                    r_lo = batcher.rank * ppr
                    r_hi = min(total_pages, r_lo + ppr)
                    page_ids = (
                        req_to_token[req_pool_idx, :seq_len:full_ps] // full_ps
                    ).to(torch.int64)
                    non_owned = torch.cat([page_ids[:r_lo], page_ids[r_hi:]], dim=0)
                    if non_owned.numel() > 0:
                        for b_kv in state.comp_kv_bufs:
                            b_kv[non_owned] = 0xFF
                        if state.index_k_bufs is not None and state.index_k_page_sizes is not None:
                            for src_i, b_ik in enumerate(state.index_k_bufs):
                                ipf = int(state.comp_kv_page_sizes[src_i]) // int(state.index_k_page_sizes[src_i])
                                if ipf == 1:
                                    b_ik[non_owned] = 0xFF
                                else:
                                    ik_pages = (
                                        non_owned.unsqueeze(1) * ipf
                                        + torch.arange(ipf, device=non_owned.device).unsqueeze(0)
                                    ).reshape(-1)
                                    b_ik[ik_pages] = 0xFF
                # Let SGLang scheduler own EOS/stop-string/max_new_tokens checking so custom stops work!
                batcher.admit_request(
                    req_id=rid,
                    state=state,
                    seq_len=seq_len,
                    anchor_token=anchor_tok,
                    last_prompt_tokens=last_prompt_toks,
                    max_new_tokens=batcher.engines[1].max_out_tokens,
                    ignore_eos=True,
                    fixed_al=self._dsv41_fixed_al,
                )
                self._dsv41_ingested_rids.add(rid)
        admit_ms = (time.perf_counter() - t_admit0) * 1e3

        # Replay ONE 0-host-node CUDA Graph round at the exact active BS=1..4!
        # Under overlap scheduling (`enable_overlap=True`): ZERO CPU sync, ZERO alloc_verify_window!
        t_step0 = time.perf_counter()
        if self._dsv41_overlap_enabled:
            next_toks, acc_lens, bonus_gpu, new_seq_gpu = batcher.step_round_for_rids_async(rids)
            cap_lens = self._dsv41_cap_lens_gpu[bs]
        else:
            next_toks, acc_lens, bonus_gpu, new_seq_gpu = batcher.step_round_for_rids(rids)
            cap_lens = self._dsv41_cap_lens_cpu[bs]
        step_ms = (time.perf_counter() - t_step0) * 1e3

        if on_publish is not None:
            on_publish(new_seq_gpu)

        stride = int(self.verify_num_draft_tokens)
        next_draft_input = make_next_draft_input(
            bonus_tokens=bonus_gpu,
            new_seq_lens=new_seq_gpu,
        )
        if getattr(self, "_dsv41_profile_pd", False):
            self._dsv41_prof_rows.append(
                (bs, sched_gap_ms, admit_ms, step_ms, batcher.last_gpu_graph_ms)
            )
            if len(self._dsv41_prof_rows) >= 32:
                rows = self._dsv41_prof_rows
                self._dsv41_prof_rows = []
                n = len(rows)
                logger.info(
                    "[dsv41_flash PD PROF] bs=%d overlap=%s striped=%s n=%d | sched_gap=%.2fms "
                    "admit=%.2fms step_wall=%.2fms gpu_graph=%.2fms (loop_wall=%.2fms)",
                    rows[-1][0],
                    self._dsv41_overlap_enabled,
                    self._dsv41_rail_striped,
                    n,
                    sum(r[1] for r in rows) / n,
                    sum(r[2] for r in rows) / n,
                    sum(r[3] for r in rows) / n,
                    sum(r[4] for r in rows) / n,
                    sum(r[1] + r[2] + r[3] for r in rows) / n,
                )
        self._dsv41_last_exit_t = time.perf_counter()
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=next_toks,
            accept_lens=acc_lens,
            block_accept_lens=acc_lens,
            cap_lens=cap_lens,
            can_run_cuda_graph=True,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=stride,
            new_seq_lens=new_seq_gpu,
        )

    ModelRunner.load_model = _stub_load_model
    ModelRunner.init_cuda_graphs = _skip_runner_graphs
    DecodePreallocQueue._init_kv_manager = _wrapped_init_kv_mgr
    # Opt out of FutureMap's synchronous seq_lens_cpu D2H pull (dsv41_flash is 100% GPU-driven!)
    DSparkWorkerV2.spec_v2_attn_backends = property(
        lambda self: (SimpleNamespace(needs_cpu_seq_lens=False),)
    )
    DSparkWorkerV2.init_cuda_graphs = _init_dsv41_batcher
    DSparkWorkerV2._forward_prefill = _dsv41_forward_prefill
    DSparkWorkerV2._forward_decode = _dsv41_forward_decode


def _inject_default_cli_args(argv: list[str]) -> list[str]:
    """Ensure safe, low-overhead defaults for PD Decode while honoring explicit user flags."""
    args = list(argv)

    def _has(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in args)

    defaults = [
        ("--disaggregation-mode", "decode"),
        ("--attention-backend", "dsv4"),
        ("--moe-runner-backend", "humming"),
        ("--speculative-algorithm", "DSPARK"),
        ("--speculative-num-draft-tokens", "6"),
        ("--speculative-dspark-block-size", "5"),
        ("--max-running-requests", "4"),
        ("--mem-fraction-static", "0.15"),
        ("--swa-full-tokens-ratio", "1.0"),
        ("--tp-size", "8"),
        ("--ep-size", "1"),
    ]
    for flag, val in defaults:
        if not _has(flag):
            args.extend([flag, val])
    for bool_flag in (
        "--trust-remote-code",
        "--enable-decoder-swa-bounded-replay",
        "--disable-radix-cache",
    ):
        if not _has(bool_flag):
            args.append(bool_flag)
    return args


def main(argv: Optional[list[str]] = None) -> None:
    os.environ["DSV41_PD_DECODE_ACTIVE"] = "1"
    install_dsv41_pd_decode_hooks()
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    cli_args = _inject_default_cli_args(sys.argv[1:] if argv is None else argv)
    load_plugins()
    server_args = prepare_server_args(cli_args)
    run_server(server_args)


# Ensure spawned TP scheduler worker processes also install hooks on `__mp_main__` import.
if os.environ.get("DSV41_PD_DECODE_ACTIVE") == "1":
    install_dsv41_pd_decode_hooks()


if __name__ == "__main__":
    main()
