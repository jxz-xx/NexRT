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

"""Zero-host-copy on-GPU SGLang V4 paged KV/compressor/draft-ring -> NexRT slot bridge."""

import ctypes as ct

from . import config as C
import torch
from .dspark import library as dspark_library
from .sampling import SamplingConfig
from .validation import require_current_device


class BridgeTargetSourceDesc(ct.Structure):
    _fields_ = [
        ("swa_buf", ct.c_void_p),
        ("swa_page_bytes", ct.c_int64),
        ("swa_page_size", ct.c_int),
        ("ratio", ct.c_int),
        ("extra_buf", ct.c_void_p),
        ("extra_page_bytes", ct.c_int64),
        ("extra_page_size", ct.c_int),
        ("pad0", ct.c_int),
        ("index_buf", ct.c_void_p),
        ("index_page_bytes", ct.c_int64),
        ("index_page_size", ct.c_int),
        ("pad1", ct.c_int),
        ("attn_cs_buf", ct.c_void_p),
        ("attn_cs_rows", ct.c_int64),
        ("attn_cs_bf16", ct.c_int),
        ("attn_cs_req_scoped", ct.c_int),
        ("attn_cs_ring_size", ct.c_int),
        ("attn_cs_swa_page_size", ct.c_int),
        ("idx_cs_buf", ct.c_void_p),
        ("idx_cs_rows", ct.c_int64),
        ("idx_cs_bf16", ct.c_int),
        ("idx_cs_req_scoped", ct.c_int),
        ("idx_cs_ring_size", ct.c_int),
        ("idx_cs_swa_page_size", ct.c_int),
    ]


class BridgeDraftSourceDesc(ct.Structure):
    _fields_ = [
        ("swa_buf", ct.c_void_p),
        ("swa_page_bytes", ct.c_int64),
        ("swa_page_size", ct.c_int),
        ("pad0", ct.c_int),
    ]


class BridgeTargetDestDesc(ct.Structure):
    _fields_ = [
        ("ring", ct.c_void_p),
        ("cache", ct.c_void_p),
        ("past_u", ct.c_void_p),
        ("past_g", ct.c_void_p),
        ("ape", ct.c_void_p),
        ("past_iu", ct.c_void_p),
        ("past_ig", ct.c_void_p),
        ("iape", ct.c_void_p),
        ("icache", ct.c_void_p),
        ("ik_payload", ct.c_void_p),
        ("ik_scale", ct.c_void_p),
        ("dest_capacity", ct.c_int),
        ("pad0", ct.c_int),
    ]


class BridgeLaunchArgs(ct.Structure):
    _fields_ = [
        ("target_src", ct.c_void_p),
        ("draft_src", ct.c_void_p),
        ("target_dst", ct.c_void_p),
        ("draft_dst", ct.c_void_p),
        ("req_to_token", ct.c_void_p),
        ("req_stride", ct.c_int64),
        ("req_is_int64", ct.c_int),
        ("req_pool_idx", ct.c_int),
        ("full_to_swa", ct.c_void_p),
        ("swa_map_is_int64", ct.c_int),
        ("pad0", ct.c_int),
        ("draft_req_to_token", ct.c_void_p),
        ("draft_req_stride", ct.c_int64),
        ("draft_req_is_int64", ct.c_int),
        ("draft_req_pool_idx", ct.c_int),
        ("draft_full_to_swa", ct.c_void_p),
        ("draft_swa_map_is_int64", ct.c_int),
        ("draft_swa_req_ring_size", ct.c_int),
        ("target_tail_swa_loc", ct.c_void_p),
        ("draft_tail_swa_loc", ct.c_void_p),
        ("context", ct.c_int),
        ("clear_tail", ct.c_int),
        ("max_dest_capacity", ct.c_int),
        ("pad1", ct.c_int),
        ("control_slot", ct.c_void_p),
        ("tokens_slot", ct.c_void_p),
        ("anchor", ct.c_int64),
        ("budget", ct.c_int64),
        ("eos_token_id", ct.c_int64),
        ("ignore_eos", ct.c_int64),
        ("max_position", ct.c_int64),
        ("token_stride", ct.c_int64),
        ("sampling_params_slot", ct.c_void_p),
        ("sampling_seed_slot", ct.c_void_p),
        ("p0", ct.c_float),
        ("p1", ct.c_float),
        ("p2", ct.c_float),
        ("p3", ct.c_float),
        ("p4", ct.c_float),
        ("pad_p", ct.c_float),
        ("seed_val", ct.c_int64),
    ]


assert ct.sizeof(BridgeTargetSourceDesc) == 136
assert ct.sizeof(BridgeDraftSourceDesc) == 24
assert ct.sizeof(BridgeTargetDestDesc) == 96
assert ct.sizeof(BridgeLaunchArgs) == 256


def _ptr(t):
    return 0 if t is None else int(t.data_ptr())


def _page_bytes(t):
    return int(t.stride(0) * t.element_size())


def _struct_array_to_gpu(items, struct_cls, device):
    arr = (struct_cls * len(items))(*items)
    raw = bytes(arr)
    host = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return host.to(device=device, non_blocking=False).contiguous()


def extract_sglang_worker_pools(worker):
    """Extract live GPU pool views and layout metadata from a DSparkWorkerV2 instance."""
    runner = worker.model_runner
    pool = runner.token_to_kv_pool
    draft_runner = worker.draft_model_runner
    draft_pool = draft_runner.token_to_kv_pool

    target_layers = []
    for layer_id in range(43):
        ratio = int(C.COMPRESS_RATIOS[layer_id])
        swa_buf = pool.get_swa_raw_buffer(layer_id)
        entry = {
            "ratio": ratio,
            "swa_buf": swa_buf,
            "swa_page_size": int(pool.get_swa_key_page_size()),
            "extra_buf": None,
            "extra_page_size": 0,
            "index_buf": None,
            "index_page_size": 0,
            "attn_cs": None,
            "idx_cs": None,
        }
        if ratio:
            entry["extra_buf"] = pool.get_extra_key_buffer(layer_id)
            entry["extra_page_size"] = int(pool.get_extra_key_page_size(layer_id))
            cp = pool.get_attention_compress_states(layer_id)
            assert not cp.online, "KvBridge expects raw compressor history"
            cs_t = cp.kv_score_buffer.kv_score
            entry["attn_cs"] = {
                "buf": cs_t,
                "rows": int(cs_t.shape[0]),
                "bf16": int(cs_t.dtype == torch.bfloat16),
                "req_scoped": int(bool(cp.request_scoped)),
                "ring_size": int(cp.ring_size),
                "swa_page_size": int(cp.swa_page_size or pool.get_swa_key_page_size()),
            }
            if ratio == 4:
                index_pool = pool.index_pools[4]
                assert not index_pool.use_fp4_indexer, "SM90 KvBridge expects FP8 indexer"
                entry["index_buf"] = pool.get_index_k_with_scale_buffer(layer_id)
                entry["index_page_size"] = int(index_pool.page_size)
                icp = pool.get_indexer_compress_states(layer_id)
                assert not icp.online, "KvBridge expects raw indexer compressor history"
                ics_t = icp.kv_score_buffer.kv_score
                entry["idx_cs"] = {
                    "buf": ics_t,
                    "rows": int(ics_t.shape[0]),
                    "bf16": int(ics_t.dtype == torch.bfloat16),
                    "req_scoped": int(bool(icp.request_scoped)),
                    "ring_size": int(icp.ring_size),
                    "swa_page_size": int(icp.swa_page_size or pool.get_swa_key_page_size()),
                }
        target_layers.append(entry)

    draft_stages = []
    for stage in worker.draft_model.stages:
        lid = int(stage.self_attn.layer_id)
        draft_stages.append(
            {
                "swa_buf": draft_pool.get_swa_raw_buffer(lid),
                "swa_page_size": int(draft_pool.get_swa_key_page_size()),
            }
        )

    draft_req_pool = getattr(draft_runner, "req_to_token_pool", None)
    draft_req_to_token = (
        draft_req_pool.req_to_token if draft_req_pool is not None else None
    )
    return {
        "req_to_token": runner.req_to_token_pool.req_to_token,
        "full_to_swa": getattr(pool, "full_to_swa_index_mapping", None),
        "target_layers": target_layers,
        "draft_stages": draft_stages,
        "draft_req_to_token": draft_req_to_token,
        "draft_full_to_swa": (
            None
            if getattr(draft_pool, "swa_uses_full_indices", False)
            else getattr(draft_pool, "full_to_swa_index_mapping", None)
        ),
        "draft_swa_req_ring_size": int(getattr(draft_pool, "swa_req_ring_size", 0) or 0),
        "handoff_full_loc": None,
        "handoff_target_swa_tail": None,
        "handoff_draft_swa_tail": None,
    }


class KvBridge:
    """Fused on-GPU importer from SGLang V4 paged KV/compressor pools into NexRT slots."""

    def __init__(self, pool_spec: dict, device):
        self.device = torch.device(device)
        require_current_device(self.device)
        self.pool = pool_spec
        self.req_to_token = pool_spec["req_to_token"]
        self.full_to_swa = pool_spec.get("full_to_swa")
        self.draft_req_to_token = pool_spec.get("draft_req_to_token")
        self.draft_full_to_swa = pool_spec.get("draft_full_to_swa")
        self.draft_swa_req_ring_size = int(pool_spec.get("draft_swa_req_ring_size", 0) or 0)
        self.handoff_full_loc = pool_spec.get("handoff_full_loc")
        self.handoff_target_swa_tail = pool_spec.get("handoff_target_swa_tail")
        self.handoff_draft_swa_tail = pool_spec.get("handoff_draft_swa_tail")

        t_descs = []
        for entry in pool_spec["target_layers"]:
            swa = entry["swa_buf"]
            extra = entry.get("extra_buf")
            idx = entry.get("index_buf")
            acs = entry.get("attn_cs")
            ics = entry.get("idx_cs")
            t_descs.append(
                BridgeTargetSourceDesc(
                    swa_buf=_ptr(swa),
                    swa_page_bytes=_page_bytes(swa),
                    swa_page_size=int(entry["swa_page_size"]),
                    ratio=int(entry["ratio"]),
                    extra_buf=_ptr(extra),
                    extra_page_bytes=_page_bytes(extra) if extra is not None else 0,
                    extra_page_size=int(entry.get("extra_page_size", 0)),
                    pad0=0,
                    index_buf=_ptr(idx),
                    index_page_bytes=_page_bytes(idx) if idx is not None else 0,
                    index_page_size=int(entry.get("index_page_size", 0)),
                    pad1=0,
                    attn_cs_buf=_ptr(acs["buf"]) if acs is not None else 0,
                    attn_cs_rows=int(acs["rows"]) if acs is not None else 0,
                    attn_cs_bf16=int(acs["bf16"]) if acs is not None else 0,
                    attn_cs_req_scoped=int(acs["req_scoped"]) if acs is not None else 0,
                    attn_cs_ring_size=int(acs["ring_size"]) if acs is not None else 0,
                    attn_cs_swa_page_size=int(acs["swa_page_size"]) if acs is not None else 0,
                    idx_cs_buf=_ptr(ics["buf"]) if ics is not None else 0,
                    idx_cs_rows=int(ics["rows"]) if ics is not None else 0,
                    idx_cs_bf16=int(ics["bf16"]) if ics is not None else 0,
                    idx_cs_req_scoped=int(ics["req_scoped"]) if ics is not None else 0,
                    idx_cs_ring_size=int(ics["ring_size"]) if ics is not None else 0,
                    idx_cs_swa_page_size=int(ics["swa_page_size"]) if ics is not None else 0,
                )
            )
        d_descs = []
        for entry in pool_spec["draft_stages"]:
            swa = entry["swa_buf"]
            d_descs.append(
                BridgeDraftSourceDesc(
                    swa_buf=_ptr(swa),
                    swa_page_bytes=_page_bytes(swa),
                    swa_page_size=int(entry["swa_page_size"]),
                    pad0=0,
                )
            )
        self._target_src_gpu = _struct_array_to_gpu(t_descs, BridgeTargetSourceDesc, self.device)
        self._draft_src_gpu = _struct_array_to_gpu(d_descs, BridgeDraftSourceDesc, self.device)
        self._lib = dspark_library(rows=4, batch_size=2)

    @classmethod
    def from_sglang_worker(cls, worker):
        return cls(extract_sglang_worker_pools(worker), worker.device)

    @classmethod
    def from_ipc(cls, rank: int, device, ipc_dir=None):
        from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import import_kvpool

        return cls(import_kvpool(rank, device, ipc_dir=ipc_dir), device)

    def _dest_tables(self, model, slot: int):
        single = not hasattr(model, "batch_size")
        model_cache = getattr(model, "_kv_bridge_dest_cache", None)
        if model_cache is None:
            model_cache = {}
            setattr(model, "_kv_bridge_dest_cache", model_cache)
        key = (id(self), int(slot))
        cached = model_cache.get(key)
        if cached is not None:
            return cached
        t_dst = []
        max_cap = 0
        for block in model.target.blocks:
            a = block.attention if single else block.attention.owners[slot]
            cap = int(a.cache.shape[0])
            max_cap = max(max_cap, cap)
            t_dst.append(
                BridgeTargetDestDesc(
                    ring=_ptr(a.ring),
                    cache=_ptr(a.cache),
                    past_u=_ptr(a.past_u),
                    past_g=_ptr(a.past_g),
                    ape=_ptr(a.weights.get("attn.compressor.ape")),
                    past_iu=_ptr(a.past_iu),
                    past_ig=_ptr(a.past_ig),
                    iape=_ptr(a.weights.get("attn.indexer.compressor.ape")),
                    icache=_ptr(a.icache),
                    ik_payload=_ptr(a.ik_payload),
                    ik_scale=_ptr(a.ik_scale),
                    dest_capacity=cap,
                    pad0=0,
                )
            )
        d_ptrs = []
        for block in model.draft.blocks:
            da = block.attention if single else block.attention.owners[slot]
            d_ptrs.append(int(da.ring.data_ptr()))
        target_dst_gpu = _struct_array_to_gpu(t_dst, BridgeTargetDestDesc, self.device)
        draft_dst_gpu = torch.tensor(d_ptrs, dtype=torch.int64, device=self.device)
        out = (target_dst_gpu, draft_dst_gpu, max_cap)
        model_cache[key] = out
        return out

    def import_slot(
        self,
        model,
        slot: int = 0,
        *,
        req_pool_idx: int,
        position: int,
        anchor: int,
        draft_req_pool_idx: int | None = None,
        loc_override: torch.Tensor | None = None,
        loc_row_idx: int | None = None,
        target_tail_swa_loc: torch.Tensor | None = None,
        draft_tail_swa_loc: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        eos_token_id: int | None = None,
        ignore_eos: bool | None = None,
        sampling: SamplingConfig | None = None,
        clear_tail: bool = False,
        stream=None,
    ):
        """Import one SGLang-prefilled request directly into physical `slot` on GPU."""
        require_current_device(self.device)
        single = not hasattr(model, "batch_size")
        if single and slot != 0:
            raise ValueError("DSparkM8 only has slot 0")
        if not single and not 0 <= slot < model.batch_size:
            raise ValueError(f"slot {slot} out of range for batch_size={model.batch_size}")
        if not 0 <= anchor < 129280:
            raise ValueError("invalid anchor token ID")

        budget = (
            (model.max_new_tokens if single else model.budgets[slot])
            if max_new_tokens is None
            else int(max_new_tokens)
        )
        eos = (
            (model.eos if single else model.eos[slot])
            if eos_token_id is None
            else int(eos_token_id)
        )
        ign = (
            (model.ignore_eos if single else model.ignore_eos[slot])
            if ignore_eos is None
            else bool(ignore_eos)
        )
        token_cap = int(model.tokens.shape[-1])
        if not 1 <= budget <= token_cap:
            raise ValueError(f"budget {budget} exceeds allocated token buffer {token_cap}")
        if not 0 <= position <= model.max_position - budget - (model.rows - 1):
            raise ValueError("prefix position leaves insufficient room for budget + verify window")

        target_dst_gpu, draft_dst_gpu, max_cap = self._dest_tables(model, slot)
        req_tbl = self.req_to_token if loc_override is None else loc_override
        eff_req_row = int(req_pool_idx if loc_override is None else (0 if loc_row_idx is None else loc_row_idx))
        d_req_idx = int(req_pool_idx if draft_req_pool_idx is None else draft_req_pool_idx)

        ctl_slot = model.control if single else model.control[slot]
        tok_slot = model.tokens if single else model.tokens[slot]
        tok_stride = int(model.tokens.shape[-1]) if single else int(model.tokens.stride(0))

        sp_ptr = 0
        ss_ptr = 0
        p0 = p1 = p2 = p3 = p4 = 0.0
        seed_val = 42
        if model.sampling is not None:
            cfg = (
                (model.sampling_config if single else model.sampling_config[slot])
                if sampling is None
                else sampling
            )
            if not isinstance(cfg, SamplingConfig):
                raise TypeError("sampling must be a SamplingConfig")
            sp_tensor = model.sampling.params if single else model.sampling.params[slot]
            ss_tensor = model.sampling.seed if single else model.sampling.seed[slot]
            sp_ptr = int(sp_tensor.data_ptr())
            ss_ptr = int(ss_tensor.data_ptr())
            p0 = float(max(cfg.temperature, 1e-5))
            p1 = float(cfg.top_p)
            p2 = float(1 if cfg.greedy else (129280 if cfg.top_k == -1 else cfg.top_k))
            p3 = float(cfg.min_p)
            p4 = float(max(cfg.temperature, 1e-5))
            seed_val = int(cfg.seed)
        elif sampling is not None and not sampling.greedy:
            raise ValueError("cannot admit a stochastic request into a greedy-only model")

        # Note: c128 request-scoped compressor always indexes by the SGLang req_pool_idx,
        # so keep args.req_pool_idx == req_pool_idx by offsetting req_to_token row pointer if overridden!
        req_ptr = int(req_tbl.data_ptr())
        req_stride = int(req_tbl.stride(0)) if req_tbl.ndim == 2 else int(req_tbl.numel())
        if loc_override is not None:
            # Point req_ptr + req_pool_idx * 0 -> row eff_req_row by adjusting base when req_pool_idx == 0,
            # or slice the single 1D row and pass req_stride = 0 so req_pool_idx * 0 == 0 while c128 keeps req_pool_idx!
            row_view = req_tbl if req_tbl.ndim == 1 else req_tbl[eff_req_row]
            req_ptr = int(row_view.data_ptr())
            req_stride = 0

        launch_args = BridgeLaunchArgs(
            target_src=int(self._target_src_gpu.data_ptr()),
            draft_src=int(self._draft_src_gpu.data_ptr()),
            target_dst=int(target_dst_gpu.data_ptr()),
            draft_dst=int(draft_dst_gpu.data_ptr()),
            req_to_token=req_ptr,
            req_stride=req_stride,
            req_is_int64=int(req_tbl.dtype == torch.int64),
            req_pool_idx=int(req_pool_idx),
            full_to_swa=_ptr(self.full_to_swa),
            swa_map_is_int64=int(self.full_to_swa.dtype == torch.int64) if self.full_to_swa is not None else 0,
            pad0=0,
            draft_req_to_token=_ptr(self.draft_req_to_token),
            draft_req_stride=(
                int(self.draft_req_to_token.stride(0))
                if self.draft_req_to_token is not None
                else 0
            ),
            draft_req_is_int64=(
                int(self.draft_req_to_token.dtype == torch.int64)
                if self.draft_req_to_token is not None
                else 0
            ),
            draft_req_pool_idx=d_req_idx,
            draft_full_to_swa=_ptr(self.draft_full_to_swa),
            draft_swa_map_is_int64=(
                int(self.draft_full_to_swa.dtype == torch.int64)
                if self.draft_full_to_swa is not None
                else 0
            ),
            draft_swa_req_ring_size=self.draft_swa_req_ring_size,
            target_tail_swa_loc=_ptr(target_tail_swa_loc),
            draft_tail_swa_loc=_ptr(draft_tail_swa_loc),
            context=int(position),
            clear_tail=int(bool(clear_tail)),
            max_dest_capacity=int(max_cap),
            pad1=0,
            control_slot=int(ctl_slot.data_ptr()),
            tokens_slot=int(tok_slot.data_ptr()),
            anchor=int(anchor),
            budget=int(budget),
            eos_token_id=int(eos),
            ignore_eos=int(ign),
            max_position=int(model.max_position),
            token_stride=int(tok_stride),
            sampling_params_slot=sp_ptr,
            sampling_seed_slot=ss_ptr,
            p0=p0,
            p1=p1,
            p2=p2,
            p3=p3,
            p4=p4,
            pad_p=0.0,
            seed_val=seed_val,
        )
        cuda_stream = (
            torch.cuda.current_stream(self.device).cuda_stream
            if stream is None
            else stream.cuda_stream
        )
        rc = self._lib.DsparkBridgeImport(ct.byref(launch_args), ct.c_void_p(cuda_stream))
        if rc:
            raise RuntimeError(f"DsparkBridgeImport failed with CUDA error {rc}")
        model.loaded = True
        model.target.prefix_loaded = True

    def import_handoff(self, model, slot: int, handoff: dict, **kwargs):
        """Import a request recorded by sglang_owner NEXRT_EXPORT_PREFILL=1."""
        h_slot = handoff.get("handoff_slot")
        loc_override = (
            self.handoff_full_loc[h_slot]
            if h_slot is not None and self.handoff_full_loc is not None
            else None
        )
        t_swa = (
            self.handoff_target_swa_tail[h_slot]
            if h_slot is not None and self.handoff_target_swa_tail is not None
            else None
        )
        d_swa = (
            self.handoff_draft_swa_tail[h_slot]
            if h_slot is not None and self.handoff_draft_swa_tail is not None
            else None
        )
        return self.import_slot(
            model,
            slot,
            req_pool_idx=int(handoff["req_pool_idx"]),
            draft_req_pool_idx=int(handoff.get("draft_req_pool_idx", handoff["req_pool_idx"])),
            position=int(handoff["context"]),
            anchor=int(handoff["anchor"]),
            loc_override=loc_override,
            target_tail_swa_loc=t_swa,
            draft_tail_swa_loc=d_swa,
            **kwargs,
        )
