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

"""Export live post-transform Parameters, non-routed weights, and V4 KV pools from each SGLang TP worker."""

import ctypes as c
import json
import os
import re
from pathlib import Path

import torch
from sglang.srt.layers.quantization.mxfp4_humming_moe import Mxfp4HummingMoEMethod

process = Mxfp4HummingMoEMethod.process_weights_after_loading
driver = c.CDLL("libcuda.so.1")

_WOA_BANKS: dict[int, dict] = {}


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def handle_for(tensor):
    ptr = tensor.data_ptr()
    base, size, handle = c.c_uint64(), c.c_size_t(), (c.c_char * 64)()
    assert (
        driver.cuMemGetAddressRange_v2(c.byref(base), c.byref(size), c.c_uint64(ptr))
        == 0
    )
    assert driver.cuIpcGetMemHandle(c.byref(handle), base) == 0
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        nbytes=tensor.nbytes,
        offset=ptr - base.value,
        base=base.value,
        ptr=ptr,
        handle=bytes(handle).hex(),
        pid=os.getpid(),
    )


def _get_woa_bank(dev_idx: int) -> dict:
    bank = _WOA_BANKS.get(dev_idx)
    if bank is None:
        dev = torch.device("cuda", dev_idx)
        bank = {
            "weight": torch.empty((46, 1024, 4096), dtype=torch.float8_e4m3fn, device=dev),
            "scale": torch.empty((46, 8, 32), dtype=torch.uint8, device=dev),
            "seen_w": set(),
            "seen_s": set(),
        }
        _WOA_BANKS[dev_idx] = bank
    return bank


def _install_woa_fp8_stash() -> None:
    import sglang.srt.models.deepseek_v4 as dsv4_mod
    import sglang.srt.models.deepseek_v4_dspark as dspark_mod

    orig_stream = dsv4_mod._dequant_fp8_wo_a_streaming

    def _stash_and_dequant(weights):
        def _tap():
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            dev_idx = torch.cuda.current_device()
            for name, tensor in weights:
                if name == "mtp.2.confidence_head.proj.weight":
                    bank = _get_woa_bank(dev_idx)
                    if "confidence" not in bank:
                        bank["confidence"] = (
                            tensor.to(device=torch.device("cuda", dev_idx), dtype=torch.bfloat16)
                            .contiguous()
                        )
                m = re.fullmatch(r"(layers|mtp)\.(\d+)\.attn\.wo_a\.(weight|scale)", name)
                if m is not None:
                    idx = int(m[2]) + (43 if m[1] == "mtp" else 0)
                    if 0 <= idx < 46:
                        bank = _get_woa_bank(dev_idx)
                        if m[3] == "weight" and idx not in bank["seen_w"]:
                            bank["weight"][idx].copy_(
                                tensor[rank * 1024 : (rank + 1) * 1024]
                            )
                            bank["seen_w"].add(idx)
                        elif m[3] == "scale" and idx not in bank["seen_s"]:
                            bank["scale"][idx].copy_(
                                tensor[rank * 8 : (rank + 1) * 8].view(torch.uint8)
                            )
                            bank["seen_s"].add(idx)
                yield name, tensor

        yield from orig_stream(_tap())

    dsv4_mod._dequant_fp8_wo_a_streaming = _stash_and_dequant
    dspark_mod._dequant_fp8_wo_a_streaming = _stash_and_dequant


_install_woa_fp8_stash()


def export(self, layer):
    process(self, layer)
    match = re.fullmatch(r"(model\.layers|stages)\.(\d+)\.mlp\.experts", self.prefix)
    assert match, self.prefix
    idx = int(match[2]) + (43 if match[1] == "stages" else 0)
    root = Path(os.environ["NEXRT_IPC_DIR"])
    root.mkdir(exist_ok=True, mode=0o700)
    fields = {}
    torch.cuda.current_stream().synchronize()
    for stem in ("w13", "w2"):
        meta = layer.humming_metas[stem]
        for field in ("weight", "weight_scale"):
            tensor = getattr(layer, f"{stem}_{field}")
            fields[f"{stem}_{field}"] = handle_for(tensor)
        fields[stem + "_schema"] = dict(
            a=str(meta.a_dtype),
            b=str(meta.b_dtype),
            c=str(meta.c_dtype),
            raw=meta.use_raw_weight,
            group_size=meta.weight_scale_group_size,
            flat=meta.use_flat_weight,
            packed_k=meta.use_packed_k_layout,
            fused=meta.use_fused_e8m0_scale,
            scale_on_c=meta.should_apply_bs_on_c,
        )
    _atomic_write_json(root / f"r{torch.distributed.get_rank()}-l{idx}.json", fields)


Mxfp4HummingMoEMethod.process_weights_after_loading = export
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark as Draft

attach = Draft.attach_shared_modules


def attach_and_export(self, **kwargs):
    attach(self, **kwargs)
    root = Path(os.environ["NEXRT_IPC_DIR"])
    torch.cuda.synchronize()
    fields = {
        key: handle_for(value.weight)
        for key, value in {
            "embed.weight": self.embed_tokens,
            "head.weight": self.lm_head,
            "mtp.2.markov_head.markov_w1.weight": self.markov_head.markov_w1,
            "mtp.2.markov_head.markov_w2.weight": self.markov_head.markov_w2,
            "mtp.0.main_proj.weight": self.stages[0].main_proj,
        }.items()
    }
    for key, t in self.stages[0].main_proj.named_parameters():
        fields["mtp.0.main_proj." + key] = handle_for(t)
    _atomic_write_json(root / f"r{torch.distributed.get_rank()}-global.json", fields)


Draft.attach_shared_modules = attach_and_export


def _scale_to_e8m0_u8(scale: torch.Tensor) -> torch.Tensor:
    s = scale.detach()
    if s.dtype == torch.uint8:
        return s.contiguous()
    if s.dtype == torch.float8_e8m0fnu:
        return s.view(torch.uint8).contiguous()
    assert s.dtype == torch.float32, f"unexpected FP8 scale dtype: {s.dtype}"
    sc = s.contiguous()
    bits = sc.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    ok = (sc > 0) & ((bits & 0x7FFFFF) == 0) & (exp > 0) & (exp < 0xFF)
    assert bool(ok.all()), f"non-power-of-two FP8 scale for shape={tuple(sc.shape)}"
    return exp.to(torch.uint8).contiguous()


class _MetaSlabBuilder:
    """Pack small derived metadata tensors (UE8M0 scales, BF16 1D norms, C4 APEs)
    into one 256-byte-aligned CUDA buffer so IPC import opens a single segment."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.items: list[tuple[str, torch.Tensor, str | None]] = []

    def add(self, key: str, tensor: torch.Tensor, sharded: str | None = None) -> None:
        t = tensor.detach().to(self.device).contiguous()
        self.items.append((key, t, sharded))

    def finalize(self) -> tuple[torch.Tensor, dict[str, dict]]:
        total = 0
        offsets = []
        for _, t, _ in self.items:
            total = (total + 255) & ~255
            offsets.append(total)
            total += t.nbytes
        blob = torch.zeros(max(total, 256), dtype=torch.uint8, device=self.device)
        out = {}
        for (key, t, sharded), off in zip(self.items, offsets):
            raw = blob[off : off + t.nbytes]
            raw.copy_(t.view(torch.uint8).reshape(-1))
            view = raw.view(t.dtype).reshape(t.shape)
            entry = handle_for(view)
            if sharded is not None:
                entry["sharded"] = sharded
            out[key] = entry
        return blob, out


def _export_nonrouted_weights(worker) -> None:
    root = Path(os.environ["NEXRT_IPC_DIR"])
    rank = torch.distributed.get_rank()
    device = torch.device(worker.device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device("cuda", dev_idx)

    target_model = worker.model_runner.model
    draft_model = worker.draft_model
    slab = _MetaSlabBuilder(device)
    entries: dict[str, dict] = {}
    moe_shared: dict[str, dict] = {}

    def put_direct(key: str, tensor: torch.Tensor, sharded: str | None = None) -> None:
        t = tensor.detach()
        assert t.is_cuda and t.is_contiguous(), (key, t.device, t.shape, t.stride())
        h = handle_for(t)
        if sharded is not None:
            h["sharded"] = sharded
        entries[key] = h

    # Top-level target head / norm / mHC head parameters.
    put_direct("norm.weight", target_model.model.norm.weight)
    put_direct("hc_head_fn", target_model.model.hc_head_fn)
    put_direct("hc_head_scale", target_model.model.hc_head_scale)
    put_direct("hc_head_base", target_model.model.hc_head_base)

    # Top-level MTP draft stage-0 / stage-2 non-routed parameters.
    stg0 = draft_model.stages[0]
    stg2 = draft_model.stages[2]
    slab.add("mtp.0.main_proj.scale", _scale_to_e8m0_u8(stg0.main_proj.weight_scale_inv))
    put_direct("mtp.0.main_norm.weight", stg0.main_norm.weight)
    put_direct("mtp.2.hc_head_fn", stg2.hc_head_fn)
    put_direct("mtp.2.hc_head_scale", stg2.hc_head_scale)
    put_direct("mtp.2.hc_head_base", stg2.hc_head_base)
    put_direct("mtp.2.norm.weight", stg2.norm.weight)
    woa_bank = _WOA_BANKS.get(dev_idx)
    if getattr(draft_model, "confidence_head", None) is not None:
        cw = draft_model.confidence_head.proj.weight.detach()
        if cw.dtype == torch.bfloat16 and cw.is_contiguous():
            put_direct("mtp.2.confidence_head.proj.weight", cw)
        else:
            slab.add("mtp.2.confidence_head.proj.weight", cw.to(torch.bfloat16))
    elif woa_bank is not None and "confidence" in woa_bank:
        slab.add("mtp.2.confidence_head.proj.weight", woa_bank["confidence"])

    for idx in range(46):
        if idx < 43:
            prefix = f"layers.{idx}."
            layer = target_model.model.layers[idx]
        else:
            prefix = f"mtp.{idx - 43}."
            layer = draft_model.stages[idx - 43]

        # mHC & layer norms
        put_direct(prefix + "hc_attn_fn", layer.hc_attn_fn)
        put_direct(prefix + "hc_attn_scale", layer.hc_attn_scale)
        put_direct(prefix + "hc_attn_base", layer.hc_attn_base)
        put_direct(prefix + "attn_norm.weight", layer.input_layernorm.weight)
        put_direct(prefix + "hc_ffn_fn", layer.hc_ffn_fn)
        put_direct(prefix + "hc_ffn_scale", layer.hc_ffn_scale)
        put_direct(prefix + "hc_ffn_base", layer.hc_ffn_base)
        put_direct(prefix + "ffn_norm.weight", layer.post_attention_layernorm.weight)

        # Router gate & hash / correction bias
        mlp = layer.mlp
        gw = mlp.gate.weight.detach()
        if gw.dtype == torch.bfloat16 and gw.is_contiguous():
            put_direct(prefix + "ffn.gate.weight", gw)
        else:
            slab.add(prefix + "ffn.gate.weight", gw.to(torch.bfloat16))

        if idx < 3:
            tid2eid = mlp.topk.tid2eid.detach()
            if tid2eid.shape[1] > 6:
                tid2eid = tid2eid[:, :6].contiguous()
            assert tid2eid.shape == (129280, 6) and tid2eid.dtype == torch.int32
            put_direct(prefix + "ffn.gate.tid2eid", tid2eid)
        else:
            bias = mlp.gate.e_score_correction_bias.detach()
            if bias.dtype == torch.float32 and bias.is_contiguous():
                put_direct(prefix + "ffn.gate.bias", bias)
            else:
                slab.add(prefix + "ffn.gate.bias", bias.float())

        # Shared experts (already TP-sharded and gate+up concatenated in SGLang!)
        se = mlp.shared_experts
        w13 = se.gate_up_proj.weight.detach()
        w13_s = _scale_to_e8m0_u8(se.gate_up_proj.weight_scale_inv)
        w2 = se.down_proj.weight.detach()
        w2_s = _scale_to_e8m0_u8(se.down_proj.weight_scale_inv)
        assert w13.shape == (512, 4096) and w13.is_contiguous()
        assert w2.shape == (4096, 256) and w2.is_contiguous()
        put_direct(prefix + "ffn.shared_experts.w1.weight", w13[:256], sharded="rows")
        put_direct(prefix + "ffn.shared_experts.w3.weight", w13[256:], sharded="rows")
        slab.add(prefix + "ffn.shared_experts.w1.scale", w13_s[:2], sharded="rows")
        slab.add(prefix + "ffn.shared_experts.w3.scale", w13_s[2:], sharded="rows")
        put_direct(prefix + "ffn.shared_experts.w2.weight", w2, sharded="cols")
        slab.add(prefix + "ffn.shared_experts.w2.scale", w2_s, sharded="cols")
        # Direct zero-copy pre-concatenated w13 + scale for Checkpoint.moe()
        slab.add(f"__moe.{idx}.shared_w13_s", w13_s)
        moe_shared[str(idx)] = {
            "shared_w13": handle_for(w13),
            "shared_w2": handle_for(w2),
        }

        # Self-attention projections, norms, sinks, compressors, and indexer
        sa = layer.self_attn
        if getattr(sa, "fuse_wqa_wkv", False):
            wqkv = sa.wqkv_a.weight.detach()
            wqkv_s = _scale_to_e8m0_u8(sa.wqkv_a.weight_scale_inv)
            put_direct(prefix + "attn.wq_a.weight", wqkv[:1024])
            put_direct(prefix + "attn.wkv.weight", wqkv[1024:1536])
            slab.add(prefix + "attn.wq_a.scale", wqkv_s[:8])
            slab.add(prefix + "attn.wkv.scale", wqkv_s[8:12])
        else:
            put_direct(prefix + "attn.wq_a.weight", sa.wq_a.weight)
            slab.add(prefix + "attn.wq_a.scale", _scale_to_e8m0_u8(sa.wq_a.weight_scale_inv))
            put_direct(prefix + "attn.wkv.weight", sa.wkv.weight)
            slab.add(prefix + "attn.wkv.scale", _scale_to_e8m0_u8(sa.wkv.weight_scale_inv))

        put_direct(prefix + "attn.wq_b.weight", sa.wq_b.weight, sharded="rows")
        slab.add(
            prefix + "attn.wq_b.scale",
            _scale_to_e8m0_u8(sa.wq_b.weight_scale_inv),
            sharded="rows",
        )

        if woa_bank is not None and idx in woa_bank["seen_w"] and idx in woa_bank["seen_s"]:
            put_direct(prefix + "attn.wo_a.weight", woa_bank["weight"][idx], sharded="rows")
            put_direct(prefix + "attn.wo_a.scale", woa_bank["scale"][idx], sharded="rows")
        elif sa.wo_a.weight.dtype == torch.float8_e4m3fn:
            put_direct(prefix + "attn.wo_a.weight", sa.wo_a.weight, sharded="rows")
            slab.add(
                prefix + "attn.wo_a.scale",
                _scale_to_e8m0_u8(sa.wo_a.weight_scale_inv),
                sharded="rows",
            )

        put_direct(prefix + "attn.wo_b.weight", sa.wo_b.weight, sharded="cols")
        slab.add(
            prefix + "attn.wo_b.scale",
            _scale_to_e8m0_u8(sa.wo_b.weight_scale_inv),
            sharded="cols",
        )

        put_direct(prefix + "attn.q_norm.weight", sa.q_norm.weight)
        put_direct(prefix + "attn.kv_norm.weight", sa.kv_norm.weight)
        put_direct(prefix + "attn.attn_sink", sa.attn_sink)

        ratio = int(sa.compress_ratio or 0)
        if ratio in (4, 128):
            comp_pairs = [(prefix + "attn.compressor", sa.compressor, 512)]
            if ratio == 4:
                comp_pairs.append(
                    (prefix + "attn.indexer.compressor", sa.indexer.compressor, 128)
                )
            for cprefix, comp, dim in comp_pairs:
                width = dim * (2 if ratio == 4 else 1)
                wkv_gate = comp.wkv_gate.weight.detach()
                assert wkv_gate.shape == (2 * width, 4096) and wkv_gate.is_contiguous()
                put_direct(cprefix + ".wkv.weight", wkv_gate[:width])
                put_direct(cprefix + ".wgate.weight", wkv_gate[width:])
                cnorm = comp.norm.weight.detach()
                if cnorm.dtype == torch.bfloat16 and cnorm.is_contiguous():
                    put_direct(cprefix + ".norm.weight", cnorm)
                else:
                    slab.add(cprefix + ".norm.weight", cnorm.to(torch.bfloat16))
                ape = comp.ape.detach()
                if ratio == 4 and getattr(comp, "ape_converted", False):
                    # Undo Compressor._apply_ape_hotfix: [2, 4, dim] -> [4, 2, dim] -> [4, 2*dim]
                    unperm = ape.view(2, 4, dim).transpose(0, 1).contiguous().view(4, width)
                    slab.add(cprefix + ".ape", unperm)
                else:
                    put_direct(cprefix + ".ape", ape)

            if ratio == 4:
                idxr = sa.indexer
                put_direct(prefix + "attn.indexer.wq_b.weight", idxr.wq_b.weight)
                slab.add(
                    prefix + "attn.indexer.wq_b.scale",
                    _scale_to_e8m0_u8(idxr.wq_b.weight_scale_inv),
                )
                put_direct(
                    prefix + "attn.indexer.weights_proj.weight",
                    idxr.weights_proj.weight,
                )

    meta_blob, slab_entries = slab.finalize()
    # Keep meta_blob and woa_bank alive on the worker for the lifetime of the SGLang server.
    worker._nexrt_nonrouted_meta_blob = meta_blob
    worker._nexrt_woa_bank_ref = woa_bank
    for k, v in slab_entries.items():
        if k.startswith("__moe."):
            _, lidx, field = k.split(".")
            moe_shared[lidx][field] = v
        else:
            entries[k] = v

    torch.cuda.synchronize(device)
    _atomic_write_json(
        root / f"r{rank}-nonrouted.json",
        {
            "entries": entries,
            "moe_shared": moe_shared,
            "meta_blob_nbytes": int(meta_blob.nbytes),
            "woa_bank_nbytes": (
                int(woa_bank["weight"].nbytes + woa_bank["scale"].nbytes)
                if woa_bank is not None
                else 0
            ),
        },
    )


# Wave 8 + Wave 10.1: Export live V4 paged KV/compressor pools and non-routed weights
# once target and draft attention backends/memory pools finish initializing.
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

_orig_init_attn_backends = DSparkWorkerV2.init_attention_backends
_HANDOFF_SLOTS = 8
_HANDOFF_MAX_CTX = 262400


def _init_attn_backends_and_export_kvpool(self, *args, **kwargs):
    result = _orig_init_attn_backends(self, *args, **kwargs)
    if not getattr(self, "_hosts_draft", False) or "NEXRT_IPC_DIR" not in os.environ:
        return result
    root = Path(os.environ["NEXRT_IPC_DIR"])
    root.mkdir(exist_ok=True, mode=0o700)
    if os.environ.get("NEXRT_EXPORT_WEIGHTS") == "1":
        _export_nonrouted_weights(self)

    runner = self.model_runner
    pool = runner.token_to_kv_pool
    draft_runner = self.draft_model_runner
    draft_pool = draft_runner.token_to_kv_pool

    target_layers = []
    for layer_id in range(43):
        layer = runner.model.model.layers[layer_id]
        ratio = int(layer.self_attn.compress_ratio or 0)
        entry = {
            "ratio": ratio,
            "swa_buf": handle_for(pool.get_swa_raw_buffer(layer_id)),
            "swa_page_size": int(pool.get_swa_key_page_size()),
            "extra_buf": None,
            "extra_page_size": 0,
            "index_buf": None,
            "index_page_size": 0,
            "attn_cs": None,
            "idx_cs": None,
        }
        if ratio:
            entry["extra_buf"] = handle_for(pool.get_extra_key_buffer(layer_id))
            entry["extra_page_size"] = int(pool.get_extra_key_page_size(layer_id))
            cp = pool.get_attention_compress_states(layer_id)
            cs_t = cp.kv_score_buffer.kv_score
            entry["attn_cs"] = {
                "buf": handle_for(cs_t),
                "rows": int(cs_t.shape[0]),
                "bf16": int(cs_t.dtype == torch.bfloat16),
                "req_scoped": int(bool(cp.request_scoped)),
                "ring_size": int(cp.ring_size),
                "swa_page_size": int(cp.swa_page_size or pool.get_swa_key_page_size()),
            }
            if ratio == 4:
                index_pool = pool.index_pools[4]
                entry["index_buf"] = handle_for(pool.get_index_k_with_scale_buffer(layer_id))
                entry["index_page_size"] = int(index_pool.page_size)
                icp = pool.get_indexer_compress_states(layer_id)
                ics_t = icp.kv_score_buffer.kv_score
                entry["idx_cs"] = {
                    "buf": handle_for(ics_t),
                    "rows": int(ics_t.shape[0]),
                    "bf16": int(ics_t.dtype == torch.bfloat16),
                    "req_scoped": int(bool(icp.request_scoped)),
                    "ring_size": int(icp.ring_size),
                    "swa_page_size": int(icp.swa_page_size or pool.get_swa_key_page_size()),
                }
        target_layers.append(entry)

    draft_stages = []
    for stage in self.draft_model.stages:
        lid = int(stage.self_attn.layer_id)
        draft_stages.append(
            {
                "swa_buf": handle_for(draft_pool.get_swa_raw_buffer(lid)),
                "swa_page_size": int(draft_pool.get_swa_key_page_size()),
            }
        )

    full_to_swa = getattr(pool, "full_to_swa_index_mapping", None)
    draft_req_pool = getattr(draft_runner, "req_to_token_pool", None)
    draft_req_to_token = (
        draft_req_pool.req_to_token
        if draft_req_pool is not None
        and draft_req_pool.req_to_token.data_ptr() != runner.req_to_token_pool.req_to_token.data_ptr()
        else None
    )
    draft_full_to_swa = (
        None
        if getattr(draft_pool, "swa_uses_full_indices", False)
        else getattr(draft_pool, "full_to_swa_index_mapping", None)
    )

    handoff_meta = {
        "handoff_full_loc": None,
        "handoff_target_swa_tail": None,
        "handoff_draft_swa_tail": None,
    }
    if os.environ.get("NEXRT_EXPORT_PREFILL") == "1":
        self._nexrt_handoff_seq = 0
        self._nexrt_handoff_full_loc = torch.zeros(
            (_HANDOFF_SLOTS, _HANDOFF_MAX_CTX), dtype=torch.int32, device=self.device
        )
        self._nexrt_handoff_target_swa_tail = torch.full(
            (_HANDOFF_SLOTS, 128), -1, dtype=torch.int64, device=self.device
        )
        self._nexrt_handoff_draft_swa_tail = torch.full(
            (_HANDOFF_SLOTS, 128), -1, dtype=torch.int64, device=self.device
        )
        handoff_meta = {
            "handoff_full_loc": handle_for(self._nexrt_handoff_full_loc),
            "handoff_target_swa_tail": handle_for(self._nexrt_handoff_target_swa_tail),
            "handoff_draft_swa_tail": handle_for(self._nexrt_handoff_draft_swa_tail),
        }

    torch.cuda.synchronize()
    kvpool_payload = {
        "req_to_token": handle_for(runner.req_to_token_pool.req_to_token),
        "full_to_swa": handle_for(full_to_swa) if full_to_swa is not None else None,
        "target_layers": target_layers,
        "draft_stages": draft_stages,
        "draft_req_to_token": (
            handle_for(draft_req_to_token) if draft_req_to_token is not None else None
        ),
        "draft_full_to_swa": (
            handle_for(draft_full_to_swa) if draft_full_to_swa is not None else None
        ),
        "draft_swa_req_ring_size": int(getattr(draft_pool, "swa_req_ring_size", 0) or 0),
        **handoff_meta,
    }
    rank = torch.distributed.get_rank()
    _atomic_write_json(root / f"r{rank}-kvpool.json", kvpool_payload)
    return result


DSparkWorkerV2.init_attention_backends = _init_attn_backends_and_export_kvpool

if os.environ.get("NEXRT_EXPORT_PREFILL") == "1":
    _orig_forward_prefill = DSparkWorkerV2._forward_prefill

    def _prefill_with_handoff(self, batch, *args, **kwargs):
        result = _orig_forward_prefill(self, batch, *args, **kwargs)
        if batch.forward_mode.is_idle() or not hasattr(self, "_nexrt_handoff_full_loc"):
            return result
        root = Path(os.environ["NEXRT_IPC_DIR"])
        rank = torch.distributed.get_rank()
        runner = self.model_runner
        pool = runner.token_to_kv_pool
        draft_runner = self.draft_model_runner
        draft_pool = draft_runner.token_to_kv_pool
        req_to_token = runner.req_to_token_pool.req_to_token
        d_req_pool = getattr(draft_runner, "req_to_token_pool", None)
        d_req_to_token = (
            d_req_pool.req_to_token if d_req_pool is not None else req_to_token
        )
        d_ring_size = int(getattr(draft_pool, "swa_req_ring_size", 0) or 0)

        published = []
        for idx, req in enumerate(batch.reqs):
            ctx = int(batch.seq_lens[idx])
            if ctx < len(req.origin_input_ids) or ctx <= 0 or ctx > _HANDOFF_MAX_CTX:
                continue
            h_slot = self._nexrt_handoff_seq % _HANDOFF_SLOTS
            self._nexrt_handoff_seq += 1
            req_idx = int(req.kv.req_pool_idx)
            anchor = int(result.next_token_ids[idx])

            full_row = req_to_token[req_idx, :ctx]
            self._nexrt_handoff_full_loc[h_slot, :ctx].copy_(full_row.to(torch.int32))
            tail_len = min(ctx, 128)
            tail_pos = torch.arange(ctx - tail_len, ctx, device=self.device, dtype=torch.int64)
            tail_full = full_row[-tail_len:].to(torch.int64)
            t_swa = (
                pool.translate_loc_from_full_to_swa(tail_full).to(torch.int64)
                if getattr(pool, "full_to_swa_index_mapping", None) is not None
                else tail_full
            )
            self._nexrt_handoff_target_swa_tail[h_slot].fill_(-1)
            self._nexrt_handoff_target_swa_tail[h_slot, tail_pos & 127] = t_swa

            tail_d_full = d_req_to_token[req_idx, ctx - tail_len : ctx].to(torch.int64)
            if d_ring_size > 0:
                d_swa = req_idx * d_ring_size + (tail_pos % d_ring_size)
            elif getattr(draft_pool, "swa_uses_full_indices", False) or getattr(
                draft_pool, "full_to_swa_index_mapping", None
            ) is None:
                d_swa = tail_d_full
            else:
                d_swa = draft_pool.translate_loc_from_full_to_swa(tail_d_full).to(torch.int64)
            self._nexrt_handoff_draft_swa_tail[h_slot].fill_(-1)
            self._nexrt_handoff_draft_swa_tail[h_slot, tail_pos & 127] = d_swa

            if (
                os.environ.get("NEXRT_EXPORT_PREFILL_REF") == "1"
                and len(batch.reqs) == 1
                and str(req.rid).startswith("w8-ref-")
            ):
                from sglang.test.kernels.deepseek_v4.k_cache_reference import (
                    dequantize_k_cache_paged_ref,
                )
                from nexrt.models.deepseek_v4_flash.tools.sglang_capture import capture_state

                ref_layers = capture_state(runner, batch, list(range(43)), ctx)
                ref_draft = []
                for stg in self.draft_model.stages:
                    ring_ref = torch.zeros((128, 512), dtype=torch.bfloat16, device=self.device)
                    ring_ref[tail_pos % 128] = dequantize_k_cache_paged_ref(
                        draft_pool.get_swa_raw_buffer(stg.self_attn.layer_id),
                        d_swa,
                        draft_pool.get_swa_key_page_size(),
                    ).reshape(-1, 512)
                    ref_draft.append(ring_ref.cpu())
                ref_path = root / f"ref-{req.rid}-rank{rank}.pt"
                tmp_pt = ref_path.with_suffix(f".{os.getpid()}.tmp")
                torch.save(
                    {
                        "rid": req.rid,
                        "context": ctx,
                        "anchor": anchor,
                        "req_pool_idx": req_idx,
                        "layers": ref_layers,
                        "draft_rings": ref_draft,
                    },
                    tmp_pt,
                )
                tmp_pt.replace(ref_path)

            published.append(
                {
                    "rid": str(req.rid),
                    "handoff_slot": h_slot,
                    "req_pool_idx": req_idx,
                    "draft_req_pool_idx": req_idx,
                    "context": ctx,
                    "anchor": anchor,
                }
            )

        if published:
            torch.cuda.current_stream(self.device).synchronize()
            for meta in published:
                safe_rid = re.sub(r"[^A-Za-z0-9_.-]", "_", meta["rid"])
                _atomic_write_json(root / f"r{rank}-prefill-{safe_rid}.json", meta)
                _atomic_write_json(root / f"r{rank}-prefill-latest.json", meta)
        return result

    DSparkWorkerV2._forward_prefill = _prefill_with_handoff
