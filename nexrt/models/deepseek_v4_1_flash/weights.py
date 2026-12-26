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

"""Fast TP=8 safetensors loader & GPU MXFP4 WGMMA packer for DeepSeek-V4.1-Flash-1017."""

from __future__ import annotations

import ctypes
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from . import config as C
from .cuda_build import build_so
from .nvls_inbox import alloc_ipc_peer_mapped_tensor, alloc_peer_mapped_tensor


def precompute_rope_cos_sin(
    dim: int,
    max_seq_len: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> torch.Tensor:
    """Exact parity with ref/official/model.py::precompute_freqs_cis -> float32 [max_seq_len, dim//2, 2]."""
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), freqs)
    cos_sin = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    return cos_sin.to(device=device)


def build_engram_metadata(ckpt_dir: Path, device: torch.device) -> dict[str, Any]:
    """Build exact Engram compressed token_map, primes, offsets, and multipliers matching official engram.py."""
    from sympy import isprime
    from tokenizers import Regex, normalizers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    vocab_size = len(key_to_new)
    assert vocab_size == C.ENGRAM_COMPRESSED_VOCAB, (vocab_size, C.ENGRAM_COMPRESSED_VOCAB)
    pad_compressed_id = lookup[C.ENGRAM_PAD_ID]

    # Exact primes & offsets per Engram layer
    seen: set[int] = set()
    layer_primes = []
    layer_offsets = []
    for _ in C.ENGRAM_LAYERS:
        flat_p = []
        for _ in range(C.ENGRAM_MAX_NGRAM - 1):
            cur = C.ENGRAM_VOCAB_SIZE - 1
            for _ in range(C.ENGRAM_HEADS):
                cur += 1
                while not isprime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                flat_p.append(cur)
        offs = np.cumsum([0, *flat_p[:-1]]).tolist()
        layer_primes.append(torch.tensor(flat_p, dtype=torch.int64, device=device))
        layer_offsets.append(torch.tensor(offs, dtype=torch.int64, device=device))

    # Exact multipliers per Engram layer
    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // vocab_size) // 2)
    layer_mults = []
    for lid in C.ENGRAM_LAYERS:
        gen = np.random.default_rng(10007 * lid)
        vals = gen.integers(low=0, high=mult_bound, size=(C.ENGRAM_MAX_NGRAM,), dtype=np.int64)
        layer_mults.append(torch.tensor(vals * 2 + 1, dtype=torch.int64, device=device))

    return {
        "token_map": torch.tensor(lookup, dtype=torch.int32, device=device),
        "pad_compressed_id": int(pad_compressed_id),
        "primes": layer_primes,
        "offsets": layer_offsets,
        "multipliers": layer_mults,
    }


def _pack_mxfp4_experts_gpu(
    pack_lib: ctypes.CDLL,
    raw_w: torch.Tensor,
    raw_s: torch.Tensor,
    n_experts: int,
    n_rows: int,
    k_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run PackMxfp4Wgmma on GPU to produce (packed_q, packed_d, row_norm_ws)."""
    assert raw_w.is_cuda and raw_s.is_cuda
    assert raw_w.shape == (n_experts, n_rows, k_dim // 2)
    assert raw_s.shape == (n_experts, n_rows, k_dim // 32)
    n_tiles = n_rows // 64
    k_blks = k_dim // 32
    packed_q = torch.empty((n_experts, n_tiles, k_blks, 1024), dtype=torch.uint8, device=raw_w.device)
    packed_d = torch.empty((n_experts, n_tiles, k_blks, 64), dtype=torch.uint8, device=raw_w.device)
    ws_out = torch.empty((n_experts, n_rows), dtype=torch.float32, device=raw_w.device)

    fn = pack_lib.PackMxfp4Wgmma
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    rc = fn(
        raw_w.data_ptr(),
        raw_s.data_ptr(),
        packed_q.data_ptr(),
        packed_d.data_ptr(),
        ws_out.data_ptr(),
        n_experts,
        n_rows,
        k_dim,
        torch.cuda.current_stream(raw_w.device).cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"PackMxfp4Wgmma failed with rc={rc}")
    return packed_q, packed_d, ws_out


@dataclass
class EngramWeights:
    layer_id: int
    layer_hash_idx: int
    part_num_embeddings: int
    embed_w_local: Any
    embed_s_local: Any
    embed_w_peers: torch.Tensor
    embed_s_peers: torch.Tensor
    embed_w_guard: Any
    embed_s_guard: Any
    wkv_w: torch.Tensor      # [3200, 6144] uint8 (FP8 E4M3) -> [5, 640] local slice!
    wkv_s: torch.Tensor      # [100, 192] uint8 (FP8 E8M0)
    qk_w_f32: torch.Tensor   # [4, 640] float32 = (q_weight * k_weight)[:, rank*640:(rank+1)*640]
    shard_starts: torch.Tensor | None = None  # optional [8] int64 for non-uniform SGLang VMM IPC shards


@dataclass
class LayerWeights:
    layer_id: int
    is_draft: bool
    compress_ratio: int
    is_kv_source: bool
    is_index_source: bool
    is_cand_source: bool
    uses_candidates: bool
    # Norms & mHC
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    hc_attn_fn: torch.Tensor
    hc_attn_base: torch.Tensor
    hc_attn_scale: torch.Tensor
    hc_ffn_fn: torch.Tensor
    hc_ffn_base: torch.Tensor
    hc_ffn_scale: torch.Tensor
    # Attention FP8 [32,32] + norms + sink
    wq_a_w: torch.Tensor
    wq_a_s: torch.Tensor
    q_norm: torch.Tensor
    wq_b_w: torch.Tensor     # [4096, 1280]
    wq_b_s: torch.Tensor     # [128, 40]
    wkv_w: torch.Tensor      # [512, 5120]
    wkv_s: torch.Tensor      # [16, 160]
    kv_norm: torch.Tensor    # [512]
    attn_sink: torch.Tensor  # [8] FP32
    wo_a_w: torch.Tensor     # [1024, 4096]
    wo_a_s: torch.Tensor     # [32, 128]
    wo_b_w: torch.Tensor     # [5120, 1024]
    wo_b_s: torch.Tensor     # [160, 32]
    # Optional compressor (KV sources L2, 8, 14, 20)
    comp_wkv: torch.Tensor | None = None    # [512, 5120] BF16
    comp_wgate: torch.Tensor | None = None  # [512, 5120] BF16 (ratio 2 only)
    comp_norm: torch.Tensor | None = None   # [512] BF16
    idx_wk: torch.Tensor | None = None      # [128, 512] BF16
    idx_k_norm: torch.Tensor | None = None  # [128] BF16
    # Optional indexer Q (index sources L2, 8, 14, 20, 24, 28, 32, 36; replicated!)
    idx_wqb_w: torch.Tensor | None = None   # [4096, 1280] FP8
    idx_wqb_s: torch.Tensor | None = None   # [128, 40] E8M0
    idx_wproj: torch.Tensor | None = None   # [32, 5120] BF16
    # MoE router + packed MXFP4 routed experts + shared FP8 [32,32] expert
    gate_w: torch.Tensor | None = None      # [E, 5120] BF16
    gate_bias: torch.Tensor | None = None   # [E] FP32
    w13_q: torch.Tensor | None = None       # [E, 9, 160, 1024] uint8
    w13_d: torch.Tensor | None = None       # [E, 9, 160, 64] uint8
    w13_ws: torch.Tensor | None = None      # [E, 576] float32
    w2_q: torch.Tensor | None = None        # [E, 80, 9, 1024] uint8
    w2_d: torch.Tensor | None = None        # [E, 80, 9, 64] uint8
    w2_ws: torch.Tensor | None = None       # [E, 5120] float32
    sh_w13_w: torch.Tensor | None = None    # [576, 5120] uint8 (cat(w1[288], w3[288]))
    sh_w13_s: torch.Tensor | None = None    # [18, 160] uint8
    sh_w2_w: torch.Tensor | None = None     # [5120, 288] uint8
    sh_w2_s: torch.Tensor | None = None     # [160, 9] uint8
    # Optional Engram (L1, L14)
    engram: EngramWeights | None = None


@dataclass
class ModelWeights:
    rank: int
    device: torch.device
    embed_local: torch.Tensor
    embed_peers: torch.Tensor
    embed_handle: Any
    final_norm: torch.Tensor
    head_w: torch.Tensor              # [16160, 5120] BF16 (TP8 shard)
    # DSpark draft head weights
    main_proj_w: torch.Tensor | None = None    # [5120, 15360] FP8
    main_proj_s: torch.Tensor | None = None    # [160, 480] E8M0
    main_norm: torch.Tensor | None = None      # [5120] BF16
    draft_norm: torch.Tensor | None = None     # [5120] BF16 (mtp.2.norm)
    markov_embed_local: torch.Tensor | None = None  # [16160, 256] BF16
    markov_embed_peers: torch.Tensor | None = None
    markov_embed_handle: Any = None
    markov_head_w: torch.Tensor | None = None  # [16160, 256] BF16
    conf_proj_w: torch.Tensor | None = None    # [5376] FP32
    # Engram metadata
    engram_meta: dict[str, Any] | None = None
    # Layers
    layers: dict[int, LayerWeights] = field(default_factory=dict)
    draft_layers: dict[int, LayerWeights] = field(default_factory=dict)


class CheckpointReader:
    """Thread-safe safetensors slice reader with minimal I/O."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = Path(ckpt_dir)
        self.weight_map: dict[str, str] = json.loads(
            (self.ckpt_dir / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self._handles: dict[str, Any] = {}

    def _file(self, fname: str):
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(str(self.ckpt_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def read(self, key: str, row_slice: slice | None = None, col_slice: slice | None = None) -> torch.Tensor:
        f = self._file(self.weight_map[key])
        if row_slice is None and col_slice is None:
            t = f.get_tensor(key)
        else:
            sl = f.get_slice(key)
            if col_slice is None:
                t = sl[row_slice]
            elif row_slice is None:
                t = sl[:, col_slice]
            else:
                t = sl[row_slice, col_slice]
        return t.contiguous()

    def close(self):
        self._handles.clear()


def _pack_hc_oz2(w_f32: torch.Tensor) -> torch.Tensor:
    """Pack [24, 20480] FP32 mHC weight into Ozaki-2 [48, 20480] BF16 (hi[0..23], lo[24..47])."""
    w_hi = w_f32.to(torch.bfloat16)
    w_lo = (w_f32 - w_hi.float()).to(torch.bfloat16)
    return torch.cat([w_hi, w_lo], dim=0).contiguous()


def _as_u8(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.view(torch.uint8).to(device=device, non_blocking=True).contiguous()


def load_weights(
    ckpt_dir: Path | str = C.CKPT_DIR,
    device: torch.device | None = None,
    group=None,
    target_layer_ids: tuple[int, ...] | None = None,
    load_draft: bool = True,
    load_engram: bool = True,
    single_rank_test: bool = False,
    rank_override: int = 0,
    ipc_engram_dir: Path | str | None = None,
    ipc_bank: Any = None,
) -> ModelWeights:
    """Load DeepSeek-V4.1-Flash-1017 TP8 weights & pack MXFP4 experts on GPU."""
    t0 = time.perf_counter()
    ckpt_dir = Path(ckpt_dir)
    if single_rank_test:
        rank = rank_override
        device = torch.device("cuda:0") if device is None else torch.device(device)
    else:
        group = dist.group.WORLD if group is None else group
        rank = dist.get_rank(group)
        device = torch.device(f"cuda:{torch.cuda.current_device()}") if device is None else torch.device(device)

    reader = CheckpointReader(ckpt_dir)
    pack_lib = build_so("moe_mega.cu", rows=6, batch_size=1)

    if target_layer_ids is None:
        target_layer_ids = tuple(range(C.LAYERS))

    # 1. Global embed & head
    v_sl = slice(rank * C.SHARD_VOCAB, (rank + 1) * C.SHARD_VOCAB)
    embed_cpu = reader.read("embed.weight", row_slice=v_sl)
    if single_rank_test:
        embed_local = embed_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        embed_peers = torch.tensor([embed_local.data_ptr()] * 8, dtype=torch.int64, device=device)
        embed_handle = None
    else:
        embed_local, embed_peers, embed_handle = alloc_peer_mapped_tensor(
            (C.SHARD_VOCAB, C.HID), torch.bfloat16, device, group
        )
        embed_local.copy_(embed_cpu)

    final_norm = reader.read("norm.weight").to(device=device, dtype=torch.bfloat16).contiguous()
    head_w = reader.read("head.weight", row_slice=v_sl).to(device=device, dtype=torch.bfloat16).contiguous()

    # 2. Draft head globals
    main_proj_w = main_proj_s = main_norm = draft_norm = None
    markov_embed_local = markov_embed_peers = markov_embed_handle = markov_head_w = conf_proj_w = None
    if load_draft:
        main_proj_w = _as_u8(reader.read("mtp.0.main_proj.weight"), device)
        main_proj_s = _as_u8(reader.read("mtp.0.main_proj.scale"), device)
        main_norm = reader.read("mtp.0.main_norm.weight").to(device=device, dtype=torch.bfloat16).contiguous()
        draft_norm = reader.read("mtp.2.norm.weight").to(device=device, dtype=torch.bfloat16).contiguous()
        me_cpu = reader.read("mtp.2.markov_head.embed.weight", row_slice=v_sl)
        if single_rank_test:
            markov_embed_local = me_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
            markov_embed_peers = torch.tensor([markov_embed_local.data_ptr()] * 8, dtype=torch.int64, device=device)
        else:
            markov_embed_local, markov_embed_peers, markov_embed_handle = alloc_peer_mapped_tensor(
                (C.SHARD_VOCAB, C.MARKOV_RANK), torch.bfloat16, device, group
            )
            markov_embed_local.copy_(me_cpu)
        markov_head_w = (
            reader.read("mtp.2.markov_head.head.weight", row_slice=v_sl)
            .to(device=device, dtype=torch.bfloat16)
            .contiguous()
        )
        conf_proj_w = (
            reader.read("mtp.2.confidence_head.proj.weight")
            .reshape(C.CONFIDENCE_DIM)
            .to(device=device, dtype=torch.float32)
            .contiguous()
        )

    # 3. Engram metadata
    engram_meta = None
    if load_engram and any(l in C.ENGRAM_LAYERS for l in target_layer_ids):
        engram_meta = build_engram_metadata(ckpt_dir, device)

    def _load_one_layer(prefix: str, layer_id: int, is_draft: bool) -> LayerWeights:
        n_exp, _, _ = C.moe_params_for(layer_id)
        ratio = 0 if is_draft else C.COMPRESS_RATIOS[layer_id]
        is_kv_src = (not is_draft) and (layer_id in C.KV_SOURCES)
        is_idx_src = (not is_draft) and (layer_id in C.INDEX_SOURCES)
        is_cand_src = (not is_draft) and (layer_id == C.CANDIDATE_SOURCE)
        uses_cands = (not is_draft) and (layer_id > C.CANDIDATE_SOURCE) and is_idx_src

        # Attention slices
        qb_r = slice(rank * 4096, (rank + 1) * 4096)
        qb_sr = slice(rank * 128, (rank + 1) * 128)
        oa_r = slice(rank * 1024, (rank + 1) * 1024)
        oa_sr = slice(rank * 32, (rank + 1) * 32)
        ob_c = slice(rank * 1024, (rank + 1) * 1024)
        ob_sc = slice(rank * 32, (rank + 1) * 32)
        sink_sl = slice(rank * 8, (rank + 1) * 8)

        lw = LayerWeights(
            layer_id=layer_id,
            is_draft=is_draft,
            compress_ratio=ratio,
            is_kv_source=is_kv_src,
            is_index_source=is_idx_src,
            is_cand_source=is_cand_src,
            uses_candidates=uses_cands,
            attn_norm=reader.read(f"{prefix}.attn_norm.weight").to(device=device, dtype=torch.bfloat16),
            ffn_norm=reader.read(f"{prefix}.ffn_norm.weight").to(device=device, dtype=torch.bfloat16),
            hc_attn_fn=_pack_hc_oz2(reader.read(f"{prefix}.hc_attn_fn").to(device=device, dtype=torch.float32)),
            hc_attn_base=reader.read(f"{prefix}.hc_attn_base").to(device=device, dtype=torch.float32),
            hc_attn_scale=reader.read(f"{prefix}.hc_attn_scale").to(device=device, dtype=torch.float32),
            hc_ffn_fn=_pack_hc_oz2(reader.read(f"{prefix}.hc_ffn_fn").to(device=device, dtype=torch.float32)),
            hc_ffn_base=reader.read(f"{prefix}.hc_ffn_base").to(device=device, dtype=torch.float32),
            hc_ffn_scale=reader.read(f"{prefix}.hc_ffn_scale").to(device=device, dtype=torch.float32),
            wq_a_w=_as_u8(reader.read(f"{prefix}.attn.wq_a.weight"), device),
            wq_a_s=_as_u8(reader.read(f"{prefix}.attn.wq_a.scale"), device),
            q_norm=reader.read(f"{prefix}.attn.q_norm.weight").to(device=device, dtype=torch.bfloat16),
            wq_b_w=_as_u8(reader.read(f"{prefix}.attn.wq_b.weight", row_slice=qb_r), device),
            wq_b_s=_as_u8(reader.read(f"{prefix}.attn.wq_b.scale", row_slice=qb_sr), device),
            wkv_w=_as_u8(reader.read(f"{prefix}.attn.wkv.weight"), device),
            wkv_s=_as_u8(reader.read(f"{prefix}.attn.wkv.scale"), device),
            kv_norm=reader.read(f"{prefix}.attn.kv_norm.weight").to(device=device, dtype=torch.bfloat16),
            attn_sink=reader.read(f"{prefix}.attn.attn_sink", row_slice=sink_sl).to(device=device, dtype=torch.float32),
            wo_a_w=_as_u8(reader.read(f"{prefix}.attn.wo_a.weight", row_slice=oa_r), device),
            wo_a_s=_as_u8(reader.read(f"{prefix}.attn.wo_a.scale", row_slice=oa_sr), device),
            wo_b_w=_as_u8(reader.read(f"{prefix}.attn.wo_b.weight", col_slice=ob_c), device),
            wo_b_s=_as_u8(reader.read(f"{prefix}.attn.wo_b.scale", col_slice=ob_sc), device),
        )

        if is_kv_src:
            lw.comp_wkv = reader.read(f"{prefix}.attn.compressor.wkv.weight").to(device=device, dtype=torch.bfloat16)
            lw.comp_norm = reader.read(f"{prefix}.attn.compressor.norm.weight").to(device=device, dtype=torch.bfloat16)
            if ratio > 1:
                lw.comp_wgate = reader.read(f"{prefix}.attn.compressor.wgate.weight").to(
                    device=device, dtype=torch.bfloat16
                )
            lw.idx_wk = reader.read(f"{prefix}.attn.indexer.wk.weight").to(device=device, dtype=torch.bfloat16)
            lw.idx_k_norm = reader.read(f"{prefix}.attn.indexer.k_norm.weight").to(device=device, dtype=torch.bfloat16)

        if is_idx_src:
            lw.idx_wqb_w = _as_u8(reader.read(f"{prefix}.attn.indexer.wq_b.weight"), device)
            lw.idx_wqb_s = _as_u8(reader.read(f"{prefix}.attn.indexer.wq_b.scale"), device)
            lw.idx_wproj = reader.read(f"{prefix}.attn.indexer.weights_proj.weight").to(
                device=device, dtype=torch.bfloat16
            )

        # MoE router + shared expert
        lw.gate_w = reader.read(f"{prefix}.ffn.gate.weight").to(device=device, dtype=torch.bfloat16)
        lw.gate_bias = reader.read(f"{prefix}.ffn.gate.bias").to(device=device, dtype=torch.float32)

        r_sl = slice(rank * C.RINTER, (rank + 1) * C.RINTER)
        rs_sl = slice(rank * (C.RINTER // 32), (rank + 1) * (C.RINTER // 32))
        w1_sh = reader.read(f"{prefix}.ffn.shared_experts.w1.weight", row_slice=r_sl).view(torch.uint8)
        w3_sh = reader.read(f"{prefix}.ffn.shared_experts.w3.weight", row_slice=r_sl).view(torch.uint8)
        s1_sh = reader.read(f"{prefix}.ffn.shared_experts.w1.scale", row_slice=rs_sl).view(torch.uint8)
        s3_sh = reader.read(f"{prefix}.ffn.shared_experts.w3.scale", row_slice=rs_sl).view(torch.uint8)
        lw.sh_w13_w = torch.cat([w1_sh, w3_sh], dim=0).to(device=device, non_blocking=True).contiguous()
        lw.sh_w13_s = torch.cat([s1_sh, s3_sh], dim=0).to(device=device, non_blocking=True).contiguous()
        lw.sh_w2_w = _as_u8(reader.read(f"{prefix}.ffn.shared_experts.w2.weight", col_slice=r_sl), device)
        lw.sh_w2_s = _as_u8(reader.read(f"{prefix}.ffn.shared_experts.w2.scale", col_slice=rs_sl), device)

        # Routed MXFP4 experts -> batch read CPU slices -> upload -> PackMxfp4Wgmma on GPU!
        w2_c_sl = slice(rank * (C.RINTER // 2), (rank + 1) * (C.RINTER // 2))  # 144 bytes = 288 FP4
        raw_w13 = torch.empty((n_exp, C.W13_ROWS, C.HID // 2), dtype=torch.uint8)
        raw_s13 = torch.empty((n_exp, C.W13_ROWS, C.HID // 32), dtype=torch.uint8)
        raw_w2 = torch.empty((n_exp, C.HID, C.RINTER // 2), dtype=torch.uint8)
        raw_s2 = torch.empty((n_exp, C.HID, C.RINTER // 32), dtype=torch.uint8)

        for e in range(n_exp):
            ep = f"{prefix}.ffn.experts.{e}"
            raw_w13[e, : C.RINTER] = reader.read(f"{ep}.w1.weight", row_slice=r_sl).view(torch.uint8)
            raw_w13[e, C.RINTER :] = reader.read(f"{ep}.w3.weight", row_slice=r_sl).view(torch.uint8)
            raw_s13[e, : C.RINTER] = reader.read(f"{ep}.w1.scale", row_slice=r_sl).view(torch.uint8)
            raw_s13[e, C.RINTER :] = reader.read(f"{ep}.w3.scale", row_slice=r_sl).view(torch.uint8)
            raw_w2[e] = reader.read(f"{ep}.w2.weight", col_slice=w2_c_sl).view(torch.uint8)
            raw_s2[e] = reader.read(f"{ep}.w2.scale", col_slice=rs_sl).view(torch.uint8)

        w13_gpu = raw_w13.to(device=device)
        s13_gpu = raw_s13.to(device=device)
        lw.w13_q, lw.w13_d, lw.w13_ws = _pack_mxfp4_experts_gpu(pack_lib, w13_gpu, s13_gpu, n_exp, C.W13_ROWS, C.HID)
        del w13_gpu, s13_gpu

        w2_gpu = raw_w2.to(device=device)
        s2_gpu = raw_s2.to(device=device)
        lw.w2_q, lw.w2_d, lw.w2_ws = _pack_mxfp4_experts_gpu(pack_lib, w2_gpu, s2_gpu, n_exp, C.HID, C.RINTER)
        del w2_gpu, s2_gpu

        # Optional Engram weights (L1, L14)
        if load_engram and (not is_draft) and (layer_id in C.ENGRAM_LAYERS):
            h_idx = C.ENGRAM_LAYERS.index(layer_id)
            total_rows = C.ENGRAM_NUM_EMBEDDINGS[h_idx]
            part_rows = (total_rows + C.TP_SIZE - 1) // C.TP_SIZE
            shard_starts = None
            if ipc_engram_dir is not None:
                assert ipc_bank is not None, "ipc_bank is required when ipc_engram_dir is set"
                ew_peers, es_peers, shard_starts = ipc_bank.import_vmm_engram_peers(
                    Path(ipc_engram_dir), layer_id
                )
                ew_loc = es_loc = ew_guard = es_guard = None
            else:
                r0 = rank * part_rows
                r1 = min(total_rows, r0 + part_rows)
                ew_cpu = reader.read(f"{prefix}.engram.embed.weight", row_slice=slice(r0, r1)).view(torch.uint8)
                es_cpu = reader.read(f"{prefix}.engram.embed.scale", row_slice=slice(r0, r1)).view(torch.uint8)

                if single_rank_test:
                    ew_loc = torch.zeros((part_rows, C.ENGRAM_HEAD_DIM), dtype=torch.uint8, device=device)
                    es_loc = torch.zeros((part_rows, C.ENGRAM_HEAD_DIM // 32), dtype=torch.uint8, device=device)
                    ew_loc[: r1 - r0].copy_(ew_cpu)
                    es_loc[: r1 - r0].copy_(es_cpu)
                    ew_peers = torch.tensor([ew_loc.data_ptr()] * 8, dtype=torch.int64, device=device)
                    es_peers = torch.tensor([es_loc.data_ptr()] * 8, dtype=torch.int64, device=device)
                    ew_guard = es_guard = None
                else:
                    ew_loc, ew_peers, ew_guard = alloc_ipc_peer_mapped_tensor(
                        (part_rows, C.ENGRAM_HEAD_DIM), torch.uint8, device, group
                    )
                    es_loc, es_peers, es_guard = alloc_ipc_peer_mapped_tensor(
                        (part_rows, C.ENGRAM_HEAD_DIM // 32), torch.uint8, device, group
                    )
                    ew_loc.copy_from_cpu(ew_cpu)
                    es_loc.copy_from_cpu(es_cpu)

            # TP8-shard engram.wkv [25600, 6144] -> [5 * 640 = 3200, 6144] (g=0..3 keys + g=4 value!)
            wkv_parts = []
            wkv_s_parts = []
            for g in range(5):
                rr = slice(g * C.HID + rank * C.ENGRAM_LOCAL_HID, g * C.HID + (rank + 1) * C.ENGRAM_LOCAL_HID)
                sr = slice(g * 160 + rank * 20, g * 160 + (rank + 1) * 20)
                wkv_parts.append(reader.read(f"{prefix}.engram.wkv.weight", row_slice=rr).view(torch.uint8))
                wkv_s_parts.append(reader.read(f"{prefix}.engram.wkv.scale", row_slice=sr).view(torch.uint8))
            wkv_w = torch.cat(wkv_parts, dim=0).to(device=device).contiguous()
            wkv_s = torch.cat(wkv_s_parts, dim=0).to(device=device).contiguous()

            qw = reader.read(f"{prefix}.engram.q_weight", col_slice=slice(rank * 640, (rank + 1) * 640)).float()
            kw = reader.read(f"{prefix}.engram.k_weight", col_slice=slice(rank * 640, (rank + 1) * 640)).float()
            qk_w_f32 = (qw * kw).to(device=device).contiguous()

            lw.engram = EngramWeights(
                layer_id=layer_id,
                layer_hash_idx=h_idx,
                part_num_embeddings=part_rows,
                embed_w_local=ew_loc,
                embed_s_local=es_loc,
                embed_w_peers=ew_peers,
                embed_s_peers=es_peers,
                embed_w_guard=ew_guard,
                embed_s_guard=es_guard,
                wkv_w=wkv_w,
                wkv_s=wkv_s,
                qk_w_f32=qk_w_f32,
                shard_starts=shard_starts,
            )

        return lw

    mw = ModelWeights(
        rank=rank,
        device=device,
        embed_local=embed_local,
        embed_peers=embed_peers,
        embed_handle=embed_handle,
        final_norm=final_norm,
        head_w=head_w,
        main_proj_w=main_proj_w,
        main_proj_s=main_proj_s,
        main_norm=main_norm,
        draft_norm=draft_norm,
        markov_embed_local=markov_embed_local,
        markov_embed_peers=markov_embed_peers,
        markov_embed_handle=markov_embed_handle,
        markov_head_w=markov_head_w,
        conf_proj_w=conf_proj_w,
        engram_meta=engram_meta,
    )

    for lid in target_layer_ids:
        mw.layers[lid] = _load_one_layer(f"layers.{lid}", lid, is_draft=False)
    if load_draft:
        for d in range(C.DRAFT_LAYERS):
            mw.draft_layers[d] = _load_one_layer(f"mtp.{d}", C.LAYERS + d, is_draft=True)

    torch.cuda.synchronize(device)
    if not single_rank_test:
        dist.barrier(group=group)
    reader.close()
    if rank == 0:
        dt = time.perf_counter() - t0
        mem_gb = torch.cuda.memory_allocated(device) / (1024**3)
        print(
            f"[dsv41_flash] Loaded {len(mw.layers)} target + {len(mw.draft_layers)} draft layers "
            f"(engram={load_engram}) in {dt:.1f}s | HBM allocated={mem_gb:.2f} GiB",
            flush=True,
        )
    return mw
