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

"""Checkpoint loading and TP=2 sharding for the qwen3_5_35b_a3b backend (BF16 checkpoint).

Tensors are read directly from the Hugging Face checkpoint through its
model.safetensors.index.json; each rank reads only its own slices, as stored (no fold, no
requantization), so a weight update is a copy into the same tensors.

Sharding: attention is head-parallel (rank r owns query heads 8r..8r+7 and KV head r), the GDN
mixer is head-parallel (8 q/k heads and 16 value heads per rank), the MoE is
intermediate-parallel (each rank owns 256 of every expert's 512 intermediate rows), and the
lm_head is vocabulary-parallel. Embedding and norms are replicated.
"""

import json
from functools import lru_cache

import torch
from safetensors import safe_open

from nexrt.models.qwen3_5_35b_a3b.config import MODEL_DIR

TP = 2
N_EXPERTS = 256
MOE_INTER = 512  # moe_intermediate_size == shared_expert_intermediate_size
RINTER = MOE_INTER // TP  # 256 expert-intermediate rows per rank
BF16 = torch.bfloat16


@lru_cache(maxsize=1)
def _weight_map():
    with open(MODEL_DIR / "model.safetensors.index.json", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


class _Reader:
    """Open each checkpoint shard once while reading a group of tensors."""

    def __init__(self):
        self.handles = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for handle in self.handles.values():
            handle.__exit__(None, None, None)
        self.handles.clear()

    def _handle(self, key):
        path = MODEL_DIR / _weight_map()[key]
        if path not in self.handles:
            handle = safe_open(str(path), framework="pt", device="cpu")
            self.handles[path] = handle.__enter__()
        return self.handles[path]

    def get_slice(self, key, index):
        """Read tensor[index] (index: a tuple of slices, any rank) as a CPU tensor."""
        return self._handle(key).get_slice(key)[index]

    def get(self, key, rows=None, cols=None):
        """Read one tensor, optionally a [rows, cols] slice, as a CPU tensor."""
        handle = self._handle(key)
        if rows is None and cols is None:
            return handle.get_tensor(key)
        part = handle.get_slice(key)
        rows = slice(None) if rows is None else rows
        return part[rows] if cols is None else part[rows, cols]


def _layer_prefix(layer):
    return f"model.language_model.layers.{layer}."


def load_embedding(device):
    with _Reader() as r:
        return r.get("model.language_model.embed_tokens.weight").to(device, BF16)


def load_final_norm(device):
    with _Reader() as r:
        return r.get("model.language_model.norm.weight").to(device, BF16)


def load_lm_head(device, rows=None):
    """lm_head [248320, 2048] bf16, or only the given vocab rows (a slice)."""
    with _Reader() as r:
        return r.get("lm_head.weight", rows=rows).to(device, BF16)


def load_layer_norms(layer, device):
    prefix = _layer_prefix(layer)
    with _Reader() as r:
        return (
            r.get(prefix + "input_layernorm.weight").to(device, BF16),
            r.get(prefix + "post_attention_layernorm.weight").to(device, BF16),
        )


def _gather_qkv(tensor, rank, key_rows, value_rows, key_offset, value_offset):
    query = tensor[rank * key_rows : (rank + 1) * key_rows]
    key = tensor[key_offset + rank * key_rows : key_offset + (rank + 1) * key_rows]
    value = tensor[value_offset + rank * value_rows : value_offset + (rank + 1) * value_rows]
    return torch.cat([query, key, value], dim=0)


def load_attention_bf16(layer, rank, device):
    """Full-attention slices of rank `rank`: qkv_w [4608, 2048] stacks its 8 query heads (each
    [256 query | 256 gate] rows, the checkpoint order) over KV head `rank`'s 256 key and 256 value
    rows; o_w [2048, 2048] is o_proj's input columns of those 8 heads; q/k norm weights [256]."""
    prefix = _layer_prefix(layer) + "self_attn."
    q_rows, kv_rows, o_cols = 4096, 256, 2048
    with _Reader() as r:
        q = r.get(prefix + "q_proj.weight", rows=slice(rank * q_rows, (rank + 1) * q_rows))
        k = r.get(prefix + "k_proj.weight", rows=slice(rank * kv_rows, (rank + 1) * kv_rows))
        v = r.get(prefix + "v_proj.weight", rows=slice(rank * kv_rows, (rank + 1) * kv_rows))
        o = r.get(prefix + "o_proj.weight", cols=slice(rank * o_cols, (rank + 1) * o_cols))
        qn = r.get(prefix + "q_norm.weight")
        kn = r.get(prefix + "k_norm.weight")
    return {
        "qkv_w": torch.cat([q, k, v]).to(device, BF16).contiguous(),
        "o_w": o.to(device, BF16).contiguous(),
        "qn": qn.to(device, BF16).contiguous(),
        "kn": kn.to(device, BF16).contiguous(),
    }


def load_linear_attention_bf16(layer, rank, device):
    """GDN slices of rank `rank`: qkvz_w [6144, 2048] = its q (1024) | k (1024) | v (2048) rows of
    in_proj_qkv, then its 2048 in_proj_z rows; b_w / a_w [16, 2048]; conv_w [4096, 4] (the qkv rows'
    taps); a_log_dt fp32 [32] = A_log | dt_bias of its 16 value heads; norm_w [128]; o_w [2048, 2048]
    (out_proj's input columns of its value heads)."""
    prefix = _layer_prefix(layer) + "linear_attn."
    key_dim, value_dim, value_heads = 2048, 4096, 32
    key_rows, value_rows, heads = key_dim // TP, value_dim // TP, value_heads // TP
    rows_v = slice(rank * value_rows, (rank + 1) * value_rows)
    rows_h = slice(rank * heads, (rank + 1) * heads)
    with _Reader() as r:
        qkv = r.get(prefix + "in_proj_qkv.weight")
        conv = r.get(prefix + "conv1d.weight").reshape(key_dim * 2 + value_dim, 4)
        z = r.get(prefix + "in_proj_z.weight", rows=rows_v)
        b = r.get(prefix + "in_proj_b.weight", rows=rows_h)
        a = r.get(prefix + "in_proj_a.weight", rows=rows_h)
        a_log = r.get(prefix + "A_log")[rows_h]
        dt_bias = r.get(prefix + "dt_bias")[rows_h]
        norm_w = r.get(prefix + "norm.weight")
        o = r.get(prefix + "out_proj.weight", cols=rows_v)
    qkv = _gather_qkv(qkv, rank, key_rows, value_rows, key_dim, 2 * key_dim)
    conv = _gather_qkv(conv, rank, key_rows, value_rows, key_dim, 2 * key_dim)
    return {
        "qkvz_w": torch.cat([qkv, z]).to(device, BF16).contiguous(),
        "b_w": b.to(device, BF16).contiguous(),
        "a_w": a.to(device, BF16).contiguous(),
        "a_log_dt": torch.cat([a_log.float(), dt_bias.float()]).to(device).contiguous(),
        "conv_w": conv.to(device, BF16).contiguous(),
        "norm_w": norm_w.to(device, BF16).contiguous(),
        "o_w": o.to(device, BF16).contiguous(),
    }


def load_moe_bf16(layer, rank, device):
    """MoE slices of rank `rank` (intermediate-parallel: its 256 of each expert's 512 rows):
    w13 [256, 512, 2048] = per expert its 256 gate rows then its 256 up rows; w2 [256, 2048, 256] =
    down_proj's columns of those rows; shared_w13 [512, 2048], shared_w2 [2048, 256] likewise for the
    shared expert; gate_w [257, 2048] = the router rows then the shared-expert gate row. The
    checkpoint stores the experts packed: gate_up_proj [256, 1024, 2048] (gate rows first) and
    down_proj [256, 2048, 512]."""
    prefix = _layer_prefix(layer) + "mlp."
    rows = slice(rank * RINTER, (rank + 1) * RINTER)
    up_rows = slice(MOE_INTER + rank * RINTER, MOE_INTER + (rank + 1) * RINTER)
    with _Reader() as r:
        gate = r.get_slice(prefix + "experts.gate_up_proj", (slice(None), rows))
        up = r.get_slice(prefix + "experts.gate_up_proj", (slice(None), up_rows))
        down = r.get_slice(prefix + "experts.down_proj", (slice(None), slice(None), rows))
        shared_gate = r.get(prefix + "shared_expert.gate_proj.weight", rows=rows)
        shared_up = r.get(prefix + "shared_expert.up_proj.weight", rows=rows)
        shared_down = r.get(prefix + "shared_expert.down_proj.weight", cols=rows)
        router = r.get(prefix + "gate.weight")
        shared_router = r.get(prefix + "shared_expert_gate.weight")
    return {
        "gate_w": torch.cat([router, shared_router]).to(device, BF16).contiguous(),
        "w13": torch.cat([gate, up], 1).to(device, BF16).contiguous(),
        "w2": down.to(device, BF16).contiguous(),
        "shared_w13": torch.cat([shared_gate, shared_up]).to(device, BF16).contiguous(),
        "shared_w2": shared_down.to(device, BF16).contiguous(),
    }


def load_mtp_bf16(rank, device):
    """The MTP block (mtp.*) in SGLang's TP=2 layout for rank `rank` (the layout SGLang's
    Qwen3_5 MTP draft model holds): fc [2048, 4096] and the three norms replicated; the decoder
    layer as load_attention_bf16 / load_moe_bf16 of a target full-attention layer (the checkpoint
    stores the MTP experts one by one: experts.{e}.gate_proj / up_proj [512, 2048], down_proj
    [2048, 512]); input / post-attention norms."""
    prefix = "mtp.layers.0."
    q_rows, kv_rows, o_cols = 4096, 256, 2048
    rows = slice(rank * RINTER, (rank + 1) * RINTER)
    out = {}
    with _Reader() as r:
        out["fc"] = r.get("mtp.fc.weight").to(device, BF16).contiguous()
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            out[name] = r.get(f"mtp.{name}.weight").to(device, BF16).contiguous()
        out["input_norm"] = r.get(prefix + "input_layernorm.weight").to(device, BF16).contiguous()
        out["post_norm"] = (
            r.get(prefix + "post_attention_layernorm.weight").to(device, BF16).contiguous()
        )
        a = prefix + "self_attn."
        q = r.get(a + "q_proj.weight", rows=slice(rank * q_rows, (rank + 1) * q_rows))
        k = r.get(a + "k_proj.weight", rows=slice(rank * kv_rows, (rank + 1) * kv_rows))
        v = r.get(a + "v_proj.weight", rows=slice(rank * kv_rows, (rank + 1) * kv_rows))
        out["qkv_w"] = torch.cat([q, k, v]).to(device, BF16).contiguous()
        out["o_w"] = (
            r.get(a + "o_proj.weight", cols=slice(rank * o_cols, (rank + 1) * o_cols))
            .to(device, BF16)
            .contiguous()
        )
        out["qn"] = r.get(a + "q_norm.weight").to(device, BF16).contiguous()
        out["kn"] = r.get(a + "k_norm.weight").to(device, BF16).contiguous()
        m = prefix + "mlp."
        out["gate_w"] = (
            torch.cat([r.get(m + "gate.weight"), r.get(m + "shared_expert_gate.weight")])
            .to(device, BF16)
            .contiguous()
        )
        w13 = torch.empty(N_EXPERTS, 2 * RINTER, 2048, dtype=BF16, device=device)
        w2 = torch.empty(N_EXPERTS, 2048, RINTER, dtype=BF16, device=device)
        for e in range(N_EXPERTS):
            x = f"{m}experts.{e}."
            w13[e, :RINTER] = r.get(x + "gate_proj.weight", rows=rows).to(device, BF16)
            w13[e, RINTER:] = r.get(x + "up_proj.weight", rows=rows).to(device, BF16)
            w2[e] = r.get(x + "down_proj.weight", cols=rows).to(device, BF16)
        out["w13"], out["w2"] = w13, w2
        out["shared_w13"] = (
            torch.cat(
                [
                    r.get(m + "shared_expert.gate_proj.weight", rows=rows),
                    r.get(m + "shared_expert.up_proj.weight", rows=rows),
                ]
            )
            .to(device, BF16)
            .contiguous()
        )
        out["shared_w2"] = (
            r.get(m + "shared_expert.down_proj.weight", cols=rows).to(device, BF16).contiguous()
        )
    return out
