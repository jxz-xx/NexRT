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

"""Test fixture: SGLang-shaped views of the BF16 engine's tensors and SGLang-layout pools, so the
SGLang-pool decode (sgl_engine.py) runs without an SGLang server."""

import torch

from nexrt.models.qwen3_5_35b_a3b.config import LAYER_IS_LINEAR, LAYERS
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import EMBED_ROWS, SglLayer, SglModel
from nexrt.models.qwen3_5_35b_a3b.weights import load_layer_norms


def sglang_views(eng, rank, dev, gen, rows, reqs, slots, stride, scatter=True):
    """SGLang's tensors as views of the BF16 engine `eng` (separate in_proj_qkv / in_proj_z, router /
    shared-expert gate, bf16 norm weights, the rank's embedding shard), KV pools of `rows` rows per
    full-attention layer, `slots` mamba slots and a req_to_token [reqs, stride]. With `scatter`, the
    requests' positions sit on a random permutation of rows 1 .. rows - 1 (`gen`, the same on both
    ranks), disjoint across requests; else request r holds rows 1 + r * stride, ... in order.
    Row 0 and slot 0 stay unused, as in SGLang. Returns (model, conv pool, temporal pool)."""
    bf = torch.bfloat16
    n_lin = sum(1 for L in LAYERS if LAYER_IS_LINEAR[L])
    conv = torch.zeros(n_lin, slots, 4096, 3, dtype=bf, device=dev)
    temporal = torch.zeros(n_lin, slots, 16, 128, 128, dtype=torch.float32, device=dev)
    layers, li = {}, 0
    for L in LAYERS:
        iln, pln = load_layer_norms(L, dev)
        k = eng.moe[L].k
        common = dict(
            input_norm=iln.contiguous(),
            post_norm=pln.contiguous(),
            router_w=k["gate_w"][:256],
            shared_gate_w=k["gate_w"][256:257],
            w13=k["w13"],
            w2=k["w2"],
            shared_w13=k["shared_w13"],
            shared_w2=k["shared_w2"],
        )
        if LAYER_IS_LINEAR[L]:
            w = eng.gdn[L].w
            layers[L] = SglLayer(
                linear=True,
                qkv_w=w["qkvz_w"][:4096],
                z_w=w["qkvz_w"][4096:],
                b_w=w["b_w"],
                a_w=w["a_w"],
                a_log=w["a_log_dt"][:16],
                dt_bias=w["a_log_dt"][16:].to(bf).contiguous(),  # bf16 in the checkpoint: exact
                conv_w=w["conv_w"].view(4096, 1, 4),
                gdn_norm=w["norm_w"],
                gdn_o_w=w["o_w"],
                conv_state=conv[li],
                temporal=temporal[li],
                **common,
            )
            li += 1
        else:
            w = eng.attn[L].w
            layers[L] = SglLayer(
                linear=False,
                qkv_proj=w["qkv_w"],
                q_norm=w["qn"],
                k_norm=w["kn"],
                attn_o_w=w["o_w"],
                k_buffer=torch.zeros(rows, 1, 256, dtype=bf, device=dev),
                v_buffer=torch.zeros(rows, 1, 256, dtype=bf, device=dev),
                **common,
            )
    if reqs * stride > rows - 1:
        raise ValueError(f"{reqs} x {stride} positions do not fit {rows - 1} rows")
    if scatter:
        perm = torch.randperm(rows - 1, generator=gen)[: reqs * stride].add_(1).to(torch.int32)
    else:
        perm = torch.arange(1, reqs * stride + 1, dtype=torch.int32)
    rt = perm.view(reqs, stride).to(dev).contiguous()
    return (
        SglModel(
            embed_shard=eng.embed_w[rank * EMBED_ROWS : (rank + 1) * EMBED_ROWS],
            final_norm=eng.head.norm_w,
            lm_head_shard=eng.head.W_raw,
            layers=layers,
            req_to_token=rt,
        ),
        conv,
        temporal,
    )
