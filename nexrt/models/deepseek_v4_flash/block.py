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

"""One TP8 target transformer block; CUDA graph capture follows warm-up."""

from .attention import AttentionM8, load_weights
from .m8_hc import HCM8
from .m8_moe import MoEM8


class BlockM8:
    def __init__(
        self,
        checkpoint,
        layer,
        rank,
        device,
        *,
        start_pos=128,
        max_position=2048,
        process_group=None,
        indexer_topk="flashinfer",
        rows=8,
        indexer_cp=None,
        cache_owner=None,
    ):
        common = checkpoint.common(
            layer,
            device,
            (
                "hc_attn_fn",
                "hc_attn_scale",
                "hc_attn_base",
                "attn_norm.weight",
                "hc_ffn_fn",
                "hc_ffn_scale",
                "hc_ffn_base",
                "ffn_norm.weight",
                "ffn.gate.weight",
                "ffn.gate.bias",
                "ffn.gate.tid2eid",
            ),
        )

        def hc(name):
            return HCM8(
                *(
                    common[k]
                    for k in (
                        f"hc_{name}_fn",
                        f"hc_{name}_scale",
                        f"hc_{name}_base",
                        f"{name}_norm.weight",
                    )
                ),
                standalone_norm=layer >= 43,
                rows=rows,
            )

        self.attn_hc = hc("attn")
        self.ffn_hc = hc("ffn")
        self.attn_hc.pack_projection()
        self.ffn_hc.pack_projection()
        self.attention = AttentionM8(
            load_weights(checkpoint, layer, rank, device),
            layer,
            start_pos=start_pos,
            max_position=max_position,
            local_only=False,
            process_group=process_group,
            indexer_topk=indexer_topk,
            rows=rows,
            cache_owner=cache_owner,
            cp=indexer_cp,
            cp_size=8 if indexer_cp is not None else 1,
        )
        self.moe = MoEM8(
            checkpoint.moe(layer, rank, device), common, layer, process_group, rows=rows
        )
        # The attention TP exchange warms L2 with what the FFN side reads
        # first: the FFN mHC reduce's weights and the router gate.
        self.attention.warm = (
            self.ffn_hc.project_weight,
            self.ffn_hc.scale,
            self.ffn_hc.base,
            self.ffn_hc.norm,
            self.moe.gate_weight,
        )

    def attention_warm(self):
        """What this block's attention side reads first (its mHC reduce's
        weights): warmed by the previous MoE exchange."""
        return (
            self.attn_hc.project_weight,
            self.attn_hc.scale,
            self.attn_hc.base,
            self.attn_hc.norm,
        )

    def __call__(self, residual, token_ids):
        x = self.attn_hc.reduce(
            residual,
            quantized=(self.attention.xq, self.attention.xs),
            defer_join=True,  # joined by the attention TP exchange (brief v45)
        )
        # The attention TP exchange applies the attention mHC post (the
        # arithmetic of attn_hc.expand, fused like the MoE exchange's).
        residual = self.attention(x, quantized=True, post=(residual, self.attn_hc))
        return self.moe.forward_hc(residual, token_ids, self.ffn_hc)
