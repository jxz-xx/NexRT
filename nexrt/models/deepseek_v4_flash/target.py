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

"""Complete M8 target forward on TP8: embedding through greedy verification.

Construct collectively after SGLang prefill, import matching prefix state, then
capture __call__ in one CUDA graph. No draft generation, accepted-cache commit,
or serving loop is performed. Graph buffers belong to one stream/request owner.
"""

import torch
import torch.distributed as dist
from .block import BlockM8
from .cp_inbox import CpInbox
from .m8_io import EmbeddingM8, GreedyVerifyM8, HeadM8, load_global_weights
from .validation import require_current_device, require_tensor


class TargetM8:
    def __init__(
        self,
        checkpoint,
        device,
        *,
        start_pos,
        max_position,
        process_group=None,
        indexer_topk="flashinfer",
        rows=8,
        cache_blocks=None,
    ):
        self.rows = rows
        self.device = torch.device(device)
        require_current_device(self.device)
        if not dist.is_initialized() or dist.get_world_size(process_group) != 8:
            raise ValueError("TargetM8 requires an initialized TP8 process group")
        rank = dist.get_rank(process_group)
        # H200 uses CP8 at 256K for these single-request graphs. Choose once from the
        # initial prefix, never from a host read of the advancing graph position.
        self.indexer_cp = (
            CpInbox(self.device, process_group)
            if rows in (4, 6, 8) and start_pos >= 262144 else None
        )
        weights = load_global_weights(checkpoint, self.device, rank)
        self.embedding = EmbeddingM8(weights["embed.weight"], rows=rows, shards=weights["embedding_shards"])
        self.head = HeadM8(weights, process_group, rows=rows)
        self.blocks = [
            BlockM8(
                checkpoint,
                layer,
                rank,
                self.device,
                start_pos=start_pos,
                max_position=max_position,
                process_group=process_group,
                indexer_topk=indexer_topk,
                rows=rows,
                indexer_cp=self.indexer_cp,
                cache_owner=None if cache_blocks is None else cache_blocks[layer],
            )
            for layer in range(43)
        ]
        # Each MoE TP exchange warms L2 with the next layer's first weights.
        for block, following in zip(self.blocks, self.blocks[1:]):
            block.moe.warm = following.attention_warm()
        statuses = [
            s
            for block in self.blocks
            for s in (
                block.moe.status,
                block.moe.tp_exchange.status,
                block.attention.inbox.status,
            )
        ]
        if self.indexer_cp is not None:
            statuses.append(self.indexer_cp.status)
        self.sampler = GreedyVerifyM8(
            self.device,
            statuses,
            synchronize_status=True,
            process_group=process_group,
            rows=rows,
        )
        self.status = self.embedding.status
        self.logits = self.head.logits
        self.residual = None
        self.prefix_loaded = False

    def import_prefix(self, states, position):
        """Copy SGLang-exported ring/compressor/cache state before capture/replay.

        states is a mapping from layer IDs to the `attention` state dictionaries
        produced by tools/sglang_capture.py. Conversion/import is outside timing.
        """
        require_current_device(self.device)
        if self.indexer_cp is not None and self.indexer_cp.status.item():
            raise RuntimeError(
                "indexer CP mailbox failed; collectively rebuild TargetM8 before reuse"
            )
        if set(states) != set(range(43)):
            raise ValueError("prefix state must contain all 43 target layers")
        expected = {"ring", "cache"}
        for layer, block in enumerate(self.blocks):
            attn = block.attention
            names = expected | ({"past_u", "past_g"} if attn.ratio else set())
            if attn.ratio == 4:
                names |= {"past_iu", "past_ig", "icache", "ik_payload", "ik_scale"}
            if set(states[layer]) != names:
                raise ValueError(f"L{layer} prefix fields mismatch")
            for name in names:
                value, destination = states[layer][name], getattr(attn, name)
                if (
                    tuple(value.shape) != tuple(destination.shape)
                    or value.dtype != destination.dtype
                ):
                    raise ValueError(f"L{layer} {name} prefix shape/dtype mismatch")
            if (
                not isinstance(position, int)
                or not 0 <= position <= attn.max_position - self.rows
            ):
                raise ValueError("prefix position is outside target capacity")
        for layer, block in enumerate(self.blocks):
            for name, value in states[layer].items():
                getattr(block.attention, name).copy_(value)
            block.attention.set_position(position)
        self.prefix_loaded = True

    def __call__(self, token_ids):
        require_current_device(self.device)
        if not self.prefix_loaded:
            raise RuntimeError("import the SGLang prefix before target verification")
        require_tensor(token_ids, (8,), torch.int64, self.device, "M8 target token IDs")
        residual = self.embedding(token_ids)
        for block in self.blocks:
            residual = block(residual, token_ids)
        self.residual = residual
        logits = self.head(residual)
        self.sampler(logits, token_ids, self.status)
        return logits
