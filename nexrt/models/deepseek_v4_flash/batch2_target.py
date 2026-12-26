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

"""One TP8 target graph for two independent DSpark M4/M6 sequences."""
from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .batch2_block import BlockBS2
from .batch2_io import GreedyVerifyBS2
from .cp_inbox import CpInbox
from .m8_io import EmbeddingM8, HeadM8, load_global_weights
from .validation import require_current_device, require_tensor


class TargetBS2:
    def __init__(self, checkpoint, device, *, verify_rows, start_positions,
                 max_position, process_group=None, cache_blocks=None):
        self.batch_size = len(start_positions)
        if (verify_rows not in (4, 6) and not (self.batch_size == 2 and verify_rows == 8)) or self.batch_size not in (2, 3, 4):
            raise ValueError('batched target requires M4/M6 (or BS2 M8) and 2–4 positions')
        self.verify_rows, self.rows = verify_rows, self.batch_size * verify_rows
        self.storage_rows = storage_rows(self.rows)
        self.device = torch.device(device)
        require_current_device(self.device)
        if not dist.is_initialized() or dist.get_world_size(process_group) != 8:
            raise ValueError('BS2 target requires TP8')
        rank = dist.get_rank(process_group)
        # The request-indexed native stage must use the same CP width. Select
        # CP8 for all requests if one prefix requires it; private mailboxes prevent
        # equal layer epochs from aliasing different requests.
        cp_threshold = 131072 if self.batch_size == 4 and verify_rows == 6 else 262144
        use_cp = max(start_positions) >= cp_threshold
        self.indexer_cp = tuple(CpInbox(self.device, process_group) if use_cp else None for _ in range(self.batch_size))
        weights = load_global_weights(checkpoint, self.device, rank)
        self.embedding = EmbeddingM8(weights['embed.weight'], rows=self.rows, shards=weights['embedding_shards'])
        self.head = HeadM8(weights, process_group, rows=self.rows)
        self.blocks = [BlockBS2(checkpoint, layer, rank, self.device, verify_rows=verify_rows,
            start_positions=start_positions, max_position=max_position,
            process_group=process_group, cp=self.indexer_cp,
            cache_owners=None if cache_blocks is None else cache_blocks[layer]) for layer in range(43)]
        self.hca_plan = None
        self.hca_plan_owner = None
        if self.batch_size == 4 and verify_rows == 6 and max_position >= 262144:
            layers = [b.attention for b in self.blocks if b.attention.ratio == 128]
            self.hca_plan_owner = layers[0]
            self.hca_plan = torch.empty(layers[0].lib.AttentionHcaPlanBytes(),
                                        device=self.device, dtype=torch.uint8)
            for attention in layers:
                for request in attention.args:
                    request.hca_plan = self.hca_plan.data_ptr()
        for block, following in zip(self.blocks, self.blocks[1:]):
            block.moe.warm = following.attention_warm()
        statuses = [s for block in self.blocks for s in
                    (block.moe.status, block.moe.tp_exchange.status, block.attention.inbox.status)]
        statuses += [cp.status for cp in self.indexer_cp if cp is not None]
        self.sampler = GreedyVerifyBS2(self.device, statuses, process_group=process_group, rows=verify_rows, batch_size=self.batch_size)
        self.status, self.logits = self.embedding.status, self.head.logits
        self.residual, self.prefix_loaded = None, False

    def import_prefix(self, states, positions):
        require_current_device(self.device)
        if len(states) != self.batch_size or len(positions) != self.batch_size:
            raise ValueError('two independent SGLang prefixes required')
        for cp in self.indexer_cp:
            if cp is not None and cp.status.item():
                raise RuntimeError('rebuild BS2 after a CP mailbox failure')
        for request in range(self.batch_size):
            if set(states[request]) != set(range(43)):
                raise ValueError('prefix must contain all43 layers')
            for layer, block in enumerate(self.blocks):
                attn = block.attention.owners[request]
                names = {'ring', 'cache'} | ({'past_u', 'past_g'} if attn.ratio else set())
                if attn.ratio == 4:
                    names |= {'past_iu', 'past_ig', 'icache', 'ik_payload', 'ik_scale'}
                if set(states[request][layer]) != names:
                    raise ValueError(f'request{request} L{layer} fields mismatch')
                for name in names:
                    value, dest = states[request][layer][name], getattr(attn, name)
                    if value.shape != dest.shape or value.dtype != dest.dtype:
                        raise ValueError(f'request{request} L{layer} {name} shape/dtype mismatch')
                if type(positions[request]) is not int or not 0 <= positions[request] <= attn.max_position-self.verify_rows:
                    raise ValueError('prefix position exceeds capacity')
        for request in range(self.batch_size):
            for layer, block in enumerate(self.blocks):
                attn = block.attention.owners[request]
                for name, value in states[request][layer].items():
                    getattr(attn, name).copy_(value)
                attn.set_position(positions[request])
        self.prefix_loaded = True

    def __call__(self, token_ids):
        require_current_device(self.device)
        if not self.prefix_loaded:
            raise RuntimeError('import all SGLang prefixes before verify')
        require_tensor(token_ids, (self.storage_rows,), torch.int64, self.device, 'verify ids')
        if self.hca_plan_owner is not None:
            self.hca_plan_owner.stage(9)
        residual = self.embedding(token_ids)
        for block in self.blocks:
            residual = block(residual, token_ids)
        self.residual = residual
        self.head(residual)
        self.sampler(self.logits, token_ids, self.status)
        return self.logits
