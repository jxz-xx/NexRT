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

"""Layer-major batched block with shared dense/expert work and isolated KV owners."""
from .attention import load_weights
from .batch2_attention import AttentionBS2
from .block import BlockM8
from .m8_hc import HCM8
from .m8_moe import MoEM8


class BlockBS2(BlockM8):
    def __init__(self, checkpoint, layer, rank, device, *, verify_rows,
                 start_positions, max_position, process_group=None, cp=None, cache_owners=None):
        rows = verify_rows * len(start_positions)
        common = checkpoint.common(layer, device, (
            'hc_attn_fn', 'hc_attn_scale', 'hc_attn_base', 'attn_norm.weight',
            'hc_ffn_fn', 'hc_ffn_scale', 'hc_ffn_base', 'ffn_norm.weight',
            'ffn.gate.weight', 'ffn.gate.bias', 'ffn.gate.tid2eid'))
        def hc(name):
            return HCM8(*(common[k] for k in (
                f'hc_{name}_fn', f'hc_{name}_scale', f'hc_{name}_base', f'{name}_norm.weight')),
                standalone_norm=layer >= 43, rows=rows)
        self.attn_hc, self.ffn_hc = hc('attn'), hc('ffn')
        self.attn_hc.pack_projection()
        self.ffn_hc.pack_projection()
        self.attention = AttentionBS2(load_weights(checkpoint, layer, rank, device), layer,
            verify_rows=verify_rows, start_positions=start_positions,
            max_position=max_position, local_only=False, process_group=process_group, cp=cp,
            cache_owners=cache_owners)
        self.attention.inbox.bind_attention_hc(self.attn_hc)
        if rows in (8, 12, 16, 18, 24):
            self.attention.inbox.enable_published()
            self.attention.wob.bind_publish(self.attention.inbox)
        self.moe = MoEM8(checkpoint.moe(layer, rank, device), common, layer, process_group, rows=rows)
        self.attention.warm = (self.ffn_hc.project_weight, self.ffn_hc.scale, self.ffn_hc.base,
                               self.ffn_hc.norm, self.moe.gate_weight)
