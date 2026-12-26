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

"""H200 TP8 MoE with shared Humming FP4 experts and a fused LL exchange."""

from functools import partial

from . import config as C
from . import cuda_ops as ops
from .cuda_build import storage_rows
import torch
from .expert_mega import ExpertMega
from .humming_experts import bind_humming_expert
from .projection import Projection
from .validation import require_current_device, require_tensor


class MoEM8:
    def __init__(self, shard, common, layer, process_group=None, *, rows=8):
        self.rows = rows
        self.router_control = None
        self.router_live_rows = 6
        self.storage_rows = storage_rows(rows)
        self.max_routed = max(48, rows * 6)
        self.launch = partial(ops.launch, rows=rows)
        self.device = shard["shared_w13"].device
        require_current_device(self.device)
        for name, shape, dtype in (
            ("shared_w13", (512, 4096), torch.float8_e4m3fn),
            ("shared_w13_s", (4, 32), torch.uint8),
            ("shared_w2", (4096, 256), torch.float8_e4m3fn),
            ("shared_w2_s", (32, 2), torch.uint8),
        ):
            require_tensor(shard[name], shape, dtype, self.device, name)
        require_tensor(
            common["ffn.gate.weight"], (256, 4096), torch.bfloat16, self.device, "gate"
        )
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError("Flash port targets SM90")
        if not 0 <= layer < C.N_TRUNK_LAYERS + 3:
            raise ValueError("invalid target/draft layer")
        self.layer, self.common = layer, common
        self.hash_routing = C.is_hash_layer(layer)
        self.bias = common.get("ffn.gate.bias")
        self.hash_table = common.get("ffn.gate.tid2eid")
        if self.hash_routing:
            require_tensor(
                self.hash_table, (C.VOCAB, 6), torch.int32, self.device, "hash table"
            )
            v = self.hash_table.sort(dim=1).values
            if (
                (v[:, 0] < 0).any().item()
                or (v[:, -1] >= C.N_EXP).any().item()
                or (v[:, 1:] == v[:, :-1]).any().item()
            ):
                raise ValueError("invalid/duplicate hash expert IDs")
        else:
            require_tensor(
                self.bias, (C.N_EXP,), torch.float32, self.device, "routing bias"
            )
        self.gate_weight = common["ffn.gate.weight"]
        layer_owner = shard["humming_layer"]
        self.up = bind_humming_expert(layer_owner, "w13", 512, 4096, self.device)
        self.down = bind_humming_expert(layer_owner, "w2", 4096, 256, self.device)
        self.shared_up = Projection(shard["shared_w13"], shard["shared_w13_s"], rows=rows)
        self.shared_down = Projection(shard["shared_w2"], shard["shared_w2_s"], rows=rows)

        def empty(shape, dtype=torch.float32):
            return torch.zeros(shape, device=self.device, dtype=dtype)

        self.logits = empty((self.storage_rows, 256))
        self.scores = empty((self.storage_rows, 256))
        self.indices = empty((self.storage_rows, 6), torch.int32)
        self.route_weights = empty((self.storage_rows, 6))
        self.experts = empty((self.max_routed,), torch.int32)
        self.row_slots = empty((self.max_routed, self.storage_rows), torch.int32)
        self.xq = empty((self.storage_rows, 4096), torch.float8_e4m3fn)
        self.xs = empty((self.storage_rows, 128), torch.uint8)
        self.rxq = empty((self.storage_rows, 4096), torch.float8_e4m3fn)
        self.rxs = empty((self.storage_rows,))
        self.gate_up = empty((self.max_routed, self.storage_rows, 512), torch.bfloat16)
        self.hq = empty((self.max_routed, self.storage_rows, 256), torch.float8_e4m3fn)
        self.hs = empty((self.max_routed * self.storage_rows,))
        self.shared_gate_up = empty((self.storage_rows, 512), torch.bfloat16)
        self.shared_hidden = empty((self.storage_rows, 256), torch.bfloat16)
        self.shq = empty((self.storage_rows, 256), torch.float8_e4m3fn)
        self.shs = empty((self.storage_rows, 8), torch.uint8)
        self.partial = empty((self.storage_rows, 7, 4096))
        self.output = empty((self.storage_rows, 4096), torch.bfloat16)
        self.status = empty((1,), torch.int32)
        self.mega = ExpertMega(self)
        # Weights the next layer reads first (set by the target); the
        # exchange asks them into L2 while it waits on NVLink.
        self.warm = ()
        from .tp_ll_inbox import TpLlInbox

        self.tp_exchange = TpLlInbox(self.device, process_group, rows=rows)

    def route(self, x, token_ids, *, prequantized=False):
        require_tensor(x, (self.storage_rows, 4096), torch.bfloat16, self.device, "MoE input")
        require_tensor(token_ids, (self.storage_rows,), torch.int64, self.device, "token IDs")
        args = (x, self.gate_weight, self.logits, self.status)
        if self.rows in (18, 24):
            self.launch("RouterBatched", (*args, self.router_control), self.router_live_rows)
        else:
            self.launch("Router", args)
        self.launch(
            "MoeHummingFrontAfterRouter",
            (
                x,
                self.logits,
                self.bias,
                self.hash_table,
                token_ids,
                self.indices,
                self.route_weights,
                self.scores,
                self.status,
                self.experts,
                self.row_slots,
                self.mega.plan,
                None if prequantized else self.xq,
                None if prequantized else self.xs,
                self.rxq,
                self.rxs,
            ),
            self.mega.capacity,
            self.hash_routing,
        )

    def project_experts(self, x):
        """Consume the plan and quantized input produced by route, once."""
        require_tensor(x, (self.storage_rows, 4096), torch.bfloat16, self.device, "MoE input")
        self.mega()
        return self.partial

    def forward_hc(self, residual, token_ids, hc):
        if hc.head or residual.data_ptr() == hc.residual_out.data_ptr():
            raise ValueError(
                "MoE mHC requires FFN coefficients and a distinct residual output"
            )
        prequant = hc.fused
        x = hc.reduce(
            residual,
            quantized=(self.xq, self.xs) if prequant else None,
            defer_join=True,
        )  # joined below, before the exchange
        self.route(x, token_ids, prequantized=prequant)
        # Finalize the routed and shared partials in the TP exchange.
        self.project_experts(x)
        exchange = hc.sublayer_exchange(self.tp_exchange)
        return exchange(
            self.partial,
            self.indices,
            self.output,
            self.status,
            residual=residual,
            post=hc.post,
            comb=hc.comb,
            residual_out=hc.residual_out,
            route=self.route_weights,
            warm=self.warm,
        )
