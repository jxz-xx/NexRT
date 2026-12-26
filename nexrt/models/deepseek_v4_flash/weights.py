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

"""Read only the requested TP slice; retain packed routed FP4 and optional IPC non-routed weights."""

import json
from contextlib import ExitStack
from pathlib import Path

from . import config as C
import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(
        self,
        path=None,
        *,
        humming_experts,
        shared_globals,
        embedding_shards,
        shared_nonrouted=None,
    ):
        if humming_experts is None or len(humming_experts) != 46:
            raise ValueError("provide all 43 target and 3 draft post-load Humming layers")
        required = {
            "embed.weight",
            "head.weight",
            "mtp.0.main_proj.weight",
            "mtp.2.markov_head.markov_w1.weight",
            "mtp.2.markov_head.markov_w2.weight",
        }
        if not required.issubset(shared_globals) or embedding_shards is None:
            raise ValueError("provide TP-local SGLang globals and eight peer embedding addresses")
        self.humming_experts = humming_experts
        self.shared_globals = shared_globals or {}
        self.embedding_shards = embedding_shards
        if shared_nonrouted is None:
            self.nonrouted_entries = {}
            self.nonrouted_moe = {}
        elif "entries" in shared_nonrouted:
            self.nonrouted_entries = dict(shared_nonrouted["entries"])
            self.nonrouted_moe = dict(shared_nonrouted.get("moe_shared", {}))
        else:
            self.nonrouted_entries = {
                k: v if isinstance(v, tuple) else (v, None)
                for k, v in shared_nonrouted.items()
            }
            self.nonrouted_moe = {}
        self.safetensors_reads = 0
        self.ipc_hits = 0
        self.path = C.CKPT_DIR if path is None else Path(path)
        config = json.loads((self.path / "config.json").read_text())
        expected = {
            "hidden_size": 4096,
            "n_routed_experts": 256,
            "moe_intermediate_size": 2048,
            "num_attention_heads": 64,
            "q_lora_rank": 1024,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "num_hidden_layers": 43,
            "index_topk": 512,
            "routed_scaling_factor": 1.5,
            "expert_dtype": "fp4",
        }
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(
                    f"Expected Flash {key}={value}, checkpoint has {config.get(key)}"
                )
        if config["compress_ratios"][:43] != C.COMPRESS_RATIOS:
            raise ValueError("checkpoint target attention ratios do not match Flash")
        self.index = json.loads(
            (self.path / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.stack, self.handles = ExitStack(), {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def get(self, key, device, rows=None, columns=None):
        device = torch.device(device)
        if key in self.shared_globals:
            value = self.shared_globals[key]
            if value.device != device or not value.is_contiguous() or columns is not None:
                raise ValueError(f"invalid shared TP-local parameter {key}")
            if rows is not None and (
                rows.stop - rows.start != value.size(0)
                or rows.start != device.index * value.size(0)
            ):
                raise ValueError(f"{key} is already TP-sharded")
            self.ipc_hits += 1
            return value
        if key in self.nonrouted_entries:
            value, sharded = self.nonrouted_entries[key]
            if value.device != device or not value.is_contiguous():
                raise ValueError(f"invalid shared non-routed parameter {key}")
            if sharded is None:
                self.ipc_hits += 1
                if rows is None and columns is None:
                    return value
                if value.ndim == 1:
                    if columns is not None:
                        raise ValueError(f"1D parameter {key} does not accept columns slice")
                    return value[rows].contiguous()
                return value[
                    rows if rows is not None else slice(None),
                    columns if columns is not None else slice(None),
                ].contiguous()
            if sharded == "rows":
                if (
                    columns is not None
                    or rows is None
                    or rows.stop - rows.start != value.size(0)
                    or rows.start != device.index * value.size(0)
                ):
                    raise ValueError(f"{key} is already row-TP-sharded")
                self.ipc_hits += 1
                return value
            if sharded == "cols":
                if (
                    rows is not None
                    or columns is None
                    or columns.stop - columns.start != value.size(1)
                    or columns.start != device.index * value.size(1)
                ):
                    raise ValueError(f"{key} is already column-TP-sharded")
                self.ipc_hits += 1
                return value
            raise ValueError(f"unknown sharding mode {sharded!r} for {key}")
        name = self.index[key]
        if name not in self.handles:
            self.handles[name] = self.stack.enter_context(
                safe_open(str(self.path / name), framework="pt")
            )
        f = self.handles[name]
        self.safetensors_reads += 1
        if rows is None and columns is None:
            t = f.get_tensor(key)
        else:
            t = f.get_slice(key)[
                rows if rows is not None else slice(None),
                columns if columns is not None else slice(None),
            ]
        # Scale storage in this checkpoint is raw E8M0 bytes.
        if t.dtype == torch.float8_e8m0fnu:
            t = t.view(torch.uint8)
        if key.endswith("ffn.gate.tid2eid"):
            if t.min().item() < 0 or t.max().item() >= C.N_EXP:
                raise ValueError("checkpoint hash table has out-of-range expert IDs")
            t = t.to(torch.int32)
        return t.to(device).contiguous()

    def common(self, layer, device, keys=None):
        prefix = C.layer_prefix(layer)
        return {
            k[len(prefix) :]: self.get(k, device)
            for k in self.index
            if k.startswith(prefix)
            and ".experts." not in k
            and ".shared_experts." not in k
            and (keys is None or k[len(prefix) :] in keys)
        }

    def moe(self, layer, rank, device):
        device = torch.device(device)
        if not 0 <= rank < C.TP:
            raise ValueError("rank must be in [0,8)")
        out = {"humming_layer": self.humming_experts[layer]}
        if layer in self.nonrouted_moe and rank == device.index:
            shared = self.nonrouted_moe[layer]
            for k in ("shared_w13", "shared_w13_s", "shared_w2", "shared_w2_s"):
                v = shared[k]
                if v.device != device or not v.is_contiguous():
                    raise ValueError(f"invalid shared MoE parameter {k} on layer {layer}")
                out[k] = v
            self.ipc_hits += 4
            return out
        start, stop = rank * C.RINTER, (rank + 1) * C.RINTER
        rs = slice(start, stop)
        prefix = C.layer_prefix(layer) + "ffn.shared_experts."
        out["shared_w13"] = torch.cat(
            [self.get(prefix + p + ".weight", device, rows=rs) for p in ("w1", "w3")]
        )
        out["shared_w13_s"] = torch.cat(
            [
                self.get(
                    prefix + p + ".scale", device, rows=slice(start // 128, stop // 128)
                )
                for p in ("w1", "w3")
            ]
        )
        out["shared_w2"] = self.get(prefix + "w2.weight", device, columns=rs)
        out["shared_w2_s"] = self.get(
            prefix + "w2.scale", device, columns=slice(start // 128, stop // 128)
        )
        return out
