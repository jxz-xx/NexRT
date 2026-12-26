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

"""Open live SGLang allocation handles once in a second CUDA process on the same GPU."""

import ctypes as ct
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch


class Handle(ct.Structure):
    _fields_ = [("data", ct.c_ubyte * 64)]


# Module-wide IPC mapping cache keyed by (device_index, owner_pid, hex_handle) so
# tensors sub-allocated from the same PyTorch CUDACachingAllocator segment across
# weights, globals, non-routed parameters, and KV pools never trigger CUDA_ERROR_ALREADY_MAPPED (208).
_IPC_BASE_CACHE: dict[tuple[int, int, str], int] = {}


def _open_ipc_tensor(v: dict, device: torch.device, driver=None) -> torch.Tensor:
    if driver is None:
        driver = ct.CDLL("libcuda.so.1")
    open_handle = driver.cuIpcOpenMemHandle_v2
    open_handle.argtypes = (ct.POINTER(ct.c_uint64), Handle, ct.c_uint)
    os.kill(v["pid"], 0)
    assert v["ptr"] == v["base"] + v["offset"]
    cache_key = (int(device.index), int(v["pid"]), v["handle"])
    if cache_key not in _IPC_BASE_CACHE:
        base = ct.c_uint64()
        rc = open_handle(
            ct.byref(base), Handle.from_buffer_copy(bytes.fromhex(v["handle"])), 1
        )
        assert rc == 0, ("cuIpcOpenMemHandle_v2 failed", rc, device, v["shape"])
        _IPC_BASE_CACHE[cache_key] = base.value
    ptr = _IPC_BASE_CACHE[cache_key] + v["offset"]
    ordinal = ct.c_int(-1)
    assert driver.cuPointerGetAttribute(ct.byref(ordinal), 9, ct.c_uint64(ptr)) == 0
    assert ordinal.value == device.index, (ordinal.value, device, v["shape"])
    storage = torch._C._construct_storage_from_data_pointer(ptr, device, v["nbytes"])
    t = torch.empty(0, device=device, dtype=getattr(torch, v["dtype"].split(".")[-1]))
    t.set_(storage, 0, v["shape"], v["stride"])
    assert t.data_ptr() == ptr
    return t


def _open_ipc_ptr(v: dict, target_ordinal: int, driver) -> int:
    open_handle = driver.cuIpcOpenMemHandle_v2
    open_handle.argtypes = (ct.POINTER(ct.c_uint64), Handle, ct.c_uint)
    os.kill(v["pid"], 0)
    assert v["ptr"] == v["base"] + v["offset"]
    # Peer pointers (e.g. embedding shards on peer GPUs) map into the current device's VA space.
    current_dev = torch.cuda.current_device()
    cache_key = (int(current_dev), int(v["pid"]), v["handle"])
    if cache_key not in _IPC_BASE_CACHE:
        base = ct.c_uint64()
        rc = open_handle(
            ct.byref(base), Handle.from_buffer_copy(bytes.fromhex(v["handle"])), 1
        )
        assert rc == 0, ("open peer IPC", rc, target_ordinal, v["shape"])
        _IPC_BASE_CACHE[cache_key] = base.value
    return _IPC_BASE_CACHE[cache_key] + v["offset"]


def import_layers(rank, device, indices=range(46)):
    driver = ct.CDLL("libcuda.so.1")
    layers, receipt = {}, []
    for idx in indices:
        path = Path(os.environ["NEXRT_IPC_DIR"]) / f"r{rank}-l{idx}.json"
        data = json.loads(path.read_text())
        layer = SimpleNamespace(_dsv4_mxfp4_backend="humming", humming_metas={})
        for stem in ("w13", "w2"):
            s = data[stem + "_schema"]
            assert (s["a"], s["b"], s["c"]) == ("bfloat16", "float4e2m1", "bfloat16"), s
            # K is stored in 16-row tiles in the weight and in groups in its scales.
            ntiles = data[stem + "_weight"]["shape"][1]
            ngroups = data[stem + "_weight_scale"]["shape"][1]
            group_size, remainder = divmod(ntiles * 16, ngroups)
            assert remainder == 0 and s.get("group_size", group_size) == group_size == 32
            layer.humming_metas[stem] = SimpleNamespace(
                a_dtype=s["a"],
                b_dtype=s["b"],
                c_dtype=s["c"],
                weight_scale_group_size=group_size,
                use_raw_weight=s["raw"],
                use_flat_weight=s["flat"],
                use_packed_k_layout=s["packed_k"],
                use_fused_e8m0_scale=s["fused"],
                should_apply_bs_on_c=s["scale_on_c"],
            )
            for suffix in ("weight", "weight_scale"):
                field = stem + "_" + suffix
                v = data[field]
                t = _open_ipc_tensor(v, device, driver)
                setattr(layer, field, t)
                receipt.append((idx, field, v["nbytes"]))
        layers[idx] = layer
    return layers, receipt


def import_globals(rank, device):
    root = Path(os.environ["NEXRT_IPC_DIR"])
    metas = [json.loads((root / f"r{i}-global.json").read_text()) for i in range(8)]
    driver = ct.CDLL("libcuda.so.1")

    globals = {}
    for k, v in metas[rank].items():
        if k.endswith("weight_scale_inv") or k.endswith("weight_scale"):
            continue
        t = _open_ipc_tensor(v, device, driver)
        assert t.is_contiguous(), (k, v["shape"], v["stride"])
        if "markov_w2" in k and t.shape[0] == 129280:
            t = t.narrow(0, rank * 16160, 16160)
        globals[k] = t
    peers = []
    for i, meta in enumerate(metas):
        v = meta["embed.weight"]
        assert v["shape"] == [16160, 4096] and (
            i == rank or torch.cuda.can_device_access_peer(rank, i)
        )
        peers.append(_open_ipc_ptr(v, i, driver))
    return globals, torch.tensor(peers, dtype=torch.int64, device=device)


def import_nonrouted(rank, device, ipc_dir=None):
    """Open live SGLang non-routed layer and global parameters zero-copy via CUDA IPC."""
    root = Path(os.environ["NEXRT_IPC_DIR"] if ipc_dir is None else ipc_dir)
    path = root / f"r{rank}-nonrouted.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    driver = ct.CDLL("libcuda.so.1")

    entries = {}
    total_bytes = 0
    for k, v in data["entries"].items():
        t = _open_ipc_tensor(v, device, driver)
        assert t.is_contiguous(), (k, v["shape"], v["stride"])
        entries[k] = (t, v.get("sharded"))
        total_bytes += int(v["nbytes"])

    moe_shared = {}
    for idx_str, fields in data.get("moe_shared", {}).items():
        idx = int(idx_str)
        prefix = f"layers.{idx}." if idx < 43 else f"mtp.{idx - 43}."
        moe_shared[idx] = {
            "shared_w13": _open_ipc_tensor(fields["shared_w13"], device, driver),
            "shared_w13_s": _open_ipc_tensor(fields["shared_w13_s"], device, driver),
            "shared_w2": entries[prefix + "ffn.shared_experts.w2.weight"][0],
            "shared_w2_s": entries[prefix + "ffn.shared_experts.w2.scale"][0],
        }

    return {
        "entries": entries,
        "moe_shared": moe_shared,
        "total_bytes": total_bytes,
        "entry_count": len(entries),
        "meta_blob_nbytes": int(data.get("meta_blob_nbytes", 0)),
        "woa_bank_nbytes": int(data.get("woa_bank_nbytes", 0)),
    }


def import_kvpool(rank, device, ipc_dir=None):
    """Open live SGLang V4 paged KV, compressor, and draft-ring pools via CUDA IPC."""
    root = Path(os.environ["NEXRT_IPC_DIR"] if ipc_dir is None else ipc_dir)
    data = json.loads((root / f"r{rank}-kvpool.json").read_text())
    driver = ct.CDLL("libcuda.so.1")

    def maybe_tensor(v):
        return None if v is None else _open_ipc_tensor(v, device, driver)

    target_layers = []
    for entry in data["target_layers"]:
        acs = entry.get("attn_cs")
        ics = entry.get("idx_cs")
        target_layers.append(
            {
                "ratio": int(entry["ratio"]),
                "swa_buf": _open_ipc_tensor(entry["swa_buf"], device, driver),
                "swa_page_size": int(entry["swa_page_size"]),
                "extra_buf": maybe_tensor(entry.get("extra_buf")),
                "extra_page_size": int(entry.get("extra_page_size", 0)),
                "index_buf": maybe_tensor(entry.get("index_buf")),
                "index_page_size": int(entry.get("index_page_size", 0)),
                "attn_cs": (
                    None
                    if acs is None
                    else {
                        "buf": _open_ipc_tensor(acs["buf"], device, driver),
                        "rows": int(acs["rows"]),
                        "bf16": int(acs["bf16"]),
                        "req_scoped": int(acs["req_scoped"]),
                        "ring_size": int(acs["ring_size"]),
                        "swa_page_size": int(acs["swa_page_size"]),
                    }
                ),
                "idx_cs": (
                    None
                    if ics is None
                    else {
                        "buf": _open_ipc_tensor(ics["buf"], device, driver),
                        "rows": int(ics["rows"]),
                        "bf16": int(ics["bf16"]),
                        "req_scoped": int(ics["req_scoped"]),
                        "ring_size": int(ics["ring_size"]),
                        "swa_page_size": int(ics["swa_page_size"]),
                    }
                ),
            }
        )

    draft_stages = [
        {
            "swa_buf": _open_ipc_tensor(stg["swa_buf"], device, driver),
            "swa_page_size": int(stg["swa_page_size"]),
        }
        for stg in data["draft_stages"]
    ]
    return {
        "req_to_token": _open_ipc_tensor(data["req_to_token"], device, driver),
        "full_to_swa": maybe_tensor(data.get("full_to_swa")),
        "target_layers": target_layers,
        "draft_stages": draft_stages,
        "draft_req_to_token": maybe_tensor(data.get("draft_req_to_token")),
        "draft_full_to_swa": maybe_tensor(data.get("draft_full_to_swa")),
        "draft_swa_req_ring_size": int(data.get("draft_swa_req_ring_size", 0) or 0),
        "handoff_full_loc": maybe_tensor(data.get("handoff_full_loc")),
        "handoff_target_swa_tail": maybe_tensor(data.get("handoff_target_swa_tail")),
        "handoff_draft_swa_tail": maybe_tensor(data.get("handoff_draft_swa_tail")),
    }


def live_checkpoint(device, *, use_nonrouted_ipc=None):
    from nexrt.models.deepseek_v4_flash.weights import Checkpoint

    layers, _ = import_layers(device.index, device)
    params, peers = import_globals(device.index, device)
    if use_nonrouted_ipc is None:
        use_nonrouted_ipc = os.environ.get("NEXRT_DISABLE_NONROUTED_IPC") != "1"
    nonrouted = (
        import_nonrouted(device.index, device) if use_nonrouted_ipc else None
    )
    return Checkpoint(
        humming_experts=layers,
        shared_globals=params,
        embedding_shards=peers,
        shared_nonrouted=nonrouted,
    )
