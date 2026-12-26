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

"""Flash M8 SWA/CSA/HCA verification unit, TP8 rank-local CUDA baseline.

Past ring/pending state is read-only. This unit produces eight speculative KV
rows and may overwrite completing compressed-cache rows; callers must retain
the accepted prefix and seed the next invocation's past state. It is not a
serving cache manager. No draft model or acceptance policy is implemented here.
"""

import ctypes as ct
import math
from weakref import WeakValueDictionary
from functools import lru_cache

from . import config as C
from . import cuda_ops as ops
import torch
from .cuda_build import build_library
from .shared_setup import packed_tensor
from .projection import Bf16ProjectionGroup, MixedFront, Projection, ProjectionPair
from .validation import require_current_device, require_tensor


@lru_cache(maxsize=None)
def _key_stream(device):
    # Every attention call rejoins before IndexScore. Share one stream across
    # layers so paired owners do not exhaust the CUDA stream pool.
    return torch.cuda.Stream(device=device)


class Args(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "qa",
            "kv",
            "qa_parts",
            "kv_parts",
            "qa_scale",
            "kv_scale",
            "xs",
            "qgamma",
            "kgamma",
            "cgamma",
            "igamma",
            "u",
            "g",
            "iu",
            "ig",
            "ape",
            "iape",
            "past_u",
            "past_g",
            "past_iu",
            "past_ig",
            "ring",
            "freq",
            "position",
            "qr",
            "qrq",
            "qrs",
            "window",
            "cache",
            "icache",
            "ik_payload",
            "ik_scale",
            "qraw",
            "iqraw",
            "q",
            "iq",
            "iq_payload",
            "iq_scale",
            "index_effective_weights",
            "index_weights",
            "sink",
            "scores",
            "selected",
            "index_lengths",
            "output",
            "partial_o",
            "partial_lse",
            "hca_pooled",
            "candidates",
            "candidate_keys",
            "select_counters",
            "cp_inbox",
            "cp_multicast",
            "cp_uses",
            "cp_status",
            "q_ready",
            "done",
        )
    ] + [
        ("ratio", ct.c_int),
        ("capacity", ct.c_int),
        ("score_stride", ct.c_int),
        ("draft_rows", ct.c_int),
        ("select_parts", ct.c_int),
        ("cp_size", ct.c_int),
        ("cp_rank", ct.c_int),
        ("hca_plan", ct.c_void_p),
    ]


class ArgsM8(ct.Structure):
    _fields_ = Args._fields_ + [
        ("tree_meta", ct.c_void_p),
        ("br_cache", ct.c_void_p),
        ("br_icache", ct.c_void_p),
        ("br_ik_payload", ct.c_void_p),
        ("br_ik_scale", ct.c_void_p),
    ]


@lru_cache(None)
def library(rows=8, batch_size=1):
    lib = ct.CDLL(str(build_library("attention_m8.cu", rows=rows, batch_size=batch_size)))
    arg_cls = ArgsM8 if rows == 8 else Args
    if batch_size == 1 and rows in (4, 6, 8):
        lib.AttentionQuery.argtypes = [ct.POINTER(arg_cls), ct.c_void_p, ct.c_void_p, ct.c_void_p]
        lib.AttentionQuery.restype = ct.c_int
        lib.AttentionCorePrefetch.argtypes = [ct.POINTER(arg_cls), ct.c_void_p, ct.c_uint, ct.c_void_p]
        lib.AttentionCorePrefetch.restype = ct.c_int
    elif batch_size in (2, 3, 4) and (rows in (4, 6) or (batch_size == 2 and rows == 8)):
        lib.AttentionBatchQuery.argtypes = [ct.POINTER(arg_cls), ct.c_void_p, ct.c_void_p, ct.c_void_p]
        lib.AttentionBatchQuery.restype = ct.c_int
        lib.AttentionCorePrefetch.argtypes = [ct.POINTER(arg_cls), ct.c_void_p, ct.c_uint, ct.c_void_p]
        lib.AttentionCorePrefetch.restype = ct.c_int
    lib.AttentionStage.argtypes = [ct.POINTER(arg_cls), ct.c_int, ct.c_void_p]
    lib.AttentionStage.restype = ct.c_int
    lib.AttentionConfigure.argtypes = []
    lib.AttentionConfigure.restype = ct.c_int
    lib.AttentionHcaPlanBytes.argtypes = []
    lib.AttentionHcaPlanBytes.restype = ct.c_size_t
    return lib


_frequency_tables = WeakValueDictionary()


def frequencies(length, ratio, device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (device, length, bool(ratio))
    table = _frequency_tables.get(key)
    if table is None:
        table = _make_frequencies(length, ratio, device)
        if device.type == "cuda":
            # Other graph owners may construct on a different setup stream.
            torch.cuda.current_stream(device).synchronize()
        _frequency_tables[key] = table
    return table


def _make_frequencies(length, ratio, device):
    """Official YaRN formula; setup-only table, SWA uses plain theta=10000."""
    base = C.COMPRESS_ROPE_THETA if ratio else C.ROPE_THETA
    freq = 1 / (
        base ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64)
    )
    if ratio:

        def correction(rotations):
            return (
                64
                * math.log(C.ORIG_SEQ_LEN / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low = max(math.floor(correction(C.BETA_FAST)), 0)
        high = min(math.ceil(correction(C.BETA_SLOW)), 63)
        if low == high:
            high += 0.001
        smooth = 1 - (
            (torch.arange(32, dtype=torch.float32, device=device) - low) / (high - low)
        ).clamp(0, 1)
        freq = freq / C.ROPE_FACTOR * (1 - smooth) + freq * smooth
    phase = torch.outer(torch.arange(length, device=device), freq)
    return torch.view_as_real(torch.polar(torch.ones_like(phase), phase)).contiguous()


def load_weights(checkpoint, layer, rank, device):
    if not 0 <= rank < 8:
        raise ValueError("TP rank must be in [0,8)")
    prefix = C.layer_prefix(layer)
    keys = [
        key[len(prefix) :]
        for key in checkpoint.index
        if key.startswith(prefix + "attn.")
    ]
    out = {}
    for key in keys:
        rows = columns = None
        if key in ("attn.wq_b.weight", "attn.wo_a.weight"):
            stride = 4096 if key == "attn.wq_b.weight" else 1024
            rows = slice(rank * stride, (rank + 1) * stride)
        elif key in ("attn.wq_b.scale", "attn.wo_a.scale"):
            stride = 32 if key == "attn.wq_b.scale" else 8
            rows = slice(rank * stride, (rank + 1) * stride)
        elif key == "attn.wo_b.weight":
            columns = slice(rank * 1024, (rank + 1) * 1024)
        elif key == "attn.wo_b.scale":
            columns = slice(rank * 8, (rank + 1) * 8)
        if key == "attn.attn_sink":
            out[key] = (
                checkpoint.get(prefix + key, device)[rank * 8 : (rank + 1) * 8]
                .float()
                .contiguous()
            )
        else:
            out[key] = checkpoint.get(prefix + key, device, rows, columns)
    return out


class AttentionM8:
    def __init__(
        self,
        weights,
        layer,
        *,
        start_pos=128,
        max_position=2048,
        local_only=True,
        process_group=None,
        indexer_topk="flashinfer",
        rows=8,
        cp=None,
        cp_size=1,
        cache_owner=None,
        batch_size=1,
    ):
        self.rows = rows
        self.batch_size = batch_size
        if rows not in (1, 4, 6, 8):
            raise ValueError("decode rows must be 1, 4, 6 or 8")
        if not 0 <= layer < 46 or not 0 <= start_pos <= max_position - self.rows:
            raise ValueError("invalid layer/position")
        weights = dict(weights)
        self.weights, self.ratio = weights, C.layer_ratio(layer)
        self.draft_rows = rows - 1 if layer >= 43 else 0
        if indexer_topk not in ("sglang", "flashinfer"):
            raise ValueError("indexer_topk must be sglang or flashinfer")
        # Legacy configuration labels both select the sole deterministic kernel.
        self.indexer_topk = "flashinfer"
        self.device = weights["attn.wq_a.weight"].device
        require_current_device(self.device)
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            raise ValueError("Flash attention port targets SM90")
        for name, n, k in (
            ("attn.wq_a", 1024, 4096),
            ("attn.wkv", 512, 4096),
            ("attn.wq_b", 4096, 1024),
            ("attn.wo_a", 1024, 4096),
            ("attn.wo_b", 4096, 1024),
        ):
            require_tensor(
                weights[name + ".weight"],
                (n, k),
                torch.float8_e4m3fn,
                self.device,
                name,
            )
            require_tensor(
                weights[name + ".scale"],
                (n // 128, k // 128),
                torch.uint8,
                self.device,
                name + " scales",
            )
        for name, shape, dtype in (
            ("attn.q_norm.weight", (1024,), torch.bfloat16),
            ("attn.kv_norm.weight", (512,), torch.bfloat16),
            ("attn.attn_sink", (8,), torch.float32),
        ):
            require_tensor(weights[name], shape, dtype, self.device, name)
        if self.ratio:
            for prefix, dim in (
                [("attn.compressor", 512), ("attn.indexer.compressor", 128)]
                if self.ratio == 4
                else [("attn.compressor", 512)]
            ):
                width = dim * (2 if self.ratio == 4 else 1)
                for part in ("wkv", "wgate"):
                    require_tensor(
                        weights[prefix + "." + part + ".weight"],
                        (width, 4096),
                        torch.bfloat16,
                        self.device,
                        prefix + "." + part,
                    )
                require_tensor(
                    weights[prefix + ".norm.weight"],
                    (dim,),
                    torch.bfloat16,
                    self.device,
                    prefix + " norm",
                )
                require_tensor(
                    weights[prefix + ".ape"],
                    (self.ratio, width),
                    torch.float32,
                    self.device,
                    prefix + " APE",
                )
                # Contiguous external views may have a non-vector-aligned base.
                # CSA pooling loads float2/float4; repair once before capture.
                if self.ratio == 4 and weights[prefix + ".ape"].data_ptr() % 16:
                    weights[prefix + ".ape"] = weights[prefix + ".ape"].clone()
        if self.ratio == 4:
            require_tensor(
                weights["attn.indexer.wq_b.weight"],
                (8192, 1024),
                torch.float8_e4m3fn,
                self.device,
                "index query",
            )
            require_tensor(
                weights["attn.indexer.wq_b.scale"],
                (64, 8),
                torch.uint8,
                self.device,
                "index query scale",
            )
            require_tensor(
                weights["attn.indexer.weights_proj.weight"],
                (64, 4096),
                torch.bfloat16,
                self.device,
                "index head weights",
            )
        self.capacity = max_position // (self.ratio or 128)
        self.score_stride = (self.capacity + 3) // 4 * 4
        # Capacity <= 8192: register top-k; above it a visible-length selector
        # (register/streaming/sampled), up to 256K context + 256 verify rows.
        if self.ratio == 4 and self.capacity > 65600:
            raise ValueError(
                "SM90 indexer supports at most 65600 compressed rows (256K context)"
            )
        self.max_position = max_position
        if self.ratio == 128 and self.capacity > 8192:
            raise ValueError(
                "baseline HCA shared workspace supports at most 8192 compressed rows"
            )

        def empty(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        def linear(name):
            return Projection(
                weights[name + ".weight"],
                weights.get(name + ".scale"),
                bf16_splitk="compressor." in name or name.endswith("indexer.weights_proj"),
                rows=rows,
            )

        self.wqa = linear("attn.wq_a")
        self.wkv = linear("attn.wkv")
        self.wqb = linear("attn.wq_b")
        # SGLang SM90 dequantizes wo_a once and uses BF16 activations/weights.
        def dequantize_woa():
            scale = weights["attn.wo_a.scale"].view(torch.float8_e8m0fnu).float()
            return (weights["attn.wo_a.weight"].float() *
                    scale.repeat_interleave(128, 0).repeat_interleave(128, 1)).to(torch.bfloat16)

        # Keep both immutable weight formats shareable across co-resident owners.
        if batch_size > 1 or rows == 6:
            self.woa = Projection(weights["attn.wo_a.weight"], weights["attn.wo_a.scale"],
                                  wo_a=True, rows=rows)
        else:
            woa_weight = packed_tensor(weights["attn.wo_a.weight"],
                                       ("woa_bf16", id(weights["attn.wo_a.scale"])), dequantize_woa)
            self.woa = Projection(woa_weight, wo_a=True, rows=rows)
        self.wob = linear("attn.wo_b")
        self.qa = empty((8, 1024))
        self.kv = empty((8, 512))
        self.qr = empty((8, 1024))
        self.qraw = empty((8, 4096))
        self.q = empty((8, 8, 512))
        self.window = empty((136 if self.draft_rows else 135, 512))
        self.xq = empty((8, 4096), torch.float8_e4m3fn)
        self.xs = empty((8, 128), torch.uint8)
        self.qrq = empty((8, 1024), torch.float8_e4m3fn)
        self.qrs = empty((8, 32), torch.uint8)

        def cache_tensor(name, shape, dtype, fill=0):
            if cache_owner is None:
                return torch.full(shape, fill, device=self.device, dtype=dtype)
            value = getattr(cache_owner, name)
            require_tensor(value, shape, dtype, self.device, name)
            return value

        self.ring = cache_tensor("ring", (128, 512), torch.bfloat16)
        self.cache = cache_tensor("cache", (self.capacity, 512), torch.bfloat16)
        self.position = torch.tensor([start_pos], device=self.device, dtype=torch.int64)
        self.freq = frequencies(max_position, self.ratio, self.device)
        self.core_output = empty((8, 8, 512))
        self.core_tiles = (
            128
            + self.draft_rows
            + (512 if self.ratio == 4 else self.capacity if self.ratio == 128 else 0)
            + 63
        ) // 64
        self.partial_o = empty((8, self.core_tiles, 8, 512), torch.float32)
        self.partial_lse = empty((8, self.core_tiles, 8), torch.float32)
        self.hca_pooled = empty((512,), torch.float32) if self.ratio == 128 else None
        self.oq = empty((8, 4096), torch.float8_e4m3fn)
        self.os = empty((8, 128), torch.uint8)
        self.middle = empty((8, 1024))
        self.mq = empty((8, 1024), torch.float8_e4m3fn)
        self.ms = empty((8, 32), torch.uint8)
        self.local = empty((8, 4096))
        self.output = empty((8, 4096))
        self.u = self.g = self.iu = self.ig = self.past_u = self.past_g = (
            self.past_iu
        ) = self.past_ig = None
        self.icache = self.iqraw = self.iq = self.index_weights = self.scores = (
            self.selected
        ) = None
        self.ik_payload = self.ik_scale = self.iq_payload = self.iq_scale = (
            self.index_effective_weights
        ) = None
        self.index_lengths = None
        if self.ratio:
            width = 1024 if self.ratio == 4 else 512
            history = 16 if self.ratio == 4 else 128
            self.cu = linear("attn.compressor.wkv")
            self.cg = linear("attn.compressor.wgate")
            self.u = empty((8, width), torch.float32)
            self.g = empty((8, width), torch.float32)
            self.past_u = cache_tensor("past_u", (history, width), torch.float32)
            self.past_g = cache_tensor("past_g", (history, width), torch.float32, -float("inf"))
        if self.ratio == 4:
            self.icu = linear("attn.indexer.compressor.wkv")
            self.icg = linear("attn.indexer.compressor.wgate")
            self.iqb = linear("attn.indexer.wq_b")
            self.iwp = linear("attn.indexer.weights_proj")
            self.iu = empty((8, 256), torch.float32)
            self.ig = empty((8, 256), torch.float32)
            self.past_iu = cache_tensor("past_iu", (16, 256), torch.float32)
            self.past_ig = cache_tensor("past_ig", (16, 256), torch.float32, -float("inf"))
            self.icache = cache_tensor("icache", (self.capacity, 128), torch.float32)
            self.iqraw = empty((8, 64, 128))
            self.iq = empty((8, 64, 128), torch.float32)
            self.ik_payload = cache_tensor("ik_payload", (self.capacity, 128), torch.uint8)
            self.ik_scale = cache_tensor("ik_scale", (self.capacity,), torch.float32, 1)
            self.iq_payload = empty((8, 64, 128), torch.uint8)
            self.iq_scale = empty((8, 64), torch.float32)
            self.index_effective_weights = empty((8, 64), torch.float32)
            self.index_weights = empty((8, 64), torch.float32)
            self.scores = empty((8, self.score_stride), torch.float32)
            self.selected = empty((8, 512), torch.int32)
            self.index_lengths = empty((8,), torch.int32)
        # Only CP selection needs intermediate part candidates. The local
        # selector writes its ordered IDs directly, without these buffers.
        self.select_parts = 0
        self.candidates = self.candidate_keys = self.select_counters = None
        # Indexer CP (brief v1 decision 4): cp_size ranks split a long row's keys, each
        # scores and selects its parts and publishes the candidates through `cp`.
        if cp_size not in (1, 8) or (cp_size > 1 and cp is None):
            raise ValueError("indexer CP needs a fixed eight-rank group and an inbox")
        self.cp, self.cp_size = cp, cp_size if self.ratio == 4 else 1
        self.cp_inbox = self.cp_multicast = self.cp_uses = self.cp_status = None
        if self.ratio == 4 and self.capacity > 8192 and self.cp_size > 1:
            if self.cp_size == 8 and self.capacity <= 8 * 12288:
                self.select_parts = 1
            else:
                parts = min(16, max(2, (self.capacity + 8191) // 8192))
                # Parts a rank: the row's parts split over the CP group; the merge holds at
                # most 16 parts (8192 candidates), a rank at most 8 (its inbox slots).
                self.select_parts = min(16 // self.cp_size, 8, -(-parts // self.cp_size))
            self.candidates = empty((8, 16 * 512), torch.float32)
            self.candidate_keys = empty((8, 16 * 512), torch.int32)
            self.select_counters = torch.zeros((8,), dtype=torch.int32, device=self.device)
            self.cp_inbox, self.cp_uses, self.cp_status = cp.inbox, cp.uses, cp.status
        elif self.cp_size > 1:
            self.cp_size = 1
        # Initial-owner scheduling matches the previous dispatch boundary.
        # Replay positions can change without changing graph topology.
        self.key_stream = (
            _key_stream(self.device)
            if self.ratio == 4 and (
                ((rows == 4 or (rows == 6 and not local_only)) and (start_pos <= 2047 or start_pos >= 65536))
                or (rows == 8 and not local_only)
            ) else None
        )
        self.q_ready = self.q_consumed = None
        if (rows == 4 or (rows == 6 and not local_only)) and self.ratio == 4 and self.key_stream is None:
            self.q_ready = torch.zeros(rows, dtype=torch.int32, device=self.device)
            self.q_consumed = torch.zeros(384, dtype=torch.int32, device=self.device)
        self.compressor_group = None
        if self.ratio:
            projections = [self.cu, self.cg]
            if self.ratio == 4:
                projections += [self.icu, self.icg, self.iwp]
            self.compressor_group = Bf16ProjectionGroup(projections)
        self.front_pair = ProjectionPair(self.wqa, self.wkv)
        self.mixed_front = (
            MixedFront(self.front_pair, self.compressor_group) if self.ratio else None
        )
        self.query_pair = (
            ProjectionPair(self.wqb, self.iqb) if self.ratio == 4 else None
        )
        self.qa_parts, self.kv_parts = self.wqa.parts, self.wkv.parts
        self.qa_scale, self.kv_scale = self.wqa.scales, self.wkv.scales
        self.done = None
        self.tree_meta = None
        self.br_cache = self.br_icache = self.br_ik_payload = self.br_ik_scale = None
        args_cls = ArgsM8 if rows == 8 else Args
        self.args = args_cls()
        aliases = {
            "qgamma": "attn.q_norm.weight",
            "kgamma": "attn.kv_norm.weight",
            "cgamma": "attn.compressor.norm.weight",
            "igamma": "attn.indexer.compressor.norm.weight",
            "ape": "attn.compressor.ape",
            "iape": "attn.indexer.compressor.ape",
            "sink": "attn.attn_sink",
        }
        for name, field_type in args_cls._fields_:
            if field_type is not ct.c_void_p or name == "hca_plan":
                continue
            if name == "cp_multicast":
                self.args.cp_multicast = self.cp.multicast if self.cp_size > 1 else None
                continue
            tensor = (
                self.core_output
                if name == "output"
                else (
                    weights.get(aliases[name])
                    if name in aliases
                    else getattr(self, name)
                )
            )
            setattr(self.args, name, tensor.data_ptr() if tensor is not None else None)
        # Retain only runtime-referenced norm/APE/sink tensors so unpacked projection
        # checkpoint slices can be reclaimed immediately after setup packing.
        self.weights = {
            key: weights[key] for key in aliases.values() if key in weights
        }
        self.args.ratio, self.args.capacity = self.ratio, self.capacity
        self.args.score_stride = self.score_stride
        self.args.draft_rows = self.draft_rows
        self.args.select_parts = self.select_parts
        self.args.cp_size = self.cp_size
        self.args.cp_rank = cp.rank if self.cp_size > 1 else 0
        self.lib = library(rows)
        rc = self.lib.AttentionConfigure()
        if rc:
            raise RuntimeError(
                f"SM90 attention shared-memory configuration failed: {rc}"
            )
        self.publish_epochs = None
        self.inbox = None
        # Weights the kernels after the TP exchange read first (set by the
        # block); the exchange asks them into L2 while it waits on NVLink.
        self.warm = ()
        if not local_only:
            from .tp_ll_inbox import TpLlInbox

            self.inbox = TpLlInbox(
                self.device, process_group, attention=True, rows=rows, published=rows in (4, 6, 8)
            )
            if rows in (4, 6, 8):
                # One monotonically advancing producer epoch per output warp.
                self.publish_epochs = torch.zeros(128 * 2, device=self.device, dtype=torch.int32)
                self.publish = self.wob.lib.ProjectWoBPublish
                self.publish.argtypes = [ct.c_void_p] * 5 + [
                    ct.c_uint64, ct.c_void_p, ct.c_int, ct.c_void_p
                ]
                self.publish.restype = ct.c_int

    def stage(self, stage):
        require_current_device(self.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if stage == 3 and self.batch_size == 1 and (
            self.rows in (4, 8) or (self.rows == 6 and self.max_position >= 65536)
        ):
            w = self.woa.weight
            rc = self.lib.AttentionCorePrefetch(ct.byref(self.args), w.data_ptr(),
                                                w.numel() * w.element_size(), stream)
        else:
            rc = self.lib.AttentionStage(ct.byref(self.args), stage, stream)
        if rc:
            raise RuntimeError(f"SM90 attention stage {stage}: CUDA error {rc}")

    def set_position(self, position):
        """Update graph input outside capture; past buffers must match this prefix."""
        if not isinstance(position, int) or not 0 <= position <= self.max_position - self.rows:
            raise ValueError(
                "verification position is outside allocated cache/frequency capacity"
            )
        self.position.fill_(position)

    def bind_tree(self, tree_meta):
        if self.rows != 8 or self.draft_rows:
            raise ValueError("Tree speculation binding requires target rows=8")
        require_tensor(tree_meta, (4,), torch.int32, self.device, "tree_meta")
        self.tree_meta = tree_meta
        self.args.tree_meta = tree_meta.data_ptr()
        if self.ratio == 4:
            self.br_cache = torch.zeros((512,), dtype=torch.bfloat16, device=self.device)
            self.br_icache = torch.zeros((128,), dtype=torch.float32, device=self.device)
            self.br_ik_payload = torch.zeros((128,), dtype=torch.uint8, device=self.device)
            self.br_ik_scale = torch.ones((1,), dtype=torch.float32, device=self.device)
            self.args.br_cache = self.br_cache.data_ptr()
            self.args.br_icache = self.br_icache.data_ptr()
            self.args.br_ik_payload = self.br_ik_payload.data_ptr()
            self.args.br_ik_scale = self.br_ik_scale.data_ptr()

    def __call__(self, x, *, quantized=False, post=None):
        """quantized=True requires xq/xs from this x, produced on this stream.

        post=(residual, hc): apply hc's mHC post in the TP exchange (the same
        arithmetic as hc.expand) and return hc.residual_out."""
        require_tensor(x, (8, 4096), torch.bfloat16, self.device, "attention input")
        if self.rows in (4, 6, 8) and self.ratio == 4:
            # DSpark binds position to its device control after construction.
            # Capture that live pointer; no host decision depends on its value.
            self.query_pair.args.index_position = self.position.data_ptr()
            if self.q_ready is not None:
                self.query_pair.args.q_ready = self.q_ready.data_ptr()
                self.query_pair.args.q_consumed = self.q_consumed.data_ptr()
        if not quantized:
            ops.quantize(x, self.xq, self.xs, 4096, self.rows)
        if self.mixed_front is None:
            self.front_pair(self.xq, self.xs, self.qa, self.kv)
        else:
            outputs = (
                (self.u, self.g, self.iu, self.ig, self.index_weights)
                if self.ratio == 4
                else (self.u, self.g)
            )
            self.mixed_front(
                x, self.xq, self.xs, self.qa, self.kv, *outputs, finish=True
            )
        if self.q_ready is not None:
            self.stage(8)
        elif self.key_stream is not None:
            # FrontFold has produced every input. Q and key preparation write
            # disjoint buffers; keep the Q projection on the main stream.
            main_stream = torch.cuda.current_stream(self.device)
            self.key_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.key_stream):
                self.stage(7)
            self.stage(6)
        else:
            self.stage(0)
        if self.query_pair is not None:
            self.query_pair(self.qrq, self.qrs, self.qraw, self.iqraw)
            self.stage(1)
        elif self.batch_size == 1 and self.rows in (4, 6, 8):
            rc = self.lib.AttentionQuery(ct.byref(self.args), self.wqb.weight.data_ptr(),
                                         self.wqb.scales.data_ptr(),
                                         torch.cuda.current_stream(self.device).cuda_stream)
            if rc:
                raise RuntimeError(f"SM90 clustered query projection failed with CUDA error {rc}")
        else:
            self.wqb(self.qrq, self.qrs, self.qraw)
            self.stage(1)
        if self.key_stream is not None:
            # CSA FinishQuery consumes Q and FrontFold outputs only. IndexScore
            # is the first main-stream consumer of the prepared compressed keys.
            main_stream.wait_stream(self.key_stream)
        if self.ratio == 4:
            self.stage(2)
        self.stage(3)
        self.woa(
            self.core_output, None, self.middle, mode=5, quantized=(self.mq, self.ms)
        )
        if self.publish_epochs is None:
            self.wob(self.mq, self.ms, self.local, mode=8)
        else:
            rc = self.publish(
                self.mq.data_ptr(), self.ms.data_ptr(), self.wob.weight.data_ptr(),
                self.wob.scales.data_ptr(), self.local.data_ptr(), self.inbox.multicast,
                self.publish_epochs.data_ptr(), self.inbox.rank,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
            if rc:
                raise RuntimeError(f"wo_b publication failed: cudaError={rc}")
        if self.inbox is None:
            return self.local if post is None else post[1].expand(self.local, post[0])
        if post is None:
            return self.inbox(self.local, None, self.output, warm=self.warm)
        residual, hc = post
        if hc.head or residual.data_ptr() == hc.residual_out.data_ptr():
            raise ValueError(
                "fused attention mHC post requires a distinct residual output"
            )
        exchange = hc.sublayer_exchange(self.inbox)
        return exchange(
            self.local,
            None,
            self.output,
            residual=residual,
            post=hc.post,
            comb=hc.comb,
            residual_out=hc.residual_out,
            warm=self.warm,
        )
