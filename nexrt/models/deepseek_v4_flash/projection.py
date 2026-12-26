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

"""Graph-safe CUDA projection binding; packing is setup-only."""

import ctypes as ct
from functools import lru_cache

from .cuda_build import storage_rows
import torch
from .cuda_build import build_library
from .shared_setup import packed_tensor
from .validation import require_current_device, require_tensor


@lru_cache(None)
def library(rows=8):
    lib = ct.CDLL(str(build_library("projection_m8.cu", rows=rows)))
    lib.Project.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 4 + [ct.c_void_p]
    lib.Project.restype = ct.c_int
    lib.WoAFragments.argtypes = [ct.c_void_p] * 7
    lib.WoAFragments.restype = ct.c_int
    lib.ConfigureWoAFp8.argtypes = []
    lib.ConfigureWoAFp8.restype = ct.c_int
    lib.WoAFp8Fragments.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_void_p]
    lib.WoAFp8Fragments.restype = ct.c_int
    lib.Bf16Split.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p]
    lib.Bf16Split.restype = ct.c_int
    lib.ProjectPair.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.ProjectPair.restype = ct.c_int
    lib.Bf16Group.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.Bf16Group.restype = ct.c_int
    lib.MixedFront.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    lib.MixedFront.restype = ct.c_int
    lib.ProjectWoBPublish.argtypes = [ct.c_void_p] * 5 + [
        ct.c_uint64, ct.c_void_p, ct.c_int, ct.c_void_p
    ]
    lib.ProjectWoBPublish.restype = ct.c_int
    return lib


class Projection:
    def __init__(
        self, weight, scales=None, *, wo_a=False, bf16_splitk=False, rows=8, row_major_head=False
    ):
        self.rows = rows
        self.storage_rows = storage_rows(rows)
        self.device = weight.device
        require_current_device(self.device)
        if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("dense projections require BF16 or E4M3 [N,K] weights")
        self.bf16 = weight.dtype == torch.bfloat16
        self.row_major_head = row_major_head
        if row_major_head:
            require_tensor(weight, (16160, 4096), torch.bfloat16, self.device, "TP vocabulary head")
        self.wo_a = wo_a
        bf16_splitk = bf16_splitk or (self.bf16 and weight.shape == (64, 4096))
        self.bf16_splitk = bf16_splitk
        if bf16_splitk and (
            not self.bf16
            or weight.shape not in ((64, 4096), (256, 4096), (512, 4096), (1024, 4096))
            or scales is not None
            or wo_a
        ):
            raise ValueError(
                "SM90 compressor split-K requires unscaled BF16 [64/256/512/1024,4096]"
            )
        self.woa_fp8 = wo_a and not self.bf16
        if self.woa_fp8:
            if weight.shape != (1024, 4096):
                raise ValueError("native FP8 wo_a requires [1024,4096] weights")
            require_tensor(scales, (8, 32), torch.uint8, self.device, "wo_a weight scales")

            def finite_fast_path():
                has_nan = (weight.view(torch.uint8).bitwise_and(127) == 127).any()
                return bool((~has_nan & (scales <= 142).all()).item())

            self.woa_finite = packed_tensor(weight, ("woa-finite", id(scales)), finite_fast_path)
        elif wo_a and (weight.shape != (1024, 4096) or scales is not None):
            raise ValueError("BF16 wo_a requires unscaled [1024,4096] weights")
        self.n, self.k = weight.shape[-2:]
        self.parts = None
        if self.n % (16 if self.bf16 else 128) or self.k % 128:
            raise ValueError("N/K are not aligned for this projection")
        if wo_a or bf16_splitk:
            # [N16,K16,lane,4 registers,2 BF16] for mma.m16n8k16.
            self.weight = packed_tensor(weight, "bf16-split-mma-n16", lambda: (
                weight.reshape(self.n // 16, 2, 8, self.k // 16, 2, 4, 2)
                .permute(0, 3, 2, 5, 4, 1, 6).contiguous()
            ))
            self.parts = torch.empty(
                (3, self.storage_rows, self.n), device=self.device, dtype=torch.float32
            )
        elif row_major_head:
            self.weight = weight
            self.head_transpose = weight.T
        elif self.bf16:
            if weight.ndim != 2 or scales is not None:
                raise ValueError("BF16 projections must be dense and unscaled")
            self.weight = packed_tensor(weight, "bf16-fragment", lambda: (
                weight.view(torch.uint8)
                .reshape(self.n // 16, 2, 8, self.k // 128, 8, 2, 4, 4)
                .permute(0, 3, 4, 2, 6, 5, 1, 7)
                .contiguous()
            ))
        else:
            expected = (self.n // 128, self.k // 128)
            require_tensor(
                scales, expected, torch.uint8, self.device, "weight scales"
            )
            self.parts = torch.empty(
                (self.k // 128, self.storage_rows, self.n), device=self.device, dtype=torch.float32
            )
            if self.k == 1024:
                def pack_fp8_k1024():
                    packed = (
                        weight.reshape(self.n // 32, 2, 2, 8, 8, 4, 2, 4, 4)
                        .permute(0, 4, 5, 1, 3, 7, 6, 2, 8)
                        .contiguous()
                    )
                    # Align 32 KiB WoBPublish cp.async.bulk tiles so no tile ever
                    # straddles a 2 MiB VMM mapping boundary under memcheck.
                    if packed.data_ptr() % 32768 == 0:
                        return packed
                    raw = torch.empty(packed.nbytes + 32768, dtype=torch.uint8, device=weight.device)
                    off = (-raw.data_ptr()) % 32768
                    aligned = raw[off : off + packed.nbytes].view(packed.dtype).reshape_as(packed)
                    aligned.copy_(packed)
                    return aligned

                self.weight = packed_tensor(weight, "fp8-k1024", pack_fp8_k1024)
            else:
                self.weight = weight.contiguous()
        self.vector_loads = (
            not self.bf16
            or self.wo_a
            or self.bf16_splitk
        )
        if self.vector_loads and self.weight.data_ptr() % 16:
            raise ValueError("native projection weights need 16-byte aligned storage")
        self.scales = scales
        self.bind_library()

    def bind_library(self):
        self.lib = library(self.rows)
        self.publish_inbox = None
        self.publish_epochs = None
        if self.woa_fp8:
            rc = self.lib.ConfigureWoAFp8()
            if rc:
                raise RuntimeError(f"SM90 wo_a shared memory configuration failed: {rc}")

    def bind_publish(self, inbox):
        if (
            self.bf16
            or self.wo_a
            or self.n != 4096
            or self.k != 1024
            or self.rows not in (4, 6, 8, 12, 16, 18, 24)
        ):
            raise ValueError("wo_b publication requires dense FP8 [4096,1024] at M4/M6/BS2-4")
        self.publish_inbox = inbox
        self.publish_epochs = torch.zeros(128 * 2, dtype=torch.int32, device=self.device)

    def __call__(self, x, xs, out, *, mode=0, quantized=None):
        # All invocation tensors are fixed, graph-owned buffers.
        require_current_device(self.device)
        if mode == 5 and not self.wo_a:
            raise ValueError("BF16 output mode requires wo_a weights")
        if self.wo_a and mode != 5:
            raise ValueError("wo_a projection requires BF16 output mode")
        if self.bf16 and not self.wo_a and mode != 0:
            raise ValueError("dense BF16 projection requires FP32 output mode")
        if mode not in (0, 3, 4, 5, 8):
            raise ValueError("invalid dense projection mode")
        # Mode8 is wo_b: preserve BF16 output and enable its PDL dependency.
        if mode == 8 and (self.bf16 or self.n != 4096 or self.k != 1024):
            raise ValueError("PDL wo_b requires dense FP8 [4096,1024]")
        if self.vector_loads and x.data_ptr() % 16:
            raise ValueError(
                "native projection activations need 16-byte aligned storage"
            )
        if x.data_ptr() % 4 or out.data_ptr() % 4:
            raise ValueError("projection tensors need four-byte aligned storage")
        for t in (x, xs, out):
            if t is not None and (t.device != self.device or not t.is_contiguous()):
                raise ValueError(
                    "projection tensors must be contiguous on the weight device"
                )
        xrows = self.storage_rows
        if x.numel() != xrows * self.k or x.dtype != (
            torch.bfloat16 if self.bf16 or self.wo_a else torch.float8_e4m3fn
        ):
            raise ValueError("invalid projection activation size/dtype")
        outrows = self.storage_rows * 7 if mode == 3 else self.storage_rows
        dtype = (
            torch.float32
            if (self.bf16 and mode != 5) or mode in (3, 4)
            else torch.bfloat16
        )
        if out.numel() != outrows * self.n or out.dtype != dtype:
            raise ValueError("invalid projection output size/dtype")
        if not self.bf16 and not self.wo_a and (
            xs is None or xs.dtype != torch.uint8 or xs.numel() != xrows * self.k // 32
        ):
            raise ValueError("invalid activation E8M0 scales")
        q = scales = None
        if quantized is not None:
            if not self.wo_a:
                raise ValueError("fused quantization requires wo_a")
            q, scales = quantized
            require_tensor(
                q, (self.storage_rows, 1024), torch.float8_e4m3fn, self.device, "wo_a quantized"
            )
            require_tensor(scales, (self.storage_rows, 32), torch.uint8, self.device, "wo_a scales")
            tensors = (x, self.weight, self.parts, out, q, scales)
            if self.woa_fp8:
                tensors += (self.scales,)
            for i, left in enumerate(tensors):
                for right in tensors[i + 1 :]:
                    if (
                        left.data_ptr()
                        < right.data_ptr() + right.numel() * right.element_size()
                        and right.data_ptr()
                        < left.data_ptr() + left.numel() * left.element_size()
                    ):
                        raise ValueError("fused wo_a buffers must be disjoint")
        begin, end = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
        for tensor in (x, xs, self.weight, self.scales):
            if (
                tensor is not None
                and begin < tensor.data_ptr() + tensor.numel() * tensor.element_size()
                and tensor.data_ptr() < end
            ):
                raise ValueError(
                    "projection output must not overlap input or weight buffers"
                )
        if self.row_major_head:
            torch.mm(x.view(xrows, self.k), self.head_transpose, out_dtype=torch.float32,
                     out=out.view(outrows, self.n))
            return out
        args = (
            x,
            xs,
            self.weight,
            self.scales,
            self.parts,
            out,
        )
        if self.wo_a:
            outputs = (self.parts.data_ptr(), out.data_ptr(),
                       q.data_ptr() if q is not None else None,
                       scales.data_ptr() if scales is not None else None)
            stream = torch.cuda.current_stream(self.device).cuda_stream
            if self.woa_fp8:
                rc = self.lib.WoAFp8Fragments(x.data_ptr(), self.weight.data_ptr(),
                                              self.scales.data_ptr(), *outputs,
                                              int(self.woa_finite), stream)
            else:
                rc = self.lib.WoAFragments(x.data_ptr(), self.weight.data_ptr(), *outputs, stream)
        elif self.bf16_splitk:
            rc = self.lib.Bf16Split(
                x.data_ptr(),
                self.weight.data_ptr(),
                self.parts.data_ptr(),
                out.data_ptr(),
                self.n,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        elif mode == 8 and self.publish_inbox is not None:
            rc = self.lib.ProjectWoBPublish(
                x.data_ptr(),
                xs.data_ptr(),
                self.weight.data_ptr(),
                self.scales.data_ptr(),
                out.data_ptr(),
                self.publish_inbox.multicast,
                self.publish_epochs.data_ptr(),
                self.publish_inbox.rank,
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        else:
            rc = self.lib.Project(
                *(t.data_ptr() if t is not None else None for t in args),
                self.n,
                self.k,
                mode,
                int(self.bf16),
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        if rc:
            raise RuntimeError(f"SM90 projection launch failed: {rc}")
        return out


class _PairArgs(ct.Structure):
    _fields_ = [
        ("x", ct.c_void_p),
        ("xs", ct.c_void_p),
        ("w", ct.c_void_p * 2),
        ("ws", ct.c_void_p * 2),
        ("parts", ct.c_void_p * 2),
        ("out", ct.c_void_p * 2),
        ("n", ct.c_int * 2),
        ("k", ct.c_int),
        ("mode", ct.c_int * 2),
        ("index_position", ct.c_void_p),
        ("q_ready", ct.c_void_p),
        ("q_consumed", ct.c_void_p),
    ]


def _require_disjoint_parts(projections):
    ranges = [
        (
            p.parts.data_ptr(),
            p.parts.data_ptr() + p.parts.numel() * p.parts.element_size(),
        )
        for p in projections
    ]
    for i, (lo, hi) in enumerate(ranges):
        if any(lo < end and begin < hi for begin, end in ranges[:i]):
            raise ValueError("grouped projections require disjoint scratch buffers")


class ProjectionPair:
    """Two dense FP8 matrices sharing one quantized activation and two launches."""

    def __init__(self, first, second):
        if first.rows != second.rows:
            raise ValueError("projection pair rows differ")
        self.rows = first.rows
        self.storage_rows = first.storage_rows
        if any(p.bf16 or p.wo_a for p in (first, second)):
            raise ValueError("paired projections require dense FP8 weights")
        if first.k != second.k or first.k not in (1024, 4096):
            raise ValueError("paired projections require the same K=1024/4096")
        if first.device != second.device:
            raise ValueError("paired weights must use the same device")
        self.projections = (first, second)
        if first.k == 4096:
            _require_disjoint_parts(self.projections)
        self.device, self.k = first.device, first.k
        self.args = _PairArgs()
        self.args.k = self.k
        for i, p in enumerate(self.projections):
            self.args.w[i], self.args.ws[i] = p.weight.data_ptr(), p.scales.data_ptr()
            self.args.parts[i], self.args.n[i] = p.parts.data_ptr(), p.n
        self.lib = library(self.rows)

    def bind(self, x, xs, first, second, *, finish=True):
        require_current_device(self.device)
        if not finish and self.k != 4096:
            raise ValueError("only K4096 front projections support deferred folding")
        require_tensor(x, (self.storage_rows, self.k), torch.float8_e4m3fn, self.device, "paired input")
        require_tensor(xs, (self.storage_rows, self.k // 32), torch.uint8, self.device, "paired scales")
        if x.data_ptr() % 16:
            raise ValueError("paired activations require 16-byte alignment")
        self.args.x, self.args.xs = x.data_ptr(), xs.data_ptr()
        outputs = (first, second)
        for i, (p, out) in enumerate(zip(self.projections, outputs)):
            if out.numel() != self.storage_rows * p.n or out.dtype != torch.bfloat16:
                raise ValueError("paired outputs require BF16 [8,N] storage")
            if out.device != self.device or not out.is_contiguous():
                raise ValueError(
                    "paired output must be contiguous on the weight device"
                )
            lo, hi = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
            other = outputs[1 - i]
            inputs = (x, xs, other) + tuple(
                t
                for proj in self.projections
                for t in (proj.weight, proj.scales, proj.parts)
            )
            for t in inputs:
                if (
                    lo < t.data_ptr() + t.numel() * t.element_size()
                    and t.data_ptr() < hi
                ):
                    raise ValueError(
                        "paired outputs must not overlap inputs or each other"
                    )
            self.args.out[i] = out.data_ptr()

    def __call__(self, x, xs, first, second, *, finish=True):
        self.bind(x, xs, first, second, finish=finish)
        rc = self.lib.ProjectPair(
            ct.byref(self.args),
            int(finish),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"SM90 paired projection launch failed: {rc}")


class _Bf16GroupArgs(ct.Structure):
    _fields_ = [
        ("x", ct.c_void_p),
        ("w", ct.c_void_p * 5),
        ("parts", ct.c_void_p * 5),
        ("out", ct.c_void_p * 5),
        ("n", ct.c_int * 5),
        ("count", ct.c_int),
    ]


class Bf16ProjectionGroup:
    """Compressor projections share one balanced N16/K-partition grid."""

    def __init__(self, projections):
        if len(projections) not in (2, 4, 5) or any(
            not p.bf16_splitk for p in projections
        ):
            raise ValueError(
                "BF16 groups require two/four compressor projections, optionally plus index weights"
            )
        self.rows = projections[0].rows
        self.storage_rows = projections[0].storage_rows
        if any(p.rows != self.rows for p in projections):
            raise ValueError("projection group rows differ")
        self.projections = tuple(projections)
        _require_disjoint_parts(self.projections)
        self.device = projections[0].device
        if any(p.device != self.device for p in projections):
            raise ValueError("group weights must share a device")
        self.args = _Bf16GroupArgs()
        self.args.count = len(projections)
        for i, p in enumerate(projections):
            self.args.w[i], self.args.parts[i] = p.weight.data_ptr(), p.parts.data_ptr()
            self.args.n[i] = p.n
        self.lib = library(self.rows)

    def bind(self, x, *outputs):
        require_current_device(self.device)
        require_tensor(x, (self.storage_rows, 4096), torch.bfloat16, self.device, "compressor input")
        if len(outputs) != len(self.projections) or x.data_ptr() % 16:
            raise ValueError("invalid compressor group outputs or input alignment")
        self.args.x = x.data_ptr()
        for i, (p, out) in enumerate(zip(self.projections, outputs)):
            require_tensor(
                out, (self.storage_rows, p.n), torch.float32, self.device, "compressor output"
            )
            lo, hi = out.data_ptr(), out.data_ptr() + out.numel() * out.element_size()
            tensors = (
                (x,)
                + outputs[:i]
                + outputs[i + 1 :]
                + tuple(
                    t for proj in self.projections for t in (proj.weight, proj.parts)
                )
            )
            for t in tensors:
                if (
                    lo < t.data_ptr() + t.numel() * t.element_size()
                    and t.data_ptr() < hi
                ):
                    raise ValueError(
                        "compressor outputs must not alias inputs or each other"
                    )
            self.args.out[i] = out.data_ptr()

    def __call__(self, x, *outputs):
        self.bind(x, *outputs)
        rc = self.lib.Bf16Group(
            ct.byref(self.args), torch.cuda.current_stream(self.device).cuda_stream
        )
        if rc:
            raise RuntimeError(f"SM90 grouped BF16 projection launch failed: {rc}")


class MixedFront:
    """Independent FP8/BF16 projection roles with one shared input boundary."""

    def __init__(self, pair, group):
        self.pair, self.group = pair, group
        if pair.rows != group.rows:
            raise ValueError("mixed front rows differ")
        if pair.k != 4096 or pair.device != group.device:
            raise ValueError("mixed front requires K4096 on one device")
        self.device, self.lib = pair.device, pair.lib

    def __call__(self, x, q, scales, qa, kv, *outputs, finish=True):
        self.pair.bind(q, scales, qa, kv, finish=finish)
        self.group.bind(x, *outputs)
        front = (q, scales, qa, kv) + tuple(
            t for p in self.pair.projections for t in (p.weight, p.scales, p.parts)
        )
        back = (
            (x,)
            + outputs
            + tuple(t for p in self.group.projections for t in (p.weight, p.parts))
        )
        for a in front:
            lo, hi = a.data_ptr(), a.data_ptr() + a.numel() * a.element_size()
            for b in back:
                if (
                    lo < b.data_ptr() + b.numel() * b.element_size()
                    and b.data_ptr() < hi
                ):
                    raise ValueError("mixed front groups must use disjoint storage")
        rc = self.lib.MixedFront(
            ct.byref(self.pair.args),
            ct.byref(self.group.args),
            int(finish),
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"SM90 mixed front launch failed: {rc}")
