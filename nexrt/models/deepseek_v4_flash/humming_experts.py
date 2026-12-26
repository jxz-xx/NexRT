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

"""Borrow Humming's post-load W4A16 TP-local parameters for SM90 W4A8 compute."""
from typing import NamedTuple

import torch

from .shared_setup import packed_tensor
from .validation import require_tensor


class HummingProjection(NamedTuple):
    weight: torch.Tensor
    scales: torch.Tensor
    groups: torch.Tensor


def bind_humming_expert(layer, stem, n, k, device):
    meta = layer.humming_metas[stem]
    if (layer._dsv4_mxfp4_backend != "humming" or str(meta.a_dtype) != "bfloat16"
            or str(meta.b_dtype) != "float4e2m1" or str(meta.c_dtype) != "bfloat16"
            or meta.weight_scale_group_size != 32
            or meta.use_raw_weight or meta.use_flat_weight or meta.use_packed_k_layout
            or meta.use_fused_e8m0_scale or meta.should_apply_bs_on_c):
        raise ValueError(f"unsupported SGLang Humming {stem} packing")
    weight = getattr(layer, f"{stem}_weight")
    groups = getattr(layer, f"{stem}_weight_scale")
    require_tensor(weight, (256, k // 16, n * 2), torch.int32, device, stem)
    require_tensor(groups, (256, k // 32, n), torch.float8_e8m0fnu, device, stem + "_scale")
    # Spatial permutation does not change the expert-wide min/max. Keep only
    # 256 FP32 normalizers. Both full-size tensors stay owned by SGLang.
    def expert_normalizers():
        exponents = groups.view(torch.uint8)
        lo, hi = torch.aminmax(exponents.flatten(1), dim=1)
        lo = lo.int()
        if ((hi.int() - lo > 11) | (hi > 254) | (lo > 249)).any().item():
            raise ValueError("Humming expert scale range needs the FP4 clamp rewrite")
        return torch.ldexp(torch.ones_like(lo, dtype=torch.float32), lo - 122)

    scales = packed_tensor(groups, "humming-expert-normalizers", expert_normalizers)
    return HummingProjection(weight, scales, groups)
