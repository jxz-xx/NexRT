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

"""Validate graph-owned tensor contracts before launching CUDA."""

import torch


def require_current_device(device):
    if device.type != "cuda" or device.index != torch.cuda.current_device():
        raise ValueError(
            "call torch.cuda.set_device(tensor.device) before constructing or launching this unit"
        )


def require_tensor(
    t: torch.Tensor, shape: tuple, dtype: torch.dtype, device: torch.device, name: str
) -> None:
    if (
        tuple(t.shape) != shape
        or t.dtype != dtype
        or t.device != device
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous {dtype} {shape} on {device}; "
            f"got {t.dtype} {tuple(t.shape)} on {t.device}"
        )
