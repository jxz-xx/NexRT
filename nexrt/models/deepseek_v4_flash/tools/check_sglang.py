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

"""Error metrics used by both SGLang fixture gates."""
from typing import Any

import torch

def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    a, b = actual.float(), expected.float()
    diff = a - b
    return {
        "relative_l2": (diff.norm() / b.norm().clamp_min(1e-20)).item(),
        "max_error_over_rms": (
            diff.abs().max() / b.square().mean().sqrt().clamp_min(1e-20)
        ).item(),
        "max_abs": diff.abs().max().item(),
        "max_over_peak": (diff.abs().max() / b.abs().max().clamp_min(1e-20)).item(),
        "per_row_relative_l2": (
            diff.flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-20)
        ).tolist(),
        "cosine": torch.nn.functional.cosine_similarity(
            a.flatten(), b.flatten(), dim=0
        ).item(),
        "finite": bool(torch.isfinite(actual).all()),
    }
