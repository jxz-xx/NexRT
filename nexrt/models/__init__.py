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

"""Model-specific CUDA Graph decode backends shipped with NexRT.

Each backend lives in its own isolated subpackage with custom SM90a CUDA kernels
and is imported lazily so CPU-only tooling never triggers Torch or CUDA loading.
"""

SUPPORTED_MODELS = (
    "nex_n2_5_pro",
    "qwen3_5_35b_a3b",
    "deepseek_v4_flash",
    "deepseek_v4_1_flash",
)

__all__ = ["SUPPORTED_MODELS"]
