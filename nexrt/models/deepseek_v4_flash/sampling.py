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

"""DSpark sampling configuration and graph-owned probability/rejection buffers."""

import ctypes as ct
import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist
from .cuda_build import build_library
from .validation import require_current_device, require_tensor


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: int = 42

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0,1]")
        if not math.isfinite(self.min_p) or not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0,1]")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k not in range(1, 129281)
            and self.top_k != -1
        ):
            raise ValueError("top_k must be -1 or an integer in [1,129280]")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("seed must be an integer in [0,2**63)")

    @property
    def greedy(self):
        return self.temperature < 1e-6 or self.top_k == 1


def greedy_batch(config, batch_size):
    if config is None:
        return True
    if isinstance(config, SamplingConfig):
        return config.greedy
    return (batch_size in (2, 3, 4) and isinstance(config, (tuple, list)) and len(config) == batch_size
            and all(isinstance(owner, SamplingConfig) and owner.greedy for owner in config))


@lru_cache(None)
def library(rows=8, batch_size=1):
    lib = ct.CDLL(str(build_library("dspark_sampling.cu", rows=rows, batch_size=batch_size)))
    lib.DsparkSortBytes.argtypes = []
    lib.DsparkSortBytes.restype = ct.c_size_t
    lib.DsparkSampleInit.argtypes = [ct.c_void_p] * 3
    lib.DsparkSampleInit.restype = ct.c_int
    lib.DsparkProbabilities.argtypes = [ct.c_void_p] * 13 + [ct.c_size_t, ct.c_void_p]
    lib.DsparkProbabilities.restype = ct.c_int
    lib.DsparkSampleAccept.argtypes = [ct.c_void_p] * 13
    lib.DsparkSampleAccept.restype = ct.c_int
    return lib


class StochasticVerifyM8:
    """Full vocabulary, joint nucleus/top-k, optional min-p; classical rejection.

    Each accepted proposal is drawn from q. At rejection the correction is
    drawn from normalized max(p-q,0), and an all-accepted round samples the
    final target row. RNG state is the GPU round counter. The draft uses the
    SGLang Philox stream; rejection uses a separate deterministic domain.
    """

    def __init__(self, device, config, process_group=None, *, rows=8):
        self.rows = rows
        if config.greedy:
            raise ValueError("greedy requests use GreedyVerifyM8")
        self.device = torch.device(device)
        require_current_device(self.device)
        self.config, self.group = config, process_group
        self.lib = library(rows)
        self.params = torch.tensor(
            [
                config.temperature,
                config.top_p,
                129280 if config.top_k == -1 else config.top_k,
                config.min_p,
                max(config.temperature, 1e-5),
            ],
            dtype=torch.float32,
            device=self.device,
        )
        if (
            not torch.isfinite(self.params).all().item()
            or self.params[0].item() <= 0
            or self.params[1].item() <= 0
        ):
            raise ValueError("sampling parameters must fit float32")
        self.seed = torch.tensor([config.seed], dtype=torch.int64, device=self.device)

        def empty(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.ids = empty((8, 129280), torch.int32)
        self.offsets = empty((9,), torch.int32)
        self.sorted = empty((8, 129280))
        self.sorted_ids = empty((8, 129280), torch.int32)
        self.cdf = empty((8, 129280))
        self.prefix = empty((8, 127))
        self.sums = empty((8,))
        self.probabilities = empty((8, 129280))
        self.totals = empty((8, 127))
        self.draft_shards = empty((8 * (rows - 1), 16160))
        self.stats = empty((rows - 1, 127, 2))
        self.lse = empty((rows - 1, 2))
        self.partial = empty((8, 127, 4))
        self.workspace_bytes = self.lib.DsparkSortBytes()
        if not self.workspace_bytes:
            raise RuntimeError("CUB sampling workspace query failed")
        self.workspace = empty((self.workspace_bytes,), torch.uint8)
        self._call("DsparkSampleInit", (self.ids, self.offsets))

    def _call(self, name, tensors, *scalars):
        require_current_device(self.device)
        rc = getattr(self.lib, name)(
            *(ct.c_void_p(t.data_ptr()) for t in tensors),
            *scalars,
            ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream),
        )
        if rc:
            raise RuntimeError(f"{name}: CUDA error {rc}")

    def prepare_probabilities(self, logits, status):
        require_tensor(
            logits, (8, 129280), torch.float32, self.device, "target sampling logits"
        )
        self._call(
            "DsparkProbabilities",
            (
                logits,
                self.params,
                self.ids,
                self.offsets,
                self.sorted,
                self.sorted_ids,
                self.cdf,
                self.prefix,
                self.sums,
                self.probabilities,
                self.totals,
                status,
                self.workspace,
            ),
            self.workspace_bytes,
        )
        return self.probabilities

    def __call__(self, logits, corrected, control, ids, sampled, count, status):
        self.prepare_probabilities(logits, status)
        if self.rows > 1:
            dist.all_gather_into_tensor(self.draft_shards, corrected, group=self.group)
        self._call(
            "DsparkSampleAccept",
            (
                self.probabilities,
                self.draft_shards,
                self.params,
                self.seed,
                control,
                ids,
                self.stats,
                self.lse,
                self.partial,
                sampled,
                count,
                status,
            ),
        )
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=self.group)
        return count
