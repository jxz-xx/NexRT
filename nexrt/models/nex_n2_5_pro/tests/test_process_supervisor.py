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

"""Host-only validation of single-node TP worker environment setup."""

import os

import pytest

from nexrt.models.nex_n2_5_pro.sglang_prefill.process_supervisor import torchrun_rank


def test_plain_python_requires_torchrun(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.setenv("SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE", "custom://")
    with pytest.raises(ValueError, match="torchrun --standalone --nproc-per-node=8"):
        torchrun_rank(8)
    assert os.environ["SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"] == "custom://"


@pytest.mark.parametrize("rank", range(8))
def test_torchrun_uses_the_existing_rank_and_store(monkeypatch, rank):
    for key, value in dict(LOCAL_RANK=rank, RANK=rank, WORLD_SIZE=8, LOCAL_WORLD_SIZE=8).items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE", raising=False)
    assert torchrun_rank(8) == rank
    assert os.environ["SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE"] == "env://"


@pytest.mark.parametrize(
    "override",
    [
        {"WORLD_SIZE": 16},
        {"LOCAL_WORLD_SIZE": 4},
        {"RANK": 8},
        {"LOCAL_RANK": 8},
    ],
)
def test_rejects_incompatible_worker_groups(monkeypatch, override):
    values = dict(LOCAL_RANK=0, RANK=0, WORLD_SIZE=8, LOCAL_WORLD_SIZE=8)
    values.update(override)
    for key, value in values.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE", raising=False)
    with pytest.raises(ValueError, match="one node with 8"):
        torchrun_rank(8)
    assert "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE" not in os.environ
