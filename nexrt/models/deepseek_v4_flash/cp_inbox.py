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

"""Indexer context-parallel inbox (kr_flash_longctx_h200 brief v8).

One NVLS-multicast symmetric buffer per TargetM8, shared by its 21 CSA layers: the ranks of
a CP group split a long row's keys, select each part's exact top 512 and publish the
candidates as tagged 64-bit words [score bits 32 | key 18 | tag 14] with one multimem store
per word; every rank of the group polls its own copy until every word of its group carries
the use's tag, then merges. Two planes alternate by use (a rank reuses a plane only after
it read every peer's words of the use in between). Per-row use counters live on the
device (no host reset between graph replays); a wait past its bound sets the sticky
status word (in TargetM8's status list) and the row's ids become -1.
The group size must stay fixed for the owner's lifetime. Production uses CP8.
"""

import torch
import torch.distributed as dist
from .shared_setup import symmetric_buffer
from .validation import require_current_device

SOURCES = 64  # (rank, part) slots a plane: 8 ranks x at most 8 parts a rank
ROWS, TOPK = 8, 512


class CpInbox:
    """Collectively constructed: every rank of the process group, the same arguments."""

    def __init__(self, device, process_group=None):
        self.group = dist.group.WORLD if process_group is None else process_group
        if dist.get_world_size(self.group) != 8:
            raise ValueError("the indexer CP inbox spans the eight TP ranks")
        self.device = torch.device(device)
        require_current_device(self.device)
        self.rank = dist.get_rank(self.group)
        self.inbox, self.handle = symmetric_buffer(
            2 * SOURCES * ROWS * TOPK, self.device, self.group
        )
        self.multicast = int(self.handle.multicast_ptr or 0)
        if not self.multicast:
            raise RuntimeError("the indexer CP inbox requires an NVLS multicast mapping")
        self.inbox.zero_()
        # uint32 bit patterns in int32 storage; device arithmetic wraps unsigned.
        # One increment per row per CSA layer selection, with no request reset.
        self.uses = torch.zeros((ROWS,), dtype=torch.int32, device=self.device)
        self.status = torch.zeros((1,), dtype=torch.int32, device=self.device)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
