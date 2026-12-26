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

"""Replay BS4 M6 HCA with changing positions/EOS and compare to the rectangular grid."""
import ctypes as ct
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from nexrt.models.deepseek_v4_flash.attention import Args, library


def reference(positions, done):
    rows = []
    for pos, finished in zip(positions, done):
        for offset in range(1, 7):
            visible = pos + offset
            window = (min(128, visible) + 63) // 64
            compressed = (max(1, visible // 128) + 63) // 64
            rows.append(0 if finished else window + compressed)
    width = max(1, (sum(n + 5 for n in rows if n) + 131) // 132)
    first = width
    counts, tasks = [], []
    for query, blocks in enumerate(rows):
        left, split, room = blocks, 0, first
        while left:
            tasks.append([query, split, first, width])
            used = min(left, room)
            room -= used
            left -= used
            split += 1
            if left:
                room = width
        if blocks:
            first = room - 5 if room > 5 else width
        counts.append(split)
    return counts, tasks


def main():
    device = torch.device('cuda', torch.cuda.current_device())
    torch.manual_seed(42)
    lib = library(6, batch_size=4)
    assert lib.AttentionConfigure() == 0
    plan = torch.empty(lib.AttentionHcaPlanBytes(), dtype=torch.uint8, device=device)
    positions = torch.zeros(4, dtype=torch.int64, device=device)
    done = torch.zeros_like(positions)
    capacity = 2050
    tiles = (128 + capacity + 63) // 64
    freq = torch.randn(262400, 32, 2, device=device)
    retained = []
    plain, packed = (Args * 4)(), (Args * 4)()
    for r in range(4):
        a = plain[r]
        a.capacity, a.ratio = capacity, 128
        a.position, a.done, a.freq = positions[r].data_ptr(), done[r].data_ptr(), freq.data_ptr()
        for name, dims, dtype in [
            ('q', (6, 8, 512), torch.bfloat16), ('window', (134, 512), torch.bfloat16),
            ('cache', (capacity, 512), torch.bfloat16), ('sink', (8,), torch.float32),
        ]:
            value = torch.randn(dims, dtype=dtype, device=device)
            retained.append(value)
            setattr(a, name, value.data_ptr())
        packed[r] = a
        packed[r].hca_plan = plan.data_ptr()
    outputs = []
    for arguments in (plain, packed):
        group = []
        for a in arguments:
            values = [torch.empty(dims, dtype=dtype, device=device) for dims, dtype in (
                ((6, 8, 512), torch.bfloat16), ((6, tiles, 8), torch.float32),
                ((6, tiles, 8, 512), torch.float32))]
            for name, value in zip(('output', 'partial_lse', 'partial_o'), values):
                setattr(a, name, value.data_ptr())
            group.append(values)
        outputs.append(group)

    graphs = []
    for args, stages in ((plain, (3,)), (packed, (9, 3))):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for stage in stages:
                rc = lib.AttentionStage(args, stage, torch.cuda.current_stream().cuda_stream)
                assert rc == 0, (stage, rc)
        graphs.append(graph)

    # Include current-round cache publication, a K64 transition, carry between
    # queries, and a rectangular capacity much larger than the live prefix.
    lengths = ((262144, 262144, 262144, 262144), (262142, 131071, 8190, 63),
               (0, 126, 8189, 262270), (241573, 27493, 189084, 189710),
               (221310, 221311, 221311, 221311))
    tested, largest = 0, 0
    for ps, mask in itertools.product(lengths, range(16)):
        inactive = [bool(mask & (1 << r)) for r in range(4)]
        positions.copy_(torch.tensor(ps))
        done.copy_(torch.tensor(inactive))
        for group, poison in zip(outputs, (23., -17.)):
            for tensors in group:
                for tensor in tensors:
                    tensor.fill_(poison)
        for graph in graphs:
            graph.replay()
        counts, tasks = reference(ps, inactive)
        words = plan.view(torch.int32).cpu()
        assert words[0].item() == len(tasks) and words[1:25].tolist() == counts
        # int4 alignment places work at byte 112.
        assert words[28:28+4*len(tasks)].view(-1, 4).tolist() == tasks
        for r in range(4):
            a, b = outputs[0][r], outputs[1][r]
            assert torch.equal(a[0], b[0]), (ps, mask, r, 'output')
            if inactive[r]:
                assert torch.count_nonzero(b[0]).item() == 0
            for row, count in enumerate(counts[r*6:r*6+6]):
                if count:
                    for before, after in zip(a[1:], b[1:]):
                        assert torch.equal(before[row, :count], after[row, :count]), (ps, mask, r, row)
        tested += 1
        largest = max(largest, len(tasks))
    assert largest > 132, 'exercise a CTA processing a second task'
    print(json.dumps(dict(cases=tested, eos_masks=16, largest_worklist=largest,
                          exact_partial_lse=True, exact_partial_o=True, exact_output=True)))


if __name__ == '__main__':
    main()
