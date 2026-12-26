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

"""All-rank worker/dispatch events; bookkeeping and readback outside timed spans."""

import collections, json, os, sys, time
from pathlib import Path

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[4])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import torch
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

if os.environ.get("NEXRT_EXPORT_WEIGHTS") == "1":
    from nexrt.models.deepseek_v4_flash.reproduce import sglang_owner

pending = collections.deque()
output = None
scratch = None
sequence = 0
active = None


def drain():
    while pending and pending[0]["done"].query():
        item = pending.popleft()
        meta = item["meta"]
        host = item["host"]
        meta.update(
            ms=item["begin"].elapsed_time(item["end"]),
            positions=host[0].tolist(),
            accepted=host[1].tolist(),
            next_positions=host[2].tolist(),
        )
        if "dispatch_begin" in item:
            meta["scheduler_gpu_ms"] = item["dispatch_begin"].elapsed_time(
                item["dispatch_end"]
            )
        output.write(json.dumps(meta) + "\n")
        output.flush()


if os.environ.get("BS2_EVENT_DIR"):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer

    original_decode = DSparkWorkerV2._forward_decode
    original_run_batch = Scheduler.run_batch
    original_forward = DraftBlockProposer._run_forward
    original_propose = DraftBlockProposer.propose

    def measured(self, batch, *args, **kwargs):
        if not len(batch.seq_lens):
            return original_decode(self, batch, *args, **kwargs)
        assert active is not None, "decode outside instrumented scheduler"
        active["prefix"] = batch.seq_lens
        active["meta"].update(
            rids=[r.rid for r in batch.reqs],
            bs=len(batch.seq_lens),
            M=int(self.verify_num_draft_tokens),
        )
        active["begin"].record()
        result = original_decode(self, batch, *args, **kwargs)
        active["end"].record()
        active["accepted"] = result.accept_lens
        active["next_positions"] = result.new_seq_lens
        active["meta"]["target_cuda_graph"] = bool(result.can_run_cuda_graph)
        return result

    def run_batch(self, batch, *args, **kwargs):
        global active, output, scratch, sequence
        if (
            batch.forward_mode.is_extend()
            or batch.is_extend_in_batch
            or batch.forward_mode.is_idle()
        ):
            return original_run_batch(self, batch, *args, **kwargs)
        if output is None:
            rank = torch.distributed.get_rank()
            root = Path(os.environ["BS2_EVENT_DIR"])
            root.mkdir(parents=True, exist_ok=True)
            output = (root / f"rank{rank}.jsonl").open("w", buffering=1)
            scratch = torch.empty(
                256 * 1024 * 1024, dtype=torch.uint8, device=batch.seq_lens.device
            )
        drain()
        item = {
            k: torch.cuda.Event(enable_timing=True)
            for k in ("begin", "end", "dispatch_begin", "dispatch_end", "done")
        }
        item["host"] = torch.empty(
            (3, len(batch.reqs)), dtype=torch.int64, pin_memory=True
        )
        item["meta"] = dict(
            sequence=sequence,
            cache=os.environ.get("BS2_CACHE", "hot"),
            monotonic_ns=time.monotonic_ns(),
        )
        sequence += 1
        active = item
        with torch.cuda.stream(self.forward_stream):
            if os.environ.get("BS2_CACHE") == "cold":
                scratch.zero_()
            item["dispatch_begin"].record()
        try:
            result = original_run_batch(self, batch, *args, **kwargs)
            item["dispatch_end"].record(self.forward_stream)
            assert "accepted" in item, "scheduler decode did not enter DSpark"
            with torch.cuda.stream(self.forward_stream):
                for row, key in enumerate(("prefix", "accepted", "next_positions")):
                    item["host"][row].copy_(item[key], non_blocking=True)
                item["done"].record()
            pending.append(item)
            return result
        finally:
            active = None

    def forward(self, *args, **kwargs):
        result = original_forward(self, *args, **kwargs)
        if active is not None:
            active["meta"]["draft_cuda_graph"] = bool(result.can_run_graph)
        return result

    def propose(self, *args, **kwargs):
        result = original_propose(self, *args, **kwargs)
        if active is not None:
            active["meta"]["proposal_folded"] = bool(result.folded)
        return result

    DSparkWorkerV2._forward_decode = measured
    Scheduler.run_batch = run_batch
    DraftBlockProposer._run_forward = forward
    DraftBlockProposer.propose = propose


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.plugins import load_plugins
    import sys

    load_plugins()
    run_server(prepare_server_args(sys.argv[1:]))
