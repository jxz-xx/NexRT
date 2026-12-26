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

"""Rail-Striped 1/8 RDMA Prefill Launcher for DeepSeek-V4.1-Flash-1017 PD Disaggregation.

Wraps 100% unmodified `sglang.launch_server` (`--disaggregation-mode prefill`) with a tiny,
zero-overhead hook on `CommonKVSender._prepare_send_indices` when `DSV41_RAIL_STRIPED_PD=1`
(default when invoked via `python -m nexrt.models.deepseek_v4_1_flash.launch_pd_prefill`):

  - Because DeepSeek-V4.1's MLA compressed KV (L2/L8/L14 r=2, L20 r=1) and MXFP4 Indexer K
    are 100% replicated across TP=8, standard 1:1 TP8 PD transfers 8/8 pages on every IB rail
    (8x redundant inter-node RDMA traffic!).
  - With `DSV41_RAIL_STRIPED_PD=1`, Prefill rank r in [0..7] sends ONLY its contiguous 1/8
    full-page stripe `[r * ceil(P/8), min(P, (r+1) * ceil(P/8)))` over rail `mlx5_r` to Decode
    rank r (preserving 1:1 rail affinity & contiguous Mooncake RDMA coalescing!).
  - Non-striped tiny states (40 target SWA + 3 draft SWA + 3 Ratio-2 pending + request_row +
    aux_data) pass through unmodified on all 8 ranks.
  - Decode (`python -m nexrt.models.deepseek_v4_1_flash.launch_pd_decode` with `DSV41_RAIL_STRIPED_PD=1`) converts
    each rank's local 1/8 V4 (584B) slice -> compact NVFP4 (288B) and broadcasts all 8 stripes
    simultaneously across TP=8 via hardware NVSwitch4 `multimem.st` (`NvlsStripedKvBroadcaster`).

Usage:
  DSV41_RAIL_STRIPED_PD=1 python -m nexrt.models.deepseek_v4_1_flash.launch_pd_prefill \\
    --model-path /path/to/DeepSeek-V4.1-Flash-1017 \\
    --trust-remote-code --tp-size 8 --ep-size 1 \\
    --attention-backend dsv4 --enable-decoder-swa-bounded-replay \\
    --speculative-algorithm DSPARK --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5 \\
    --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \\
    --disaggregation-bootstrap-port 8998 --host 0.0.0.0 --port 30000
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

logger = logging.getLogger("nexrt.models.deepseek_v4_1_flash.pd_prefill")


def install_dsv41_pd_prefill_hooks() -> None:
    """Install rail-striped 1/8 RDMA page-filter hook onto unmodified SGLang CommonKVSender."""
    if os.environ.get("DSV41_RAIL_STRIPED_PD", "1") != "1":
        return

    from sglang.srt.disaggregation.common.conn import CommonKVSender

    if getattr(CommonKVSender, "_dsv41_rail_striped_hooked", False):
        return
    CommonKVSender._dsv41_rail_striped_hooked = True

    orig_prepare = CommonKVSender._prepare_send_indices
    stats = {"reqs": 0, "orig_pages": 0, "sent_pages": 0}
    profile_pd = os.environ.get("DSV41_PROFILE_PD", "0") == "1"

    def _dsv41_rail_striped_prepare_send_indices(self, kv_indices, state_indices=None):
        kv_indices, index_slice, is_last_chunk, should_skip = orig_prepare(
            self, kv_indices, state_indices
        )
        if should_skip:
            return kv_indices, index_slice, is_last_chunk, True

        kv_mgr = self.kv_mgr
        attn_tp_size = int(getattr(kv_mgr, "attn_tp_size", 0))
        is_mla = bool(
            getattr(kv_mgr, "is_mla_backend", False)
            or getattr(kv_mgr, "is_hybrid_mla_backend", False)
        )
        total_pages = int(getattr(self, "num_kv_indices", 0))
        if (
            attn_tp_size == 8
            and is_mla
            and total_pages > 0
            and int(getattr(kv_mgr, "kv_shard_size", 1)) == 1
        ):
            rank = int(getattr(kv_mgr, "attn_tp_rank", 0))
            pages_per_rank = (total_pages + 7) // 8
            r_lo = rank * pages_per_rank
            r_hi = min(total_pages, r_lo + pages_per_rank)
            c_start = int(index_slice.start or 0)
            c_len = int(len(kv_indices))
            sub_lo = max(0, r_lo - c_start)
            sub_hi = min(c_len, r_hi - c_start)

            if sub_lo < sub_hi:
                kv_indices = kv_indices[sub_lo:sub_hi]
                index_slice = slice(c_start + sub_lo, c_start + sub_hi)
            else:
                kv_indices = kv_indices[:0]
                index_slice = slice(0, 0)

            if rank == 0:
                stats["orig_pages"] += c_len
                stats["sent_pages"] += int(len(kv_indices))
                if is_last_chunk:
                    stats["reqs"] += 1
                    if profile_pd or stats["reqs"] <= 4 or (stats["reqs"] % 16 == 0):
                        ratio = (
                            stats["orig_pages"] / max(1, stats["sent_pages"])
                        )
                        logger.info(
                            "[dsv41_flash PD Prefill Rail-Striped] reqs=%d total_pages=%d "
                            "rank0_sent=%d/%d pages (%.2fx cross-node RDMA reduction!)",
                            stats["reqs"],
                            total_pages,
                            stats["sent_pages"],
                            stats["orig_pages"],
                            ratio,
                        )

            # Skip non-final empty chunks cleanly; keep final chunk so state_indices + aux_data deliver!
            if len(kv_indices) == 0 and not is_last_chunk:
                return kv_indices, index_slice, is_last_chunk, True

        return kv_indices, index_slice, is_last_chunk, False

    CommonKVSender._prepare_send_indices = _dsv41_rail_striped_prepare_send_indices
    logger.info(
        "[dsv41_flash PD Prefill] Installed Rail-Striped 1/8 RDMA hook on CommonKVSender."
    )


def main(argv: Optional[list[str]] = None) -> None:
    os.environ["DSV41_PD_PREFILL_ACTIVE"] = "1"
    os.environ.setdefault("DSV41_RAIL_STRIPED_PD", "1")
    install_dsv41_pd_prefill_hooks()
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    cli_args = sys.argv[1:] if argv is None else list(argv)
    load_plugins()
    server_args = prepare_server_args(cli_args)
    run_server(server_args)


# Ensure spawned TP scheduler worker processes install the rail-striped hook on spawn!
if os.environ.get("DSV41_PD_PREFILL_ACTIVE") == "1":
    install_dsv41_pd_prefill_hooks()


if __name__ == "__main__":
    main()
