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

"""Zero-dependency exact step-by-step prefill seeder for DSparkV41Engine (populates all target + draft + Engram caches)."""

from __future__ import annotations

import ctypes
import torch
import torch.distributed as dist

from . import config as C
from .engine import DSparkV41Engine, KernelSuite, MoeKernelArgs, _check_rc


class PrefillRunner:
    """Runs exact M=1 steps from pos=0..L-1 directly into an existing DSparkV41Engine's KV/Engram/Draft caches!

    Because a single M=1 step takes ~2.5 ms on 8xH200, seeding 256 tokens takes ~0.6s and 1024 tokens ~2.5s
    with 100% kernel-identical KV/Compressor/Indexer/Engram/Draft state (no separate prefill math divergence).
    """

    def __init__(self, engine: DSparkV41Engine):
        self.engine = engine
        self.bs = engine.bs
        self.dev = engine.device
        self.rank = engine.rank
        # Reuse a tiny M=1 engine sharing the exact same weights & KV caches!
        self.m1 = DSparkV41Engine(
            engine.weights,
            batch_size=engine.bs,
            verify_width=1,
            max_seq_len=engine.max_seq_len,
            max_out_tokens=engine.max_out_tokens,
            group=engine.group,
        )
        # Alias all persistent KV caches & Engram history directly to target engine!
        self.m1.target_rings = engine.target_rings
        self.m1.ckv_data = engine.ckv_data
        self.m1.ckv_scale = engine.ckv_scale
        self.m1.ik_data = engine.ik_data
        self.m1.ik_scale = engine.ik_scale
        self.m1.pending_kv = engine.pending_kv
        self.m1.pending_sc = engine.pending_sc
        self.m1.draft_rings = engine.draft_rings
        self.m1.engram_history = engine.engram_history

        # Also allocate tiny M=1 draft-commit buffers so draft_rings[0..2] are populated at every prefill position!
        R = self.bs
        dev = self.dev
        self.main_q = torch.empty((R, 3 * C.HID), dtype=torch.uint8, device=dev)
        self.main_s = torch.empty((R, (3 * C.HID) // 32), dtype=torch.uint8, device=dev)
        self.main_bf16 = torch.empty((R, C.HID), dtype=torch.bfloat16, device=dev)
        self.main_x_q = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
        self.main_x_s = torch.empty((R, C.HID // 32), dtype=torch.uint8, device=dev)
        self.draft_commit_wkv = torch.empty((C.DRAFT_LAYERS, R, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.draft_kv_norms = torch.stack(
            [engine.weights.draft_layers[s].kv_norm for s in range(C.DRAFT_LAYERS)], dim=0
        ).contiguous()
        self.m1.has_draft = False  # we manually call taps+commit after each M=1 step

    def prefill(self, prompts: list[list[int]]) -> list[int]:
        """Prefill `prompts` (list of `bs` equal-length token ID lists) from pos=0..L-1.

        Returns the greedy first-predicted token ID for each request (anchor for position L),
        and leaves `engine.ctrl`, `engine.verify_ids` (slot 0 = anchor, plus initial draft proposals),
        and all 40 target + 4 compressed + 3 draft + Engram caches ready for DSpark decoding!
        """
        assert len(prompts) == self.bs
        L = len(prompts[0])
        assert all(len(p) == L for p in prompts)
        m1 = self.m1
        eng = self.engine
        mw = eng.weights
        tk = m1.tk
        stream = torch.cuda.current_stream(self.dev)
        ms = stream.cuda_stream

        # Zero all KV caches & Engram history
        eng.target_rings.zero_()
        eng.ckv_data.zero_()
        eng.ckv_scale.zero_()
        eng.ik_data.zero_()
        eng.ik_scale.zero_()
        eng.pending_kv.zero_()
        eng.pending_sc.fill_(float("-inf"))
        eng.draft_rings.zero_()
        pad_c = mw.engram_meta["pad_compressed_id"] if mw.engram_meta else 0
        eng.engram_history.fill_(pad_c)

        m1.ctrl.zero_()
        m1.ctrl[:, 3] = L + 16
        m1.ctrl[:, 7] = 1
        m1.ctrl[:, 8] = C.EOS_ID
        m1.ctrl[:, 9] = 1
        m1.ctrl[:, 10] = eng.max_seq_len
        m1.ctrl[:, 12] = eng.max_out_tokens

        # Temporarily enable tap writes inside m1._enqueue_round by overriding has_draft only for tap capture?
        # Even simpler: run step-by-step and save L37/38/39 taps inside m1 using a small flag!
        m1._capture_taps_only = True

        # Wait: let's check if engine._enqueue_round writes taps when has_draft is False:
        # In engine.py line 540: `if self.has_draft and ((l + 1) in C.DSPARK_TARGET_LAYERS):`.
        # We'll support `getattr(self, "_capture_taps_only", False)` cleanly in engine.py!
        prompt_t = torch.tensor(prompts, dtype=torch.int64, device=self.dev)  # [bs, L]
        for pos in range(L):
            m1.ctrl[:, 0] = pos
            m1.ctrl[:, 2] = 0
            m1.ctrl[:, 4] = 0
            m1.verify_ids.copy_(prompt_t[:, pos])
            m1._enqueue_round(stream)
            # Commit draft KV for `pos` using freshly captured m1.t_taps[0..2]!
            m1.ctrl[:, 0] = pos
            m1.ctrl[:, 14] = pos
            m1.ctrl[:, 5] = 1  # accept_len = 1
            _check_rc(
                tk.dspark.TargetTapsQuant15360(
                    m1.t_taps[0].data_ptr(), m1.t_taps[1].data_ptr(), m1.t_taps[2].data_ptr(),
                    self.main_q.data_ptr(), self.main_s.data_ptr(), ms,
                ),
                "Prefill TargetTapsQuant15360",
            )
            _check_rc(
                tk.fp8.DenseK32(
                    self.main_q.data_ptr(), self.main_s.data_ptr(),
                    mw.main_proj_w.data_ptr(), mw.main_proj_s.data_ptr(),
                    0, self.main_bf16.data_ptr(), 0, C.HID, 3 * C.HID, 1, 0, ms,
                ),
                "Prefill DenseK32(main_proj)",
            )
            _check_rc(
                tk.mhc.RmsQuant5120(
                    self.main_bf16.data_ptr(), 0, 0, mw.main_norm.data_ptr(),
                    0, self.main_x_q.data_ptr(), self.main_x_s.data_ptr(), 0, 0, 1, ms,
                ),
                "Prefill RmsQuant5120(main_norm)",
            )
            for s_idx in range(C.DRAFT_LAYERS):
                dlw = mw.draft_layers[s_idx]
                _check_rc(
                    tk.fp8.DenseK32(
                        self.main_x_q.data_ptr(), self.main_x_s.data_ptr(),
                        dlw.wkv_w.data_ptr(), dlw.wkv_s.data_ptr(),
                        m1.t_split_parts.data_ptr(), self.draft_commit_wkv[s_idx].data_ptr(), 0,
                        C.HEAD_DIM, C.HID, 4, 0, ms,
                    ),
                    f"Prefill DenseK32(mtp.{s_idx}.wkv)",
                )
            _check_rc(
                tk.dspark.CommitDraftKV(
                    m1.ctrl.data_ptr(), self.draft_commit_wkv.data_ptr(),
                    self.draft_kv_norms.data_ptr(), m1.win_freqs.data_ptr(),
                    eng.draft_rings.data_ptr(), ms,
                ),
                "Prefill CommitDraftKV",
            )
        stream.synchronize()
        first_preds = m1.target_pred_out.cpu().tolist()

        # Seed target engine at seq_len = L with anchor = first_preds!
        eng.ctrl.zero_()
        eng.ctrl[:, 0] = L
        for b in range(self.bs):
            eng.ctrl[b, 1] = first_preds[b]
        eng.ctrl[:, 3] = 64
        eng.ctrl[:, 7] = 0  # natural greedy acceptance!
        eng.ctrl[:, 8] = C.EOS_ID
        eng.ctrl[:, 9] = 1
        eng.ctrl[:, 10] = eng.max_seq_len
        eng.ctrl[:, 12] = eng.max_out_tokens
        eng.seq_lens.fill_(L)
        # Seed initial verify_ids: slot 0 = first_preds[b], slots 1..M-1 = NOISE (first round accepts 1, then draft proposes!)
        vids = []
        for b in range(self.bs):
            vids.append(first_preds[b])
            for _ in range(1, eng.M):
                vids.append(C.DSPARK_NOISE_ID)
        eng.verify_ids.copy_(torch.tensor(vids, dtype=torch.int64, device=self.dev))
        if eng.tree_mode:
            eng.reset_tree_state()
        dist.barrier(group=eng.group)
        return first_preds
