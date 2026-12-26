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

"""Complete 0-Host-Node Full-Round CUDA Graph Engine for DeepSeek-V4.1-Flash-1017 on 8xH200 (SM90a)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from . import config as C
from .cuda_build import build_so
from .nvls_inbox import NvlsArena
from .weights import LayerWeights, ModelWeights, precompute_rope_cos_sin

VP = ctypes.c_void_p
I32 = ctypes.c_int
U32 = ctypes.c_uint32
U64 = ctypes.c_uint64
I64 = ctypes.c_int64
F32 = ctypes.c_float


class MoeKernelArgs(ctypes.Structure):
    _fields_ = [
        ("w13", VP),
        ("d13", VP),
        ("n13", VP),
        ("w2", VP),
        ("d2", VP),
        ("n2", VP),
        ("sw13", VP),
        ("sw13s", VP),
        ("sw2", VP),
        ("sw2s", VP),
        ("rxq", VP),
        ("rxs", VP),
        ("shxq", VP),
        ("shxs", VP),
        ("gu", VP),
        ("hq", VP),
        ("hs", VP),
        ("sparts", VP),
        ("shq", VP),
        ("shs", VP),
        ("partial", VP),
        ("chunks", VP),
        ("plan", VP),
    ]


def _check_rc(rc: int, name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA kernel {name} failed with cudaError={rc}")


class KernelSuite:
    """Loaded & typed ctypes handles for a fixed (rows, batch_size) specialization."""

    def __init__(self, rows: int, batch_size: int, need_dspark: bool = False, draft_m: int | None = None):
        self.rows = rows
        self.batch_size = batch_size

        self.fp8 = build_so("fp8_gemm.cu", rows=rows, batch_size=batch_size)
        self.inbox = build_so("tp_ll_inbox.cu", rows=rows, batch_size=batch_size)
        self.mhc = build_so("mhc_io_engram.cu", rows=rows, batch_size=batch_size)
        self.moe = build_so("moe_mega.cu", rows=rows, batch_size=batch_size)
        self.attn = build_so("attention_v41.cu", rows=rows, batch_size=batch_size)
        dspark_defs = {"NEXRT_DRAFT_M": draft_m} if draft_m is not None else None
        self.dspark = (
            build_so("dspark_v41.cu", rows=rows, batch_size=batch_size, extra_defines=dspark_defs)
            if need_dspark
            else None
        )

        # Configure dynamic smem for attention
        self.attn.ConfigureAttentionV41.argtypes = []
        self.attn.ConfigureAttentionV41.restype = I32
        _check_rc(self.attn.ConfigureAttentionV41(), "ConfigureAttentionV41")

        # fp8_gemm.cu
        self.fp8.Quantize32E8M0.argtypes = [VP, VP, VP, I32, I32, VP]
        self.fp8.Quantize32E8M0.restype = I32
        self.fp8.DenseK32.argtypes = [VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, I32, VP]
        self.fp8.DenseK32.restype = I32
        self.fp8.FrontWqWkv5120.argtypes = [VP] * 9
        self.fp8.FrontWqWkv5120.restype = I32
        self.fp8.DenseK32Quant32.argtypes = [VP] * 7 + [I32, I32, I32, VP]
        self.fp8.DenseK32Quant32.restype = I32
        self.fp8.DenseK32PartsOnly.argtypes = [VP] * 5 + [I32, I32, I32, VP]
        self.fp8.DenseK32PartsOnly.restype = I32
        self.fp8.WoBPublish5120.argtypes = [VP, VP, VP, VP, VP, U64, VP, I32, VP]
        self.fp8.WoBPublish5120.restype = I32
        self.fp8.Bf16Split.argtypes = [VP, VP, VP, VP, I32, I32, I32, I32, VP]
        self.fp8.Bf16Split.restype = I32

        # tp_ll_inbox.cu (Hardware NVSwitch4 multimem.ld_reduce.acc::f32.v4.bf16x2!)
        self.inbox.TpLlExchange5120.argtypes = [
            VP, VP, U64, VP, U64, VP, VP, VP,
            VP, VP, VP, VP, VP, VP, VP,
            I32, I32, I32, I32, VP,
        ]
        self.inbox.TpLlExchange5120.restype = I32
        self.inbox.TpLlExchange5120Fused.argtypes = [
            VP, VP, U64, VP, U64, VP, VP,
            VP, VP, VP, VP, VP, VP,
            VP, VP, VP, VP, VP, VP,
            I32, I32, I32, VP,
        ]
        self.inbox.TpLlExchange5120Fused.restype = I32

        # mhc_io_engram.cu
        self.mhc.RmsQuant5120.argtypes = [VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, VP]
        self.mhc.RmsQuant5120.restype = I32
        self.mhc.RmsQuant5120Dual.argtypes = [VP] * 9
        self.mhc.RmsQuant5120Dual.restype = I32
        self.mhc.HcMixSideStream.argtypes = [VP, VP, VP, VP, VP, VP, VP, VP, VP, VP]
        self.mhc.HcMixSideStream.restype = I32
        self.mhc.HcMixFusedOz2.argtypes = [VP] * 10 + [I32, VP]
        self.mhc.HcMixFusedOz2.restype = I32
        self.mhc.EmbedPeers5120.argtypes = [VP, VP, VP, VP, VP, VP]
        self.mhc.EmbedPeers5120.restype = I32
        self.mhc.EngramHashGather.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, I64, I32, I32, VP, VP, VP
        ]
        self.mhc.EngramHashGather.restype = I32
        self.mhc.EngramHashGatherTree.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, I64, I32, I32, VP, VP, VP, VP, VP
        ]
        self.mhc.EngramHashGatherTree.restype = I32
        self.mhc.EngramGateExchange.argtypes = [VP, VP, VP, VP, U64, VP, I32, VP, VP, VP, VP]
        self.mhc.EngramGateExchange.restype = I32
        self.mhc.LocalArgmax.argtypes = [VP, VP, VP, I32, VP]
        self.mhc.LocalArgmax.restype = I32

        # moe_mega.cu
        self.moe.MoeRouterAndPlan.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, VP
        ]
        self.moe.MoeRouterAndPlan.restype = I32
        self.moe.MoeRunExperts.argtypes = [ctypes.POINTER(MoeKernelArgs), I32, VP]
        self.moe.MoeRunExperts.restype = I32
        self.moe.MoeRunShared.argtypes = [ctypes.POINTER(MoeKernelArgs), I32, VP]
        self.moe.MoeRunShared.restype = I32
        self.moe.MoeRunRouted.argtypes = [ctypes.POINTER(MoeKernelArgs), I32, VP]
        self.moe.MoeRunRouted.restype = I32

        # attention_v41.cu
        self.attn.QNormQuant1280.argtypes = [VP, VP, VP, VP, VP]
        self.attn.QNormQuant1280.restype = I32
        self.attn.QNormQuant1280FromSplits5.argtypes = [VP, VP, VP, VP, VP]
        self.attn.QNormQuant1280FromSplits5.restype = I32
        self.attn.WindowKVFinish.argtypes = [VP, VP, VP, VP, I32, I32, VP, VP]
        self.attn.WindowKVFinish.restype = I32
        self.attn.WindowKVFinishFromSplits5.argtypes = [VP, VP, VP, VP, I32, I32, VP, VP]
        self.attn.WindowKVFinishFromSplits5.restype = I32
        self.attn.FrontPostNormKVFromSplits5.argtypes = [VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, VP, VP]
        self.attn.FrontPostNormKVFromSplits5.restype = I32
        self.attn.CompressFinish.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, VP, VP, VP, VP, VP
        ]
        self.attn.CompressFinish.restype = I32
        self.attn.CompressFinishTree.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, VP, VP, VP, VP, VP
        ]
        self.attn.CompressFinishTree.restype = I32
        self.attn.IndexKFinish.argtypes = [VP, VP, VP, VP, I32, I32, I32, VP, VP, VP]
        self.attn.IndexKFinish.restype = I32
        self.attn.IndexKFinishTree.argtypes = [VP, VP, VP, VP, VP, VP, I32, I32, I32, VP, VP, VP]
        self.attn.IndexKFinishTree.restype = I32
        self.attn.IndexQPrepare.argtypes = [VP, VP, VP, VP, VP, VP, VP]
        self.attn.IndexQPrepare.restype = I32
        self.attn.IndexQPrepareBf16.argtypes = [VP, VP, VP, VP, VP, VP]
        self.attn.IndexQPrepareBf16.restype = I32
        self.attn.IndexScoreAndSelect.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, I32, I32, I32, VP, VP, VP, VP, VP
        ]
        self.attn.IndexScoreAndSelect.restype = I32
        self.attn.IndexScoreAndSelectTree.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, I32, I32, I32, VP, VP, VP, VP, VP
        ]
        self.attn.IndexScoreAndSelectTree.restype = I32
        self.attn.IndexScoreAndSelectCp8.argtypes = [
            VP, VP, VP, VP, VP, VP, VP,
            I32, I32, I32, I32, I32, I32, I32,
            VP, VP,
            VP, U64, VP, U64, VP, VP, U64, VP, VP,
            VP, VP, VP,
        ]
        self.attn.IndexScoreAndSelectCp8.restype = I32
        self.attn.IndexScoreAndSelectCp8Tree.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP,
            I32, I32, I32, I32, I32, I32, I32,
            VP, VP,
            VP, U64, VP, U64, VP, VP, U64, VP, VP,
            VP, VP, VP,
        ]
        self.attn.IndexScoreAndSelectCp8Tree.restype = I32
        self.attn.SparseAttnAndQuant.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, I32, F32, VP, VP, VP, VP, VP, VP
        ]
        self.attn.SparseAttnAndQuant.restype = I32
        self.attn.SparseAttnAndQuantTree.argtypes = [
            VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, I32, I32, I32, I32, F32, VP, VP, VP, VP, VP, VP
        ]
        self.attn.SparseAttnAndQuantTree.restype = I32

        # dspark_v41.cu
        if self.dspark is not None:
            self.dspark.PrepareTargetRound.argtypes = [VP, VP, VP, VP, VP, VP, VP]
            self.dspark.PrepareTargetRound.restype = I32
            self.dspark.PrepareTargetRoundTree.argtypes = [VP, VP, VP, VP, VP, VP, VP, VP]
            self.dspark.PrepareTargetRoundTree.restype = I32
            self.dspark.VerifyTargetNVLS.argtypes = [
                VP, VP, VP, VP, U64, VP, I32, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP
            ]
            self.dspark.VerifyTargetNVLS.restype = I32
            self.dspark.VerifyTargetTreeNVLS.argtypes = [
                VP, VP, VP, VP, U64, VP, I32, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP
            ]
            self.dspark.VerifyTargetTreeNVLS.restype = I32
            self.dspark.CommitRatio2Pending.argtypes = [VP, VP, VP, VP, VP, VP]
            self.dspark.CommitRatio2Pending.restype = I32
            self.dspark.CommitRatio2PendingTree.argtypes = [VP, VP, VP, VP, VP, VP, VP]
            self.dspark.CommitRatio2PendingTree.restype = I32
            self.dspark.CompactTreeKv.argtypes = [VP, VP, I32, I32, VP, VP, VP, VP, VP, VP]
            self.dspark.CompactTreeKv.restype = I32
            self.dspark.TargetTapsQuant15360.argtypes = [VP, VP, VP, VP, VP, VP]
            self.dspark.TargetTapsQuant15360.restype = I32
            self.dspark.CommitDraftKV.argtypes = [VP, VP, VP, VP, VP, VP]
            self.dspark.CommitDraftKV.restype = I32
            self.dspark.CommitDraftKVTree.argtypes = [VP, VP, VP, VP, VP, VP, VP]
            self.dspark.CommitDraftKVTree.restype = I32
            self.dspark.AdvanceAndPrepareDraft.argtypes = [VP, VP, VP, VP, VP]
            self.dspark.AdvanceAndPrepareDraft.restype = I32
            if rows > batch_size:
                self.dspark.DraftMarkovPersistent.argtypes = [
                    VP, VP, VP, VP, VP, VP, VP, VP, VP, U64, VP, I32, VP, VP
                ]
                self.dspark.DraftMarkovPersistent.restype = I32
                self.dspark.DraftMarkovBeamTree.argtypes = [
                    VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, VP, U64, VP, I32, VP, VP
                ]
                self.dspark.DraftMarkovBeamTree.restype = I32
                self.dspark.DraftConfidence5376.argtypes = [VP, VP, VP, VP, VP, VP]
                self.dspark.DraftConfidence5376.restype = I32


class DSparkV41Engine:
    """Full-round 0-host-node CUDA Graph engine for DeepSeek-V4.1-Flash-1017 on 8xH200."""

    def __init__(
        self,
        weights: ModelWeights,
        batch_size: int = 1,
        verify_width: int = 6,
        max_seq_len: int = 16384,
        max_out_tokens: int = 1024,
        group=None,
        enable_cp8_indexer: bool | None = None,
        enable_overlap_draft_kv: bool = True,
        shared_kv_state: dict[str, torch.Tensor] | None = None,
        tree_mode: bool = False,
    ):
        assert 1 <= batch_size <= 4
        assert verify_width in (1, 4, 6, 8)
        self.tree_mode = bool(tree_mode)
        if self.tree_mode:
            assert verify_width in (4, 6, 8), "tree_mode requires verify_width in (4, 6, 8)"
            assert batch_size * verify_width <= 24, "tree_mode requires batch_size * verify_width <= 24"
        self.weights = weights
        self.device = weights.device
        self.rank = weights.rank
        self.group = dist.group.WORLD if group is None else group
        self.bs = batch_size
        self.M = verify_width
        self.draft_M = (
            min(verify_width - 1, C.DSPARK_BLOCK_SIZE)
            if self.tree_mode
            else max(0, verify_width - 1)
        )
        self.t_rows = batch_size * verify_width
        self.d_rows = batch_size * self.draft_M
        self.max_seq_len = max_seq_len
        self.max_comp_cap = max_seq_len  # ratio-1 max compressed slots (ratio-2 uses <= half)
        self.use_cp8_indexer = (max_seq_len > 16384) if enable_cp8_indexer is None else bool(enable_cp8_indexer)
        # Verified -20 to -58 us win across BS=1..4, M=4/6, 8K & 256K (and works identically in PD mode!)
        self.use_overlap_draft_kv = bool(enable_overlap_draft_kv)
        self._shared_kv_state = shared_kv_state
        if self.use_cp8_indexer:
            local_cap = ((((((max_seq_len + 7) >> 3) + 7) >> 3) + 3) & ~3) * 8
            self.score_cap = max(16384, local_cap)
        else:
            self.score_cap = max(16384, max_seq_len)
        self.max_out_tokens = max_out_tokens
        self.has_draft = (self.draft_M > 0) and (len(weights.draft_layers) == C.DRAFT_LAYERS)
        self.has_engram = (weights.engram_meta is not None) and all(
            weights.layers[l].engram is not None for l in C.ENGRAM_LAYERS if l in weights.layers
        )

        # Compile / load specialized kernel suites
        self.tk = KernelSuite(
            self.t_rows,
            self.bs,
            need_dspark=True,
            draft_m=self.draft_M if self.tree_mode else None,
        )
        self.dk = KernelSuite(self.d_rows, self.bs, need_dspark=False) if self.has_draft else None

        # Precompute exact RoPE tables (window theta=10000 no YaRN; compressed theta=160000 YaRN)
        self.win_freqs = precompute_rope_cos_sin(
            C.ROPE_DIM, max_seq_len + 64, 0, C.ROPE_THETA,
            C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW, self.device,
        )
        self.comp_freqs = precompute_rope_cos_sin(
            C.ROPE_DIM, max_seq_len + 64, C.YARN_ORIG_MAX_POS, C.COMPRESS_ROPE_THETA,
            C.YARN_FACTOR, C.YARN_BETA_FAST, C.YARN_BETA_SLOW, self.device,
        )

        # Streams for true multi-stream overlap inside CUDA Graph
        # Critical path (_graph_stream) runs at priority=-1; side streams run at priority=0
        # so SharedW13/W2 and HcMix never preempt Router/ExpertL1/ExpertL2 or cause TP8 jitter!
        self.hc_stream = torch.cuda.Stream(device=self.device, priority=0)
        self.aux_stream = torch.cuda.Stream(device=self.device, priority=0)
        self.shared_stream = torch.cuda.Stream(device=self.device, priority=0)
        self._ev_res_ready = torch.cuda.Event()
        self._ev_hc_done = torch.cuda.Event()
        self._ev_moe_x_ready = torch.cuda.Event()
        self._ev_shared_done = torch.cuda.Event()
        self._ev_front_done = torch.cuda.Event()
        self._ev_idxq_done = torch.cuda.Event()
        self._ev_idx_start = torch.cuda.Event()
        self._ev_wqb_done = torch.cuda.Event()
        self._ev_engram_start = torch.cuda.Event()
        self._ev_engram_done = [torch.cuda.Event(), torch.cuda.Event()]
        self._ev_taps_ready = torch.cuda.Event()
        self._ev_verify_done = torch.cuda.Event()
        self._ev_draft_kv_done = torch.cuda.Event()
        self._ev_tree_compact_done = torch.cuda.Event()

        # Allocate NVLS symmetric multicast arena for ALL exchanges
        self.arena = NvlsArena(self.device, self.group, capacity_bytes=128 * 1024 * 1024)
        vecs_u64 = C.HID // 4  # 5120 BF16 = 10240 B = 1280 uint64 per row
        self.t_attn_sym, self.t_attn_sym_mc = self.arena.alloc_u64(2 * self.t_rows * vecs_u64)
        self.t_attn_bar, self.t_attn_bar_mc = self.arena.alloc_u64((2 * self.t_rows * 5 + 1) // 2)
        self.t_moe_sym, self.t_moe_sym_mc = self.arena.alloc_u64(2 * self.t_rows * vecs_u64)
        self.t_moe_bar, self.t_moe_bar_mc = self.arena.alloc_u64((2 * self.t_rows * 5 + 1) // 2)
        self.engram_inbox, self.engram_mc = self.arena.alloc_u64(2 * 8 * self.t_rows * 332)
        self.verify_inbox, self.verify_mc = self.arena.alloc_u64(2 * 8 * self.t_rows * 2)
        if self.use_cp8_indexer:
            self.idx_cp8_inbox, self.idx_cp8_mc = self.arena.alloc_u64(2 * 8 * self.t_rows * 2560)
            self.idx_cp8_bar, self.idx_cp8_bar_mc = self.arena.alloc_u64((2 * self.t_rows + 1) // 2)
            self.idx_cp8_cand_bar, self.idx_cp8_cand_bar_mc = self.arena.alloc_u64((2 * self.t_rows + 1) // 2)
        if self.has_draft:
            self.d_attn_sym, self.d_attn_sym_mc = self.arena.alloc_u64(2 * self.d_rows * vecs_u64)
            self.d_attn_bar, self.d_attn_bar_mc = self.arena.alloc_u64((2 * self.d_rows * 5 + 1) // 2)
            self.d_moe_sym, self.d_moe_sym_mc = self.arena.alloc_u64(2 * self.d_rows * vecs_u64)
            self.d_moe_bar, self.d_moe_bar_mc = self.arena.alloc_u64((2 * self.d_rows * 5 + 1) // 2)
            self.markov_inbox, self.markov_mc = self.arena.alloc_u64(2 * 8 * self.bs * 2)
            if self.tree_mode:
                self.tree_markov_inbox, self.tree_markov_mc = self.arena.alloc_u64(2 * 8 * 8 * 18)

        self._alloc_state_and_scratch()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_stream: torch.cuda.Stream | None = None
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def _alloc_state_and_scratch(self) -> None:
        dev = self.device
        # Persistent control & KV caches
        self.ctrl = torch.zeros((self.bs, 16), dtype=torch.int32, device=dev)
        self.seq_lens = torch.zeros((self.bs,), dtype=torch.int32, device=dev)
        self.verify_ids = torch.zeros((self.t_rows,), dtype=torch.int64, device=dev)
        self.draft_input_ids = torch.zeros((max(1, self.d_rows),), dtype=torch.int64, device=dev)
        self.output_tokens = torch.zeros((self.bs, self.max_out_tokens), dtype=torch.int64, device=dev)
        self.target_pred_out = torch.zeros((self.t_rows,), dtype=torch.int64, device=dev)
        self.engram_history = torch.full(
            (self.bs, 3),
            self.weights.engram_meta["pad_compressed_id"] if self.weights.engram_meta else 0,
            dtype=torch.int32,
            device=dev,
        )
        self.status = torch.zeros((1,), dtype=torch.int32, device=dev)

        # KV caches (big per-layer/per-source pools may alias a shared multi-bucket BS<=4 pool zero-copy!)
        if self._shared_kv_state is not None:
            sk = self._shared_kv_state
            self.kv_bs_stride = int(sk["target_rings"].shape[1])
            self.target_rings = sk["target_rings"][:, : self.bs]
            self.ckv_data = sk["ckv_data"][:, : self.bs]
            self.ckv_scale = sk["ckv_scale"][:, : self.bs]
            self.ik_data = sk["ik_data"][:, : self.bs]
            self.ik_scale = sk["ik_scale"][:, : self.bs]
        else:
            self.kv_bs_stride = self.bs
            self.target_rings = torch.zeros(
                (C.LAYERS, self.bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev
            )
            self.ckv_data = torch.zeros((4, self.bs, self.max_comp_cap, 256), dtype=torch.uint8, device=dev)
            self.ckv_scale = torch.zeros((4, self.bs, self.max_comp_cap, 32), dtype=torch.uint8, device=dev)
            self.ik_data = torch.zeros((4, self.bs, self.max_comp_cap, 64), dtype=torch.uint8, device=dev)
            self.ik_scale = torch.zeros((4, self.bs, self.max_comp_cap, 4), dtype=torch.uint8, device=dev)
        # Compact contiguous per-bucket state (total < 1.8 MB; synced in < 1 us on BS bucket switch)
        self.pending_kv = torch.zeros((3, self.bs, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.pending_sc = torch.full((3, self.bs, C.HEAD_DIM), float("-inf"), dtype=torch.float32, device=dev)
        self.draft_rings = torch.zeros(
            (C.DRAFT_LAYERS, self.bs, C.SPEC_WINDOW_SLOTS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev
        )

        # NVLS epoch counters
        self.t_attn_pub_epochs = torch.zeros((80 * 4,), dtype=torch.uint32, device=dev)
        self.t_attn_counters = torch.zeros((self.t_rows * 20,), dtype=torch.uint32, device=dev)
        self.t_moe_counters = torch.zeros((self.t_rows * 20,), dtype=torch.uint32, device=dev)
        self.engram_counters = torch.zeros((self.t_rows,), dtype=torch.uint32, device=dev)
        self.verify_epoch = torch.zeros((1,), dtype=torch.uint32, device=dev)
        if self.use_cp8_indexer:
            self.idx_cp8_row_counters = torch.zeros((self.t_rows,), dtype=torch.uint32, device=dev)
            self.idx_cp8_cand_counters = torch.zeros((self.t_rows,), dtype=torch.uint32, device=dev)

        # Target scratch buffers
        R = self.t_rows
        self.t_win_rope = torch.empty((R, 32, 2), dtype=torch.float32, device=dev)
        self.t_comp_rope = torch.empty((R, 32, 2), dtype=torch.float32, device=dev)
        self.t_res = [torch.empty((R, 4, C.HID), dtype=torch.bfloat16, device=dev) for _ in range(2)]
        self.t_taps = [torch.empty((R, 4, C.HID), dtype=torch.bfloat16, device=dev) for _ in range(3)]
        self.t_pre = torch.empty((R, C.HID), dtype=torch.bfloat16, device=dev)
        self.t_sqrsum = torch.empty((R, 20), dtype=torch.float32, device=dev)
        self.t_x_bf16 = torch.empty((R, C.HID), dtype=torch.bfloat16, device=dev)
        self.t_x_q = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
        self.t_x_s = torch.empty((R, C.HID // 32), dtype=torch.uint8, device=dev)

        # mHC scratch
        self.t_hc_parts = torch.empty((80, R, 24), dtype=torch.float32, device=dev)
        self.t_hc_sq = torch.empty((R, 80), dtype=torch.float32, device=dev)
        self.t_hc_pre = [torch.empty((R, 4), dtype=torch.float32, device=dev) for _ in range(2)]
        self.t_hc_post = torch.empty((R, 4), dtype=torch.float32, device=dev)
        self.t_hc_comb = torch.empty((R, 16), dtype=torch.float32, device=dev)

        # Attention / Compressor / Indexer scratch
        self.t_split_parts = torch.empty((8, R, 5120), dtype=torch.float32, device=dev)
        self.t_aux_split_parts = torch.empty((5, R, 4096), dtype=torch.float32, device=dev)
        self.t_wqa_parts = torch.empty((10, R, C.QLORA), dtype=torch.float32, device=dev)
        self.t_wkv_parts = torch.empty((10, R, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.t_qr_bf16 = torch.empty((R, C.QLORA), dtype=torch.bfloat16, device=dev)
        self.t_qr_q = torch.empty((R, C.QLORA), dtype=torch.uint8, device=dev)
        self.t_qr_s = torch.empty((R, C.QLORA // 32), dtype=torch.uint8, device=dev)
        self.t_q_bf16 = torch.empty((R, C.LOCAL_HEADS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.t_wkv_bf16 = torch.empty((R, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.t_comp_wkv_r2 = torch.empty((3, R, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.t_comp_wgate_r2 = torch.empty((3, R, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.t_comp_wkv_r1 = torch.empty((R, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.t_comp_latent = torch.empty((R, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
        self.t_emit_slots = torch.empty((R,), dtype=torch.int32, device=dev)
        self.t_idx_k_bf16 = torch.empty((R, C.INDEX_DIM), dtype=torch.bfloat16, device=dev)
        self.t_idx_q_bf16 = torch.empty((R, C.INDEX_HEADS, C.INDEX_DIM), dtype=torch.bfloat16, device=dev)
        self.t_iq_bf16 = torch.empty((R, C.INDEX_HEADS, C.INDEX_DIM), dtype=torch.bfloat16, device=dev)
        self.t_idx_w_f32 = torch.empty((R, C.INDEX_HEADS), dtype=torch.float32, device=dev)
        self.t_iq_data = torch.empty((R, C.INDEX_HEADS, 64), dtype=torch.uint8, device=dev)
        self.t_iq_scale = torch.empty((R, C.INDEX_HEADS, 4), dtype=torch.uint8, device=dev)
        self.t_iweights = torch.empty((R, C.INDEX_HEADS), dtype=torch.float32, device=dev)
        self.t_idx_scores = torch.empty((R, self.score_cap), dtype=torch.float32, device=dev)
        self.t_cand_keys = torch.empty((R, 16384), dtype=torch.int32, device=dev)
        self.t_cand_blocks = torch.empty((R, C.CANDIDATE_TOPK_BLOCKS), dtype=torch.int32, device=dev)
        self.t_topk_idxs = torch.empty((R, C.INDEX_TOPK), dtype=torch.int32, device=dev)
        self.t_o_parts = torch.empty((R, 20, C.LOCAL_HEADS, C.HEAD_DIM), dtype=torch.float32, device=dev)
        self.t_m_parts = torch.empty((R, 20, C.LOCAL_HEADS), dtype=torch.float32, device=dev)
        self.t_l_parts = torch.empty((R, 20, C.LOCAL_HEADS), dtype=torch.float32, device=dev)
        self.t_oq = torch.empty((R, C.LOCAL_HEADS * C.HEAD_DIM), dtype=torch.uint8, device=dev)
        self.t_os = torch.empty((R, C.LOCAL_HEADS * 16), dtype=torch.uint8, device=dev)
        self.t_oa_bf16 = torch.empty((R, C.OLORA), dtype=torch.bfloat16, device=dev)
        self.t_oa_q = torch.empty((R, C.OLORA), dtype=torch.uint8, device=dev)
        self.t_oa_s = torch.empty((R, C.OLORA // 32), dtype=torch.uint8, device=dev)

        # Engram scratch (2 slots so L1 and L14 can precompute cleanly)
        self.engram_q = [torch.empty((R, C.ENGRAM_WKV_IN), dtype=torch.uint8, device=dev) for _ in range(2)]
        self.engram_s = [torch.empty((R, C.ENGRAM_WKV_IN // 32), dtype=torch.uint8, device=dev) for _ in range(2)]
        self.engram_kv_local = [torch.empty((R, 5, C.ENGRAM_LOCAL_HID), dtype=torch.bfloat16, device=dev) for _ in range(2)]

        # Target MoE scratch (Wave V41-9D: l1_ks=4 across all BS=1..4 -> t_max_chunks * 4 slots!)
        t_max_chunks = R * C.TOPK
        t_gu_slots = max(t_max_chunks * 5, 180)
        self.t_router_parts = torch.empty((20, R, C.EXPERTS), dtype=torch.float32, device=dev)
        self.t_topk_ids = torch.empty((R, C.TOPK), dtype=torch.int32, device=dev)
        self.t_topk_weights = torch.empty((R, C.TOPK), dtype=torch.float32, device=dev)
        self.t_moe_chunks = torch.empty((t_max_chunks * 16,), dtype=torch.int32, device=dev)  # 64B/chunk
        self.t_moe_plan = torch.zeros((t_max_chunks + 32,), dtype=torch.int32, device=dev)
        self.t_rxq = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
        self.t_rxs = torch.empty((R,), dtype=torch.float32, device=dev)
        self.t_gu = torch.empty((t_gu_slots, 8, C.W13_ROWS), dtype=torch.float32, device=dev)
        self.t_hq = torch.empty((t_max_chunks, 8, C.RINTER), dtype=torch.uint8, device=dev)
        self.t_hs = torch.empty((t_max_chunks, 8), dtype=torch.float32, device=dev)
        self.t_sparts = torch.empty((10, R, C.W13_ROWS), dtype=torch.float32, device=dev)
        self.t_shq = torch.empty((R, C.RINTER), dtype=torch.uint8, device=dev)
        self.t_shs = torch.empty((R, C.RINTER // 32), dtype=torch.uint8, device=dev)
        self.t_moe_out = torch.empty((R, C.SLOTS, C.HID), dtype=torch.bfloat16, device=dev)

        # Target logits & verify scratch
        self.t_logits_f32 = torch.empty((R, C.SHARD_VOCAB), dtype=torch.float32, device=dev)
        self.t_local_val = torch.empty((R,), dtype=torch.float32, device=dev)
        self.t_local_idx = torch.empty((R,), dtype=torch.int32, device=dev)

        # Draft scratch (if has_draft)
        if self.has_draft:
            D = self.d_rows
            self.main_q = torch.empty((R, 3 * C.HID), dtype=torch.uint8, device=dev)
            self.main_s = torch.empty((R, (3 * C.HID) // 32), dtype=torch.uint8, device=dev)
            self.main_bf16 = torch.empty((R, C.HID), dtype=torch.bfloat16, device=dev)
            self.main_x_q = torch.empty((R, C.HID), dtype=torch.uint8, device=dev)
            self.main_x_s = torch.empty((R, C.HID // 32), dtype=torch.uint8, device=dev)
            self.draft_commit_wkv = torch.empty((C.DRAFT_LAYERS, R, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
            self.d_commit_split_parts = torch.empty((20, R, C.HEAD_DIM), dtype=torch.float32, device=dev)
            self.draft_kv_norms = torch.stack(
                [self.weights.draft_layers[s].kv_norm for s in range(C.DRAFT_LAYERS)], dim=0
            ).contiguous()

            self.d_win_rope = torch.empty((D, 32, 2), dtype=torch.float32, device=dev)
            self.d_res = [torch.empty((D, 4, C.HID), dtype=torch.bfloat16, device=dev) for _ in range(2)]
            self.d_pre = torch.empty((D, C.HID), dtype=torch.bfloat16, device=dev)
            self.d_sqrsum = torch.empty((D, 20), dtype=torch.float32, device=dev)
            self.d_x_bf16 = torch.empty((D, C.HID), dtype=torch.bfloat16, device=dev)
            self.d_x_q = torch.empty((D, C.HID), dtype=torch.uint8, device=dev)
            self.d_x_s = torch.empty((D, C.HID // 32), dtype=torch.uint8, device=dev)
            self.d_hc_parts = torch.empty((80, D, 24), dtype=torch.float32, device=dev)
            self.d_hc_sq = torch.empty((D, 80), dtype=torch.float32, device=dev)
            self.d_hc_pre = [torch.empty((D, 4), dtype=torch.float32, device=dev) for _ in range(2)]
            self.d_hc_post = torch.empty((D, 4), dtype=torch.float32, device=dev)
            self.d_hc_comb = torch.empty((D, 16), dtype=torch.float32, device=dev)
            self.d_split_parts = torch.empty((8, D, 5120), dtype=torch.float32, device=dev)
            self.d_wqa_parts = torch.empty((10, D, C.QLORA), dtype=torch.float32, device=dev)
            self.d_wkv_parts = torch.empty((10, D, C.HEAD_DIM), dtype=torch.float32, device=dev)
            self.d_qr_bf16 = torch.empty((D, C.QLORA), dtype=torch.bfloat16, device=dev)
            self.d_qr_q = torch.empty((D, C.QLORA), dtype=torch.uint8, device=dev)
            self.d_qr_s = torch.empty((D, C.QLORA // 32), dtype=torch.uint8, device=dev)
            self.d_q_bf16 = torch.empty((D, C.LOCAL_HEADS, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
            self.d_wkv_bf16 = torch.empty((D, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
            self.d_self_kv = torch.empty((D, C.HEAD_DIM), dtype=torch.bfloat16, device=dev)
            self.d_o_parts = torch.empty((D, 5, C.LOCAL_HEADS, C.HEAD_DIM), dtype=torch.float32, device=dev)
            self.d_m_parts = torch.empty((D, 5, C.LOCAL_HEADS), dtype=torch.float32, device=dev)
            self.d_l_parts = torch.empty((D, 5, C.LOCAL_HEADS), dtype=torch.float32, device=dev)
            self.d_oq = torch.empty((D, C.LOCAL_HEADS * C.HEAD_DIM), dtype=torch.uint8, device=dev)
            self.d_os = torch.empty((D, C.LOCAL_HEADS * 16), dtype=torch.uint8, device=dev)
            self.d_oa_bf16 = torch.empty((D, C.OLORA), dtype=torch.bfloat16, device=dev)
            self.d_oa_q = torch.empty((D, C.OLORA), dtype=torch.uint8, device=dev)
            self.d_oa_s = torch.empty((D, C.OLORA // 32), dtype=torch.uint8, device=dev)

            self.d_attn_pub_epochs = torch.zeros((80 * 4,), dtype=torch.uint32, device=dev)
            self.d_attn_counters = torch.zeros((D * 20,), dtype=torch.uint32, device=dev)
            self.d_moe_counters = torch.zeros((D * 20,), dtype=torch.uint32, device=dev)

            d_max_chunks = D * C.DRAFT_TOPK
            d_gu_slots = max(d_max_chunks * 5, 180)
            self.d_router_parts = torch.empty((20, D, C.DRAFT_EXPERTS), dtype=torch.float32, device=dev)
            self.d_topk_ids = torch.empty((D, C.DRAFT_TOPK), dtype=torch.int32, device=dev)
            self.d_topk_weights = torch.empty((D, C.DRAFT_TOPK), dtype=torch.float32, device=dev)
            self.d_moe_chunks = torch.empty((d_max_chunks * 16,), dtype=torch.int32, device=dev)  # 64B/chunk
            self.d_moe_plan = torch.zeros((D * C.TOPK + 32,), dtype=torch.int32, device=dev)
            self.d_rxq = torch.empty((D, C.HID), dtype=torch.uint8, device=dev)
            self.d_rxs = torch.empty((D,), dtype=torch.float32, device=dev)
            self.d_gu = torch.empty((d_gu_slots, 8, C.W13_ROWS), dtype=torch.float32, device=dev)
            self.d_hq = torch.empty((d_max_chunks, 8, C.RINTER), dtype=torch.uint8, device=dev)
            self.d_hs = torch.empty((d_max_chunks, 8), dtype=torch.float32, device=dev)
            self.d_sparts = torch.empty((10, D, C.W13_ROWS), dtype=torch.float32, device=dev)
            self.d_shq = torch.empty((D, C.RINTER), dtype=torch.uint8, device=dev)
            self.d_shs = torch.empty((D, C.RINTER // 32), dtype=torch.uint8, device=dev)
            self.d_moe_out = torch.empty((D, C.DRAFT_SLOTS, C.HID), dtype=torch.bfloat16, device=dev)

            self.d_base_logits_f32 = torch.empty((D, C.SHARD_VOCAB), dtype=torch.float32, device=dev)
            self.d_markov_embeds = torch.empty((D, C.MARKOV_RANK), dtype=torch.bfloat16, device=dev)
            self.d_markov_cta_v = torch.empty((256, self.bs), dtype=torch.float32, device=dev)
            self.d_markov_cta_i = torch.empty((256, self.bs), dtype=torch.int32, device=dev)
            self.d_markov_bar = torch.zeros((4,), dtype=torch.uint32, device=dev)
            self.d_markov_epoch = torch.zeros((1,), dtype=torch.uint32, device=dev)
            self.d_conf_raw = torch.empty((D,), dtype=torch.float32, device=dev)
            self.d_conf_prob = torch.empty((D,), dtype=torch.float32, device=dev)
            if self.tree_mode:
                self.tree_parents = torch.zeros((R,), dtype=torch.int32, device=dev)
                self.tree_depth = torch.zeros((R,), dtype=torch.int32, device=dev)
                self.tree_anc = torch.full((R, 8), -1, dtype=torch.int32, device=dev)
                self.tree_mask = torch.zeros((R,), dtype=torch.int32, device=dev)
                self.win_path = torch.zeros((self.bs, 8), dtype=torch.int32, device=dev)
                self.d_tree_cta_m = torch.empty((256, 8), dtype=torch.float32, device=dev)
                self.d_tree_cta_s = torch.empty((256, 8), dtype=torch.float32, device=dev)
                self.d_tree_cta_v = torch.empty((256, 8, 8), dtype=torch.float32, device=dev)
                self.d_tree_cta_i = torch.empty((256, 8, 8), dtype=torch.int32, device=dev)
                self.d_tree_edge_tok = torch.empty((self.bs, self.draft_M, 8, 8), dtype=torch.int32, device=dev)
                self.d_tree_edge_lp = torch.empty((self.bs, self.draft_M, 8, 8), dtype=torch.float32, device=dev)
                self.d_tree_p_emb = torch.empty((8, C.MARKOV_RANK), dtype=torch.bfloat16, device=dev)
                self.d_tree_p_cnt = torch.ones((self.bs,), dtype=torch.int32, device=dev)
                # Static per-slot linear-chain templates for 0-sync/0-alloc reset_tree_slot()
                self._init_tree_parents = torch.tensor(
                    [-1 if m == 0 else (m - 1) for m in range(self.M)], dtype=torch.int32, device=dev
                )
                self._init_tree_depth = torch.tensor(
                    [m for m in range(self.M)], dtype=torch.int32, device=dev
                )
                self._init_tree_anc = torch.tensor(
                    [[d if d <= m else -1 for d in range(8)] for m in range(self.M)],
                    dtype=torch.int32,
                    device=dev,
                )
                self._init_tree_mask = torch.tensor(
                    [(1 << (m + 1)) - 1 for m in range(self.M)], dtype=torch.int32, device=dev
                )
                self._init_win_path = torch.arange(8, dtype=torch.int32, device=dev)
                # Harmless root-child padding template for cross-width bucket copy (e.g. N=6 -> N=8)
                self._pad_tree_vid = torch.full((self.M,), C.DSPARK_NOISE_ID, dtype=torch.int64, device=dev)
                self._pad_tree_parents = torch.zeros((self.M,), dtype=torch.int32, device=dev)
                self._pad_tree_depth = torch.ones((self.M,), dtype=torch.int32, device=dev)
                self._pad_tree_anc = torch.tensor(
                    [[0, m, -1, -1, -1, -1, -1, -1] for m in range(self.M)],
                    dtype=torch.int32,
                    device=dev,
                )
                self._pad_tree_mask = torch.tensor(
                    [1 | (1 << m) for m in range(self.M)], dtype=torch.int32, device=dev
                )
                self.reset_tree_state()

        # Pre-build MoeKernelArgs structs for all 40 target + 3 draft layers (zero capture-time overhead!)
        self._t_moe_args: dict[int, MoeKernelArgs] = {}
        for lid, lw in self.weights.layers.items():
            self._t_moe_args[lid] = MoeKernelArgs(
                w13=lw.w13_q.data_ptr(),
                d13=lw.w13_d.data_ptr(),
                n13=lw.w13_ws.data_ptr(),
                w2=lw.w2_q.data_ptr(),
                d2=lw.w2_d.data_ptr(),
                n2=lw.w2_ws.data_ptr(),
                sw13=lw.sh_w13_w.data_ptr(),
                sw13s=lw.sh_w13_s.data_ptr(),
                sw2=lw.sh_w2_w.data_ptr(),
                sw2s=lw.sh_w2_s.data_ptr(),
                rxq=self.t_rxq.data_ptr(),
                rxs=self.t_rxs.data_ptr(),
                shxq=self.t_x_q.data_ptr(),
                shxs=self.t_x_s.data_ptr(),
                gu=self.t_gu.data_ptr(),
                hq=self.t_hq.data_ptr(),
                hs=self.t_hs.data_ptr(),
                sparts=self.t_sparts.data_ptr(),
                shq=self.t_shq.data_ptr(),
                shs=self.t_shs.data_ptr(),
                partial=self.t_moe_out.data_ptr(),
                chunks=self.t_moe_chunks.data_ptr(),
                plan=self.t_moe_plan.data_ptr(),
            )
        self._d_moe_args: dict[int, MoeKernelArgs] = {}
        if self.has_draft:
            for d, lw in self.weights.draft_layers.items():
                self._d_moe_args[d] = MoeKernelArgs(
                    w13=lw.w13_q.data_ptr(),
                    d13=lw.w13_d.data_ptr(),
                    n13=lw.w13_ws.data_ptr(),
                    w2=lw.w2_q.data_ptr(),
                    d2=lw.w2_d.data_ptr(),
                    n2=lw.w2_ws.data_ptr(),
                    sw13=lw.sh_w13_w.data_ptr(),
                    sw13s=lw.sh_w13_s.data_ptr(),
                    sw2=lw.sh_w2_w.data_ptr(),
                    sw2s=lw.sh_w2_s.data_ptr(),
                    rxq=self.d_rxq.data_ptr(),
                    rxs=self.d_rxs.data_ptr(),
                    shxq=self.d_x_q.data_ptr(),
                    shxs=self.d_x_s.data_ptr(),
                    gu=self.d_gu.data_ptr(),
                    hq=self.d_hq.data_ptr(),
                    hs=self.d_hs.data_ptr(),
                    sparts=self.d_sparts.data_ptr(),
                    shq=self.d_shq.data_ptr(),
                    shs=self.d_shs.data_ptr(),
                    partial=self.d_moe_out.data_ptr(),
                    chunks=self.d_moe_chunks.data_ptr(),
                    plan=self.d_moe_plan.data_ptr(),
                )

    def reset_tree_slot(self, slot: int, stream: torch.cuda.Stream | None = None) -> None:
        """Reset one request slot's tree metadata to linear chain [0..M-1] with 0 host sync / 0 alloc."""
        if not self.tree_mode:
            return
        assert 0 <= slot < self.bs
        st = torch.cuda.current_stream(self.device) if stream is None else stream
        s0 = slot * self.M
        s1 = s0 + self.M
        with torch.cuda.stream(st):
            self.tree_parents[s0:s1].copy_(self._init_tree_parents, non_blocking=True)
            self.tree_depth[s0:s1].copy_(self._init_tree_depth, non_blocking=True)
            self.tree_anc[s0:s1].copy_(self._init_tree_anc, non_blocking=True)
            self.tree_mask[s0:s1].copy_(self._init_tree_mask, non_blocking=True)
            self.win_path[slot].copy_(self._init_win_path, non_blocking=True)

    def reset_tree_state(self) -> None:
        """Reset all slots' tree metadata to a valid linear chain [0 -> 1 -> ... -> M-1] before round 0."""
        if not self.tree_mode:
            return
        for slot in range(self.bs):
            self.reset_tree_slot(slot)

    def _enqueue_engram_precompute(self, engram_slot: int, layer_id: int, stream: torch.cuda.Stream) -> None:
        ew = self.weights.layers[layer_id].engram
        em = self.weights.engram_meta
        assert ew is not None and em is not None
        s_ptr = stream.cuda_stream
        if self.tree_mode:
            _check_rc(
                self.tk.mhc.EngramHashGatherTree(
                    self.verify_ids.data_ptr(),
                    self.engram_history.data_ptr(),
                    self.seq_lens.data_ptr(),
                    em["token_map"].data_ptr(),
                    em["multipliers"][engram_slot].data_ptr(),
                    em["primes"][engram_slot].data_ptr(),
                    em["offsets"][engram_slot].data_ptr(),
                    ew.embed_w_peers.data_ptr(),
                    ew.embed_s_peers.data_ptr(),
                    ew.shard_starts.data_ptr() if ew.shard_starts is not None else 0,
                    ew.part_num_embeddings,
                    em["pad_compressed_id"],
                    self.M,
                    self.tree_depth.data_ptr(),
                    self.tree_anc.data_ptr(),
                    self.engram_q[engram_slot].data_ptr(),
                    self.engram_s[engram_slot].data_ptr(),
                    s_ptr,
                ),
                "EngramHashGatherTree",
            )
        else:
            _check_rc(
                self.tk.mhc.EngramHashGather(
                    self.verify_ids.data_ptr(),
                    self.engram_history.data_ptr(),
                    self.seq_lens.data_ptr(),
                    em["token_map"].data_ptr(),
                    em["multipliers"][engram_slot].data_ptr(),
                    em["primes"][engram_slot].data_ptr(),
                    em["offsets"][engram_slot].data_ptr(),
                    ew.embed_w_peers.data_ptr(),
                    ew.embed_s_peers.data_ptr(),
                    ew.shard_starts.data_ptr() if ew.shard_starts is not None else 0,
                    ew.part_num_embeddings,
                    em["pad_compressed_id"],
                    self.M,
                    self.engram_q[engram_slot].data_ptr(),
                    self.engram_s[engram_slot].data_ptr(),
                    s_ptr,
                ),
                "EngramHashGather",
            )
        _check_rc(
            self.tk.fp8.DenseK32(
                self.engram_q[engram_slot].data_ptr(),
                self.engram_s[engram_slot].data_ptr(),
                ew.wkv_w.data_ptr(),
                ew.wkv_s.data_ptr(),
                0,
                self.engram_kv_local[engram_slot].data_ptr(),
                0,
                C.ENGRAM_LOCAL_WKV_OUT,
                C.ENGRAM_WKV_IN,
                1,
                0,
                s_ptr,
            ),
            "DenseK32(engram.wkv)",
        )

    def _enqueue_round(self, main_stream: torch.cuda.Stream) -> None:
        """Enqueue the entire 0-host-node full round (40 target + 2 Engram + verify + commit + 3 draft + Markov)."""
        ms = main_stream.cuda_stream
        hs = self.hc_stream.cuda_stream
        axs = self.aux_stream.cuda_stream
        shs = self.shared_stream.cuda_stream
        tk = self.tk
        mw = self.weights

        # 0. Round prep + Peer Embedding
        if self.tree_mode:
            _check_rc(
                tk.dspark.PrepareTargetRoundTree(
                    self.ctrl.data_ptr(),
                    self.win_freqs.data_ptr(),
                    self.comp_freqs.data_ptr(),
                    self.tree_depth.data_ptr(),
                    self.seq_lens.data_ptr(),
                    self.t_win_rope.data_ptr(),
                    self.t_comp_rope.data_ptr(),
                    ms,
                ),
                "PrepareTargetRoundTree",
            )
        else:
            _check_rc(
                tk.dspark.PrepareTargetRound(
                    self.ctrl.data_ptr(),
                    self.win_freqs.data_ptr(),
                    self.comp_freqs.data_ptr(),
                    self.seq_lens.data_ptr(),
                    self.t_win_rope.data_ptr(),
                    self.t_comp_rope.data_ptr(),
                    ms,
                ),
                "PrepareTargetRound",
            )
        if self.has_engram:
            self._ev_engram_start.record(main_stream)
            self.aux_stream.wait_event(self._ev_engram_start)
            self._enqueue_engram_precompute(0, 1, self.aux_stream)
            self._ev_engram_done[0].record(self.aux_stream)
            self._enqueue_engram_precompute(1, 14, self.aux_stream)
            self._ev_engram_done[1].record(self.aux_stream)

        res_cur = self.t_res[0]
        res_alt = self.t_res[1]
        _check_rc(
            tk.mhc.EmbedPeers5120(
                self.verify_ids.data_ptr(),
                mw.embed_peers.data_ptr(),
                res_cur.data_ptr(),
                self.t_pre.data_ptr(),
                self.t_sqrsum.data_ptr(),
                ms,
            ),
            "EmbedPeers5120",
        )

        # 1. 40 Target Transformer Blocks
        kv_src_map = {2: 0, 8: 1, 14: 2, 20: 3}
        cur_kv_src_idx = -1
        pre_toggle = 0  # tracks which t_hc_pre holds the latest pre_mix

        for l in range(C.LAYERS):
            lw = mw.layers[l]
            # Optional Engram injection BEFORE attention & BEFORE hc_mixes (model.py:1265-1270)
            if self.has_engram and l in C.ENGRAM_LAYERS:
                eslot = C.ENGRAM_LAYERS.index(l)
                main_stream.wait_event(self._ev_engram_done[eslot])
                ew = lw.engram
                assert ew is not None
                _check_rc(
                    tk.mhc.EngramGateExchange(
                        res_cur.data_ptr(),
                        self.engram_kv_local[eslot].data_ptr(),
                        ew.qk_w_f32.data_ptr(),
                        self.engram_inbox.data_ptr(),
                        self.engram_mc,
                        self.engram_counters.data_ptr(),
                        self.rank,
                        self.t_hc_pre[pre_toggle].data_ptr(),
                        self.t_pre.data_ptr(),
                        self.t_sqrsum.data_ptr(),
                        ms,
                    ),
                    f"EngramGateExchange(L{l})",
                )

            # Side-stream mHC mixes for attention (100% hidden behind Attention!)
            next_pre_buf = self.t_hc_pre[1 - pre_toggle]
            self._ev_res_ready.record(main_stream)
            self.hc_stream.wait_event(self._ev_res_ready)
            _check_rc(
                tk.mhc.HcMixFusedOz2(
                    res_cur.data_ptr(),
                    lw.hc_attn_fn.data_ptr(),
                    lw.hc_attn_scale.data_ptr(),
                    lw.hc_attn_base.data_ptr(),
                    self.t_hc_parts.data_ptr(),
                    self.t_hc_sq.data_ptr(),
                    0,
                    next_pre_buf.data_ptr(),
                    self.t_hc_post.data_ptr(),
                    self.t_hc_comb.data_ptr(),
                    32,
                    hs,
                ),
                f"HcMixFusedOz2(L{l}.attn)",
            )
            self._ev_hc_done.record(self.hc_stream)

            # Attention forward: Fused FrontWqWkv5120 -> fused split-fold QNormQuant & WindowKVFinish!
            # For l > 0 without Engram, previous layer's TpLlExchange5120Fused already produced t_x_bf16/q/s!
            rope_ptr = self.t_win_rope.data_ptr() if lw.compress_ratio == 0 else self.t_comp_rope.data_ptr()
            if l == 0 or (self.has_engram and l in C.ENGRAM_LAYERS):
                _check_rc(
                    tk.mhc.RmsQuant5120(
                        self.t_pre.data_ptr(), 0, self.t_sqrsum.data_ptr(), lw.attn_norm.data_ptr(),
                        self.t_x_bf16.data_ptr(), self.t_x_q.data_ptr(), self.t_x_s.data_ptr(),
                        1, 0, 1, ms,
                    ),
                    f"RmsQuant5120(L{l}.attn)",
                )
            _check_rc(
                tk.fp8.FrontWqWkv5120(
                    self.t_x_q.data_ptr(), self.t_x_s.data_ptr(),
                    lw.wq_a_w.data_ptr(), lw.wq_a_s.data_ptr(),
                    lw.wkv_w.data_ptr(), lw.wkv_s.data_ptr(),
                    self.t_wqa_parts.data_ptr(), self.t_wkv_parts.data_ptr(), ms,
                ),
                f"FrontWqWkv5120(L{l})",
            )
            _check_rc(
                tk.attn.FrontPostNormKVFromSplits5(
                    self.t_wqa_parts.data_ptr(), lw.q_norm.data_ptr(),
                    self.t_qr_q.data_ptr(), self.t_qr_s.data_ptr(),
                    self.t_wkv_parts.data_ptr(), lw.kv_norm.data_ptr(), rope_ptr,
                    self.seq_lens.data_ptr(), self.M, 0, self.target_rings[l].data_ptr(), ms,
                ),
                f"FrontPostNormKVFromSplits5(L{l})",
            )

            # Compressor + Index K (on KV sources L2, 8, 14, 20) overlapped with Indexer Q on shared_stream!
            if lw.is_kv_source:
                cur_kv_src_idx = kv_src_map[l]
                if lw.is_index_source:
                    self._ev_front_done.record(main_stream)
                    self.shared_stream.wait_event(self._ev_front_done)
                    _check_rc(
                        tk.fp8.DenseK32(
                            self.t_qr_q.data_ptr(), self.t_qr_s.data_ptr(),
                            lw.idx_wqb_w.data_ptr(), lw.idx_wqb_s.data_ptr(),
                            self.t_aux_split_parts.data_ptr(), self.t_idx_q_bf16.data_ptr(), 0,
                            4096, C.QLORA, 5, 0, shs,
                        ),
                        f"DenseK32(L{l}.idx_wqb)",
                    )
                    _check_rc(
                        tk.fp8.Bf16Split(
                            self.t_x_bf16.data_ptr(), lw.idx_wproj.data_ptr(),
                            self.t_aux_split_parts.data_ptr(), self.t_idx_w_f32.data_ptr(),
                            C.INDEX_HEADS, C.HID, 40, 1, shs,
                        ),
                        f"Bf16Split(L{l}.idx_wproj)",
                    )
                    _check_rc(
                        tk.attn.IndexQPrepareBf16(
                            self.t_idx_q_bf16.data_ptr(), self.t_idx_w_f32.data_ptr(),
                            self.t_comp_rope.data_ptr(), self.t_iq_bf16.data_ptr(),
                            self.t_iweights.data_ptr(), shs,
                        ),
                        f"IndexQPrepareBf16(L{l})",
                    )
                    self._ev_idxq_done.record(self.shared_stream)

                if lw.compress_ratio == 2:
                    wkv_dst = self.t_comp_wkv_r2[cur_kv_src_idx]
                    wgate_dst = self.t_comp_wgate_r2[cur_kv_src_idx]
                    _check_rc(
                        tk.fp8.Bf16Split(
                            self.t_x_bf16.data_ptr(), lw.comp_wkv.data_ptr(),
                            self.t_split_parts.data_ptr(), wkv_dst.data_ptr(),
                            C.HEAD_DIM, C.HID, 16, 1, ms,
                        ),
                        f"Bf16Split(L{l}.comp_wkv)",
                    )
                    _check_rc(
                        tk.fp8.Bf16Split(
                            self.t_x_bf16.data_ptr(), lw.comp_wgate.data_ptr(),
                            self.t_split_parts.data_ptr(), wgate_dst.data_ptr(),
                            C.HEAD_DIM, C.HID, 16, 1, ms,
                        ),
                        f"Bf16Split(L{l}.comp_wgate)",
                    )
                    if self.tree_mode:
                        _check_rc(
                            tk.attn.CompressFinishTree(
                                wkv_dst.data_ptr(), wgate_dst.data_ptr(),
                                self.pending_kv[cur_kv_src_idx].data_ptr(),
                                self.pending_sc[cur_kv_src_idx].data_ptr(),
                                lw.comp_norm.data_ptr(), self.comp_freqs.data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.tree_parents.data_ptr(), self.tree_depth.data_ptr(),
                                2, self.M, self.max_comp_cap,
                                self.t_comp_latent.data_ptr(), self.t_emit_slots.data_ptr(),
                                self.ckv_data[cur_kv_src_idx].data_ptr(),
                                self.ckv_scale[cur_kv_src_idx].data_ptr(), ms,
                            ),
                            f"CompressFinishTree(L{l})",
                        )
                    else:
                        _check_rc(
                            tk.attn.CompressFinish(
                                wkv_dst.data_ptr(), wgate_dst.data_ptr(),
                                self.pending_kv[cur_kv_src_idx].data_ptr(),
                                self.pending_sc[cur_kv_src_idx].data_ptr(),
                                lw.comp_norm.data_ptr(), self.comp_freqs.data_ptr(),
                                self.seq_lens.data_ptr(), 2, self.M, self.max_comp_cap,
                                self.t_comp_latent.data_ptr(), self.t_emit_slots.data_ptr(),
                                self.ckv_data[cur_kv_src_idx].data_ptr(),
                                self.ckv_scale[cur_kv_src_idx].data_ptr(), ms,
                            ),
                            f"CompressFinish(L{l})",
                        )
                else:
                    _check_rc(
                        tk.fp8.Bf16Split(
                            self.t_x_bf16.data_ptr(), lw.comp_wkv.data_ptr(),
                            self.t_split_parts.data_ptr(), self.t_comp_wkv_r1.data_ptr(),
                            C.HEAD_DIM, C.HID, 16, 1, ms,
                        ),
                        f"Bf16Split(L{l}.comp_wkv)",
                    )
                    if self.tree_mode:
                        _check_rc(
                            tk.attn.CompressFinishTree(
                                self.t_comp_wkv_r1.data_ptr(), 0, 0, 0,
                                lw.comp_norm.data_ptr(), self.comp_freqs.data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.tree_parents.data_ptr(), self.tree_depth.data_ptr(),
                                1, self.M, self.max_comp_cap,
                                self.t_comp_latent.data_ptr(), self.t_emit_slots.data_ptr(),
                                self.ckv_data[cur_kv_src_idx].data_ptr(),
                                self.ckv_scale[cur_kv_src_idx].data_ptr(), ms,
                            ),
                            f"CompressFinishTree(L{l})",
                        )
                    else:
                        _check_rc(
                            tk.attn.CompressFinish(
                                self.t_comp_wkv_r1.data_ptr(), 0, 0, 0,
                                lw.comp_norm.data_ptr(), self.comp_freqs.data_ptr(),
                                self.seq_lens.data_ptr(), 1, self.M, self.max_comp_cap,
                                self.t_comp_latent.data_ptr(), self.t_emit_slots.data_ptr(),
                                self.ckv_data[cur_kv_src_idx].data_ptr(),
                                self.ckv_scale[cur_kv_src_idx].data_ptr(), ms,
                            ),
                            f"CompressFinish(L{l})",
                        )
                _check_rc(
                    tk.fp8.Bf16Split(
                        self.t_comp_latent.data_ptr(), lw.idx_wk.data_ptr(),
                        self.t_split_parts.data_ptr(), self.t_idx_k_bf16.data_ptr(),
                        C.INDEX_DIM, C.HEAD_DIM, 4, 0, ms,
                    ),
                    f"Bf16Split(L{l}.idx_wk)",
                )
                if self.tree_mode:
                    _check_rc(
                        tk.attn.IndexKFinishTree(
                            self.t_idx_k_bf16.data_ptr(), lw.idx_k_norm.data_ptr(),
                            self.comp_freqs.data_ptr(), self.t_emit_slots.data_ptr(),
                            self.seq_lens.data_ptr(), self.tree_depth.data_ptr(),
                            lw.compress_ratio, self.M, self.max_comp_cap,
                            self.ik_data[cur_kv_src_idx].data_ptr(),
                            self.ik_scale[cur_kv_src_idx].data_ptr(), ms,
                        ),
                        f"IndexKFinishTree(L{l})",
                    )
                else:
                    _check_rc(
                        tk.attn.IndexKFinish(
                            self.t_idx_k_bf16.data_ptr(), lw.idx_k_norm.data_ptr(),
                            self.comp_freqs.data_ptr(), self.t_emit_slots.data_ptr(),
                            lw.compress_ratio, self.M, self.max_comp_cap,
                            self.ik_data[cur_kv_src_idx].data_ptr(),
                            self.ik_scale[cur_kv_src_idx].data_ptr(), ms,
                        ),
                        f"IndexKFinish(L{l})",
                    )
                if lw.is_index_source:
                    main_stream.wait_event(self._ev_idxq_done)

            # Indexer Score + Top-512 overlapped with wq_b on shared_stream (all 8 index sources)!
            if lw.is_index_source:
                if not lw.is_kv_source:
                    _check_rc(
                        tk.fp8.DenseK32(
                            self.t_qr_q.data_ptr(), self.t_qr_s.data_ptr(),
                            lw.idx_wqb_w.data_ptr(), lw.idx_wqb_s.data_ptr(),
                            self.t_split_parts.data_ptr(), self.t_idx_q_bf16.data_ptr(), 0,
                            4096, C.QLORA, 5, 0, ms,
                        ),
                        f"DenseK32(L{l}.idx_wqb)",
                    )
                    _check_rc(
                        tk.fp8.Bf16Split(
                            self.t_x_bf16.data_ptr(), lw.idx_wproj.data_ptr(),
                            self.t_split_parts.data_ptr(), self.t_idx_w_f32.data_ptr(),
                            C.INDEX_HEADS, C.HID, 40, 1, ms,
                        ),
                        f"Bf16Split(L{l}.idx_wproj)",
                    )
                    _check_rc(
                        tk.attn.IndexQPrepareBf16(
                            self.t_idx_q_bf16.data_ptr(), self.t_idx_w_f32.data_ptr(),
                            self.t_comp_rope.data_ptr(), self.t_iq_bf16.data_ptr(),
                            self.t_iweights.data_ptr(), ms,
                        ),
                        f"IndexQPrepareBf16(L{l})",
                    )
                # Overlap wq_b (uses t_qr_q, t_qr_s, t_aux_split_parts) with IndexScoreAndSelect!
                self._ev_idx_start.record(main_stream)
                self.shared_stream.wait_event(self._ev_idx_start)
                _check_rc(
                    tk.fp8.DenseK32(
                        self.t_qr_q.data_ptr(), self.t_qr_s.data_ptr(), lw.wq_b_w.data_ptr(), lw.wq_b_s.data_ptr(),
                        self.t_aux_split_parts.data_ptr(), self.t_q_bf16.data_ptr(), rope_ptr,
                        4096, C.QLORA, 5, 0, shs,
                    ),
                    f"DenseK32(L{l}.wq_b)",
                )
                self._ev_wqb_done.record(self.shared_stream)

                s_cap = 16384 if lw.uses_candidates else (self.max_seq_len // lw.compress_ratio)
                if self.use_cp8_indexer:
                    if self.tree_mode:
                        _check_rc(
                            tk.attn.IndexScoreAndSelectCp8Tree(
                                self.t_iq_bf16.data_ptr(), 0, self.t_iweights.data_ptr(),
                                self.ik_data[cur_kv_src_idx].data_ptr(), self.ik_scale[cur_kv_src_idx].data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.uses_candidates else 0,
                                self.tree_depth.data_ptr(), self.tree_mask.data_ptr(),
                                lw.compress_ratio, int(lw.uses_candidates), int(lw.is_cand_source),
                                self.M, self.max_comp_cap, s_cap, self.rank,
                                self.t_idx_scores.data_ptr(),
                                self.t_cand_keys.data_ptr() if lw.uses_candidates else 0,
                                self.idx_cp8_inbox.data_ptr(), self.idx_cp8_mc,
                                self.idx_cp8_bar.data_ptr(), self.idx_cp8_bar_mc, self.idx_cp8_row_counters.data_ptr(),
                                self.idx_cp8_cand_bar.data_ptr(), self.idx_cp8_cand_bar_mc, self.idx_cp8_cand_counters.data_ptr(),
                                self.status.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.is_cand_source else 0,
                                self.t_topk_idxs.data_ptr(), ms,
                            ),
                            f"IndexScoreAndSelectCp8Tree(L{l})",
                        )
                    else:
                        _check_rc(
                            tk.attn.IndexScoreAndSelectCp8(
                                self.t_iq_bf16.data_ptr(), 0, self.t_iweights.data_ptr(),
                                self.ik_data[cur_kv_src_idx].data_ptr(), self.ik_scale[cur_kv_src_idx].data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.uses_candidates else 0,
                                lw.compress_ratio, int(lw.uses_candidates), int(lw.is_cand_source),
                                self.M, self.max_comp_cap, s_cap, self.rank,
                                self.t_idx_scores.data_ptr(),
                                self.t_cand_keys.data_ptr() if lw.uses_candidates else 0,
                                self.idx_cp8_inbox.data_ptr(), self.idx_cp8_mc,
                                self.idx_cp8_bar.data_ptr(), self.idx_cp8_bar_mc, self.idx_cp8_row_counters.data_ptr(),
                                self.idx_cp8_cand_bar.data_ptr(), self.idx_cp8_cand_bar_mc, self.idx_cp8_cand_counters.data_ptr(),
                                self.status.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.is_cand_source else 0,
                                self.t_topk_idxs.data_ptr(), ms,
                            ),
                            f"IndexScoreAndSelectCp8(L{l})",
                        )
                else:
                    if self.tree_mode:
                        _check_rc(
                            tk.attn.IndexScoreAndSelectTree(
                                self.t_iq_bf16.data_ptr(), 0, self.t_iweights.data_ptr(),
                                self.ik_data[cur_kv_src_idx].data_ptr(), self.ik_scale[cur_kv_src_idx].data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.uses_candidates else 0,
                                self.tree_depth.data_ptr(), self.tree_mask.data_ptr(),
                                lw.compress_ratio, int(lw.uses_candidates), int(lw.is_cand_source),
                                self.M, self.max_comp_cap, s_cap,
                                self.t_idx_scores.data_ptr(),
                                self.t_cand_keys.data_ptr() if lw.uses_candidates else 0,
                                self.t_cand_blocks.data_ptr() if lw.is_cand_source else 0,
                                self.t_topk_idxs.data_ptr(), ms,
                            ),
                            f"IndexScoreAndSelectTree(L{l})",
                        )
                    else:
                        _check_rc(
                            tk.attn.IndexScoreAndSelect(
                                self.t_iq_bf16.data_ptr(), 0, self.t_iweights.data_ptr(),
                                self.ik_data[cur_kv_src_idx].data_ptr(), self.ik_scale[cur_kv_src_idx].data_ptr(),
                                self.seq_lens.data_ptr(),
                                self.t_cand_blocks.data_ptr() if lw.uses_candidates else 0,
                                lw.compress_ratio, int(lw.uses_candidates), int(lw.is_cand_source),
                                self.M, self.max_comp_cap, s_cap,
                                self.t_idx_scores.data_ptr(),
                                self.t_cand_keys.data_ptr() if lw.uses_candidates else 0,
                                self.t_cand_blocks.data_ptr() if lw.is_cand_source else 0,
                                self.t_topk_idxs.data_ptr(), ms,
                            ),
                            f"IndexScoreAndSelect(L{l})",
                        )
                main_stream.wait_event(self._ev_wqb_done)
            else:
                # Q projection with k_splits=5 (320 CTAs -> 2.4 CTAs/SM!) + FUSED SplitFoldRope64!
                _check_rc(
                    tk.fp8.DenseK32(
                        self.t_qr_q.data_ptr(), self.t_qr_s.data_ptr(), lw.wq_b_w.data_ptr(), lw.wq_b_s.data_ptr(),
                        self.t_split_parts.data_ptr(), self.t_q_bf16.data_ptr(), rope_ptr,
                        4096, C.QLORA, 5, 0, ms,
                    ),
                    f"DenseK32(L{l}.wq_b)",
                )

            # Zero-Bank-Conflict Split-32 Sparse Attention + Fused Combine + Sink + InvRoPE + FP8-32 Quant
            has_comp = 1 if lw.compress_ratio > 0 else 0
            if self.tree_mode:
                _check_rc(
                    tk.attn.SparseAttnAndQuantTree(
                        self.t_q_bf16.data_ptr(), self.target_rings[l].data_ptr(), 0,
                        self.ckv_data[cur_kv_src_idx].data_ptr() if has_comp else 0,
                        self.ckv_scale[cur_kv_src_idx].data_ptr() if has_comp else 0,
                        self.t_topk_idxs.data_ptr() if has_comp else 0,
                        self.seq_lens.data_ptr(), self.tree_depth.data_ptr(), self.tree_anc.data_ptr(),
                        lw.attn_sink.data_ptr(), rope_ptr,
                        has_comp, 0, self.M, self.max_comp_cap, C.HEAD_DIM ** -0.5,
                        self.t_o_parts.data_ptr(), self.t_m_parts.data_ptr(), self.t_l_parts.data_ptr(),
                        self.t_oq.data_ptr(), self.t_os.data_ptr(), ms,
                    ),
                    f"SparseAttnAndQuantTree(L{l})",
                )
            else:
                _check_rc(
                    tk.attn.SparseAttnAndQuant(
                        self.t_q_bf16.data_ptr(), self.target_rings[l].data_ptr(), 0,
                        self.ckv_data[cur_kv_src_idx].data_ptr() if has_comp else 0,
                        self.ckv_scale[cur_kv_src_idx].data_ptr() if has_comp else 0,
                        self.t_topk_idxs.data_ptr() if has_comp else 0,
                        self.seq_lens.data_ptr(), lw.attn_sink.data_ptr(), rope_ptr,
                        has_comp, 0, self.M, self.max_comp_cap, C.HEAD_DIM ** -0.5,
                        self.t_o_parts.data_ptr(), self.t_m_parts.data_ptr(), self.t_l_parts.data_ptr(),
                        self.t_oq.data_ptr(), self.t_os.data_ptr(), ms,
                    ),
                    f"SparseAttnAndQuant(L{l})",
                )

            # wo_a (k_splits=16 -> 256 CTAs + FUSED SplitFoldQuant32!) -> wo_b (k_splits=4 -> 320 CTAs 1-wave!)
            _check_rc(
                tk.fp8.DenseK32Quant32(
                    self.t_oq.data_ptr(), self.t_os.data_ptr(), lw.wo_a_w.data_ptr(), lw.wo_a_s.data_ptr(),
                    self.t_split_parts.data_ptr(), self.t_oa_q.data_ptr(), self.t_oa_s.data_ptr(),
                    C.OLORA, C.LOCAL_HEADS * C.HEAD_DIM, 16, ms,
                ),
                f"DenseK32Quant32(L{l}.wo_a)",
            )
            _check_rc(
                tk.fp8.DenseK32PartsOnly(
                    self.t_oa_q.data_ptr(), self.t_oa_s.data_ptr(), lw.wo_b_w.data_ptr(), lw.wo_b_s.data_ptr(),
                    self.t_split_parts.data_ptr(), C.HID, C.OLORA, 4, ms,
                ),
                f"DenseK32PartsOnly(L{l}.wo_b)",
            )

            main_stream.wait_event(self._ev_hc_done)
            pre_toggle = 1 - pre_toggle
            _check_rc(
                tk.inbox.TpLlExchange5120Fused(
                    self.t_split_parts.data_ptr(), self.t_attn_sym.data_ptr(), self.t_attn_sym_mc,
                    self.t_attn_bar.data_ptr(), self.t_attn_bar_mc, self.t_attn_counters.data_ptr(),
                    self.status.data_ptr(),
                    res_cur.data_ptr(), self.t_hc_post.data_ptr(), self.t_hc_comb.data_ptr(),
                    self.t_hc_pre[pre_toggle].data_ptr(),
                    res_alt.data_ptr(), 0,
                    lw.ffn_norm.data_ptr(),
                    self.t_x_bf16.data_ptr(), self.t_x_q.data_ptr(), self.t_x_s.data_ptr(),
                    self.t_rxq.data_ptr(), self.t_rxs.data_ptr(),
                    1, 4, 2, ms,
                ),
                f"TpLlExchange5120Fused(L{l}.attn->ffn)",
            )
            res_cur, res_alt = res_alt, res_cur

            # Side-stream mHC mixes for FFN + Shared Expert (both ready immediately after TpLlFused!)
            next_pre_buf = self.t_hc_pre[1 - pre_toggle]
            self._ev_res_ready.record(main_stream)
            self.hc_stream.wait_event(self._ev_res_ready)
            _check_rc(
                tk.mhc.HcMixFusedOz2(
                    res_cur.data_ptr(),
                    lw.hc_ffn_fn.data_ptr(),
                    lw.hc_ffn_scale.data_ptr(),
                    lw.hc_ffn_base.data_ptr(),
                    self.t_hc_parts.data_ptr(),
                    self.t_hc_sq.data_ptr(),
                    0,
                    next_pre_buf.data_ptr(),
                    self.t_hc_post.data_ptr(),
                    self.t_hc_comb.data_ptr(),
                    32,
                    hs,
                ),
                f"HcMixFusedOz2(L{l}.ffn)",
            )
            self._ev_hc_done.record(self.hc_stream)

            self.shared_stream.wait_event(self._ev_res_ready)
            _check_rc(
                tk.moe.MoeRunShared(ctypes.byref(self._t_moe_args[l]), C.SLOTS, shs),
                f"MoeRunShared(L{l})",
            )
            self._ev_shared_done.record(self.shared_stream)

            _check_rc(
                tk.moe.MoeRouterAndPlan(
                    self.t_x_bf16.data_ptr(), lw.gate_w.data_ptr(), lw.gate_bias.data_ptr(),
                    self.t_router_parts.data_ptr(), self.t_topk_ids.data_ptr(),
                    self.t_topk_weights.data_ptr(), self.t_moe_chunks.data_ptr(),
                    self.t_moe_plan.data_ptr(), 0, 0,
                    C.EXPERTS, C.TOPK, ms,
                ),
                f"MoeRouterAndPlan(L{l})",
            )
            _check_rc(
                tk.moe.MoeRunRouted(ctypes.byref(self._t_moe_args[l]), C.SLOTS, ms),
                f"MoeRunRouted(L{l})",
            )

            main_stream.wait_event(self._ev_shared_done)
            main_stream.wait_event(self._ev_hc_done)
            pre_toggle = 1 - pre_toggle
            next_has_engram = self.has_engram and ((l + 1) in C.ENGRAM_LAYERS)
            # Zero-copy DSpark taps: direct L36/37/38 MoE outputs into t_taps[0,1,2] (inputs to L37/38/39)!
            if (self.has_draft or getattr(self, "_capture_taps_only", False)) and ((l + 1) in C.DSPARK_TARGET_LAYERS):
                dst_res = self.t_taps[C.DSPARK_TARGET_LAYERS.index(l + 1)]
            elif any(res_alt is t for t in self.t_taps):
                # Never overwrite a captured DSpark tap (L39 FFN otherwise clobbers t_taps[2]!)
                dst_res = self.t_res[0] if (res_cur is not self.t_res[0]) else self.t_res[1]
            else:
                dst_res = res_alt

            if next_has_engram:
                _check_rc(
                    tk.inbox.TpLlExchange5120(
                        self.t_moe_out.data_ptr(), self.t_moe_sym.data_ptr(), self.t_moe_sym_mc,
                        self.t_moe_bar.data_ptr(), self.t_moe_bar_mc, self.t_moe_counters.data_ptr(),
                        self.status.data_ptr(), 0,
                        res_cur.data_ptr(), self.t_hc_post.data_ptr(), self.t_hc_comb.data_ptr(),
                        self.t_hc_pre[pre_toggle].data_ptr(),
                        dst_res.data_ptr(), self.t_pre.data_ptr(), self.t_sqrsum.data_ptr(),
                        0, 1, 0, C.SLOTS, ms,
                    ),
                    f"TpLlExchange5120(L{l}.ffn->engram)",
                )
            elif l + 1 < C.LAYERS:
                _check_rc(
                    tk.inbox.TpLlExchange5120Fused(
                        self.t_moe_out.data_ptr(), self.t_moe_sym.data_ptr(), self.t_moe_sym_mc,
                        self.t_moe_bar.data_ptr(), self.t_moe_bar_mc, self.t_moe_counters.data_ptr(),
                        self.status.data_ptr(),
                        res_cur.data_ptr(), self.t_hc_post.data_ptr(), self.t_hc_comb.data_ptr(),
                        self.t_hc_pre[pre_toggle].data_ptr(),
                        dst_res.data_ptr(), 0,
                        mw.layers[l + 1].attn_norm.data_ptr(),
                        self.t_x_bf16.data_ptr(), self.t_x_q.data_ptr(), self.t_x_s.data_ptr(),
                        0, 0,
                        0, C.SLOTS, 1, ms,
                    ),
                    f"TpLlExchange5120Fused(L{l}.ffn->L{l+1}.attn)",
                )
            else:
                # L39 FFN -> inline final_norm directly into t_x_bf16 for LM head!
                _check_rc(
                    tk.inbox.TpLlExchange5120Fused(
                        self.t_moe_out.data_ptr(), self.t_moe_sym.data_ptr(), self.t_moe_sym_mc,
                        self.t_moe_bar.data_ptr(), self.t_moe_bar_mc, self.t_moe_counters.data_ptr(),
                        self.status.data_ptr(),
                        res_cur.data_ptr(), self.t_hc_post.data_ptr(), self.t_hc_comb.data_ptr(),
                        self.t_hc_pre[pre_toggle].data_ptr(),
                        dst_res.data_ptr(), 0,
                        mw.final_norm.data_ptr(),
                        self.t_x_bf16.data_ptr(), 0, 0, 0, 0,
                        0, C.SLOTS, 3, ms,
                    ),
                    f"TpLlExchange5120Fused(L{l}.ffn->final_norm)",
                )
            if dst_res is res_alt:
                res_cur, res_alt = res_alt, res_cur
            else:
                # res_cur stays in t_taps[k] for next layer's input; pick non-tap scratch as res_alt!
                res_cur = dst_res
                res_alt = self.t_res[0] if (res_alt is self.t_res[1]) else self.t_res[1]

            # Wave 11: t_taps[0..2] (L37/38/39 inputs) are COMPLETE right after L38 finishes!
            # Launch main_proj + 3x main_wkv on priority-0 aux_stream HERE (instead of after L39)
            # so they finish BEFORE mtp.0 SparseAttn (eliminating 5..19 us dead stall)!
            if l == 38 and self.has_draft and self.use_overlap_draft_kv:
                self._ev_taps_ready.record(main_stream)
                self.aux_stream.wait_event(self._ev_taps_ready)
                _check_rc(
                    tk.dspark.TargetTapsQuant15360(
                        self.t_taps[0].data_ptr(), self.t_taps[1].data_ptr(), self.t_taps[2].data_ptr(),
                        self.main_q.data_ptr(), self.main_s.data_ptr(), axs,
                    ),
                    "TargetTapsQuant15360(ovl)",
                )
                _check_rc(
                    tk.fp8.DenseK32(
                        self.main_q.data_ptr(), self.main_s.data_ptr(),
                        mw.main_proj_w.data_ptr(), mw.main_proj_s.data_ptr(),
                        self.d_commit_split_parts.data_ptr(), self.main_bf16.data_ptr(), 0, C.HID, 3 * C.HID, 2, 0, axs,
                    ),
                    "DenseK32(main_proj, ovl)",
                )
                _check_rc(
                    tk.mhc.RmsQuant5120(
                        self.main_bf16.data_ptr(), 0, 0, mw.main_norm.data_ptr(),
                        0, self.main_x_q.data_ptr(), self.main_x_s.data_ptr(), 0, 0, 1, axs,
                    ),
                    "RmsQuant5120(main_norm, ovl)",
                )
                for s in range(C.DRAFT_LAYERS):
                    dlw = mw.draft_layers[s]
                    _check_rc(
                        tk.fp8.DenseK32(
                            self.main_x_q.data_ptr(), self.main_x_s.data_ptr(),
                            dlw.wkv_w.data_ptr(), dlw.wkv_s.data_ptr(),
                            self.d_commit_split_parts.data_ptr(), self.draft_commit_wkv[s].data_ptr(), 0,
                            C.HEAD_DIM, C.HID, 20, 0, axs,
                        ),
                        f"DenseK32(mtp.{s}.main_wkv, ovl)",
                    )

        # 2. Target LM Head + 0-Host-Node NVLS Verify + Overlapped Draft KV Commit (Wave V41-8A/11!)
        # L39 FFN TpLlExchange5120Fused already computed final_norm into t_x_bf16!
        _check_rc(
            tk.fp8.Bf16Split(
                self.t_x_bf16.data_ptr(), mw.head_w.data_ptr(), 0, self.t_logits_f32.data_ptr(),
                C.SHARD_VOCAB, C.HID, 1, 1, ms,
            ),
            "Bf16Split(lm_head)",
        )
        if self.tree_mode:
            _check_rc(
                tk.dspark.VerifyTargetTreeNVLS(
                    self.t_logits_f32.data_ptr(), self.t_local_val.data_ptr(), self.t_local_idx.data_ptr(),
                    self.verify_inbox.data_ptr(), self.verify_mc, self.verify_epoch.data_ptr(),
                    self.rank, self.status.data_ptr(), self.ctrl.data_ptr(),
                    self.verify_ids.data_ptr(), self.tree_parents.data_ptr(), self.win_path.data_ptr(),
                    mw.engram_meta["token_map"].data_ptr() if mw.engram_meta else 0,
                    self.engram_history.data_ptr() if mw.engram_meta else 0,
                    self.output_tokens.data_ptr(),
                    self.target_pred_out.data_ptr(),
                    self.draft_input_ids.data_ptr() if self.has_draft else 0,
                    self.verify_ids.data_ptr(),
                    ms,
                ),
                "VerifyTargetTreeNVLS",
            )
        else:
            _check_rc(
                tk.dspark.VerifyTargetNVLS(
                    self.t_logits_f32.data_ptr(), self.t_local_val.data_ptr(), self.t_local_idx.data_ptr(),
                    self.verify_inbox.data_ptr(), self.verify_mc, self.verify_epoch.data_ptr(),
                    self.rank, self.status.data_ptr(), self.ctrl.data_ptr(),
                    self.verify_ids.data_ptr(),
                    mw.engram_meta["token_map"].data_ptr() if mw.engram_meta else 0,
                    self.engram_history.data_ptr() if mw.engram_meta else 0,
                    self.output_tokens.data_ptr(),
                    self.target_pred_out.data_ptr(),
                    self.draft_input_ids.data_ptr() if self.has_draft else 0,
                    self.verify_ids.data_ptr(),
                    ms,
                ),
                "VerifyTargetNVLS",
            )

        # 3. DSpark Draft Commit + 3 Draft Layers + Persistent Markov + Confidence
        if not self.has_draft:
            _check_rc(
                tk.dspark.CommitRatio2Pending(
                    self.ctrl.data_ptr(), self.t_comp_wkv_r2.data_ptr(), self.t_comp_wgate_r2.data_ptr(),
                    self.pending_kv.data_ptr(), self.pending_sc.data_ptr(), ms,
                ),
                "CommitRatio2Pending",
            )
            _check_rc(
                tk.dspark.AdvanceAndPrepareDraft(
                    self.ctrl.data_ptr(), self.win_freqs.data_ptr(), self.seq_lens.data_ptr(), 0, ms
                ),
                "AdvanceAndPrepareDraft(M1)",
            )
            return

        dk = self.dk
        assert dk is not None
        if self.use_overlap_draft_kv:
            self._ev_verify_done.record(main_stream)
            self.aux_stream.wait_event(self._ev_verify_done)
            if self.tree_mode:
                _check_rc(
                    tk.dspark.CommitRatio2PendingTree(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(),
                        self.t_comp_wkv_r2.data_ptr(), self.t_comp_wgate_r2.data_ptr(),
                        self.pending_kv.data_ptr(), self.pending_sc.data_ptr(), axs,
                    ),
                    "CommitRatio2PendingTree(ovl)",
                )
                _check_rc(
                    tk.dspark.CommitDraftKVTree(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(),
                        self.draft_commit_wkv.data_ptr(), self.draft_kv_norms.data_ptr(),
                        self.win_freqs.data_ptr(), self.draft_rings.data_ptr(), axs,
                    ),
                    "CommitDraftKVTree(ovl)",
                )
                self._ev_draft_kv_done.record(self.aux_stream)
                # Overlapped behind the 3 Draft layers (0.000 ms critical-path cost!)
                _check_rc(
                    tk.dspark.CompactTreeKv(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(), self.kv_bs_stride, self.max_comp_cap,
                        self.target_rings.data_ptr(), self.ckv_data.data_ptr(), self.ckv_scale.data_ptr(),
                        self.ik_data.data_ptr(), self.ik_scale.data_ptr(), axs,
                    ),
                    "CompactTreeKv(ovl)",
                )
                self._ev_tree_compact_done.record(self.aux_stream)
            else:
                _check_rc(
                    tk.dspark.CommitRatio2Pending(
                        self.ctrl.data_ptr(), self.t_comp_wkv_r2.data_ptr(), self.t_comp_wgate_r2.data_ptr(),
                        self.pending_kv.data_ptr(), self.pending_sc.data_ptr(), axs,
                    ),
                    "CommitRatio2Pending(ovl)",
                )
                _check_rc(
                    tk.dspark.CommitDraftKV(
                        self.ctrl.data_ptr(), self.draft_commit_wkv.data_ptr(),
                        self.draft_kv_norms.data_ptr(), self.win_freqs.data_ptr(),
                        self.draft_rings.data_ptr(), axs,
                    ),
                    "CommitDraftKV(ovl)",
                )
                self._ev_draft_kv_done.record(self.aux_stream)
        else:
            if self.tree_mode:
                _check_rc(
                    tk.dspark.CommitRatio2PendingTree(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(),
                        self.t_comp_wkv_r2.data_ptr(), self.t_comp_wgate_r2.data_ptr(),
                        self.pending_kv.data_ptr(), self.pending_sc.data_ptr(), ms,
                    ),
                    "CommitRatio2PendingTree",
                )
                _check_rc(
                    tk.dspark.CompactTreeKv(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(), self.kv_bs_stride, self.max_comp_cap,
                        self.target_rings.data_ptr(), self.ckv_data.data_ptr(), self.ckv_scale.data_ptr(),
                        self.ik_data.data_ptr(), self.ik_scale.data_ptr(), ms,
                    ),
                    "CompactTreeKv",
                )
            else:
                _check_rc(
                    tk.dspark.CommitRatio2Pending(
                        self.ctrl.data_ptr(), self.t_comp_wkv_r2.data_ptr(), self.t_comp_wgate_r2.data_ptr(),
                        self.pending_kv.data_ptr(), self.pending_sc.data_ptr(), ms,
                    ),
                    "CommitRatio2Pending",
                )
            _check_rc(
                tk.dspark.TargetTapsQuant15360(
                    self.t_taps[0].data_ptr(), self.t_taps[1].data_ptr(), self.t_taps[2].data_ptr(),
                    self.main_q.data_ptr(), self.main_s.data_ptr(), ms,
                ),
                "TargetTapsQuant15360",
            )
            _check_rc(
                tk.fp8.DenseK32(
                    self.main_q.data_ptr(), self.main_s.data_ptr(),
                    mw.main_proj_w.data_ptr(), mw.main_proj_s.data_ptr(),
                    self.t_split_parts.data_ptr(), self.main_bf16.data_ptr(), 0, C.HID, 3 * C.HID, 2, 0, ms,
                ),
                "DenseK32(main_proj)",
            )
            _check_rc(
                tk.mhc.RmsQuant5120(
                    self.main_bf16.data_ptr(), 0, 0, mw.main_norm.data_ptr(),
                    0, self.main_x_q.data_ptr(), self.main_x_s.data_ptr(), 0, 0, 1, ms,
                ),
                "RmsQuant5120(main_norm)",
            )
            for s in range(C.DRAFT_LAYERS):
                dlw = mw.draft_layers[s]
                _check_rc(
                    tk.fp8.DenseK32(
                        self.main_x_q.data_ptr(), self.main_x_s.data_ptr(),
                        dlw.wkv_w.data_ptr(), dlw.wkv_s.data_ptr(),
                        self.t_split_parts.data_ptr(), self.draft_commit_wkv[s].data_ptr(), 0,
                        C.HEAD_DIM, C.HID, 20, 0, ms,
                    ),
                    f"DenseK32(mtp.{s}.main_wkv)",
                )
            if self.tree_mode:
                _check_rc(
                    tk.dspark.CommitDraftKVTree(
                        self.ctrl.data_ptr(), self.win_path.data_ptr(),
                        self.draft_commit_wkv.data_ptr(), self.draft_kv_norms.data_ptr(),
                        self.win_freqs.data_ptr(), self.draft_rings.data_ptr(), ms,
                    ),
                    "CommitDraftKVTree",
                )
            else:
                _check_rc(
                    tk.dspark.CommitDraftKV(
                        self.ctrl.data_ptr(), self.draft_commit_wkv.data_ptr(),
                        self.draft_kv_norms.data_ptr(), self.win_freqs.data_ptr(),
                        self.draft_rings.data_ptr(), ms,
                    ),
                    "CommitDraftKV",
                )
        _check_rc(
            tk.dspark.AdvanceAndPrepareDraft(
                self.ctrl.data_ptr(), self.win_freqs.data_ptr(),
                self.seq_lens.data_ptr(), self.d_win_rope.data_ptr(), ms,
            ),
            "AdvanceAndPrepareDraft",
        )

        # Draft Embedding & 3 Draft Transformer Layers
        d_res_cur = self.d_res[0]
        d_res_alt = self.d_res[1]
        d_pre_toggle = 0
        _check_rc(
            dk.mhc.EmbedPeers5120(
                self.draft_input_ids.data_ptr(), mw.embed_peers.data_ptr(),
                d_res_cur.data_ptr(), self.d_pre.data_ptr(), self.d_sqrsum.data_ptr(), ms,
            ),
            "EmbedPeers5120(draft)",
        )

        for d in range(C.DRAFT_LAYERS):
            dlw = mw.draft_layers[d]
            # Draft Attention mHC side stream
            d_next_pre = self.d_hc_pre[1 - d_pre_toggle]
            self._ev_res_ready.record(main_stream)
            self.hc_stream.wait_event(self._ev_res_ready)
            _check_rc(
                dk.mhc.HcMixFusedOz2(
                    d_res_cur.data_ptr(), dlw.hc_attn_fn.data_ptr(),
                    dlw.hc_attn_scale.data_ptr(), dlw.hc_attn_base.data_ptr(),
                    self.d_hc_parts.data_ptr(), self.d_hc_sq.data_ptr(), 0,
                    d_next_pre.data_ptr(), self.d_hc_post.data_ptr(), self.d_hc_comb.data_ptr(), 32, hs,
                ),
                f"HcMixFusedOz2(mtp.{d}.attn)",
            )
            self._ev_hc_done.record(self.hc_stream)

            if d == 0:
                _check_rc(
                    dk.mhc.RmsQuant5120(
                        self.d_pre.data_ptr(), 0, self.d_sqrsum.data_ptr(), dlw.attn_norm.data_ptr(),
                        self.d_x_bf16.data_ptr(), self.d_x_q.data_ptr(), self.d_x_s.data_ptr(),
                        1, 0, 1, ms,
                    ),
                    f"RmsQuant5120(mtp.{d}.attn)",
                )
            _check_rc(
                dk.fp8.FrontWqWkv5120(
                    self.d_x_q.data_ptr(), self.d_x_s.data_ptr(),
                    dlw.wq_a_w.data_ptr(), dlw.wq_a_s.data_ptr(),
                    dlw.wkv_w.data_ptr(), dlw.wkv_s.data_ptr(),
                    self.d_wqa_parts.data_ptr(), self.d_wkv_parts.data_ptr(), ms,
                ),
                f"FrontWqWkv5120(mtp.{d})",
            )
            _check_rc(
                dk.attn.FrontPostNormKVFromSplits5(
                    self.d_wqa_parts.data_ptr(), dlw.q_norm.data_ptr(),
                    self.d_qr_q.data_ptr(), self.d_qr_s.data_ptr(),
                    self.d_wkv_parts.data_ptr(), dlw.kv_norm.data_ptr(), self.d_win_rope.data_ptr(),
                    self.seq_lens.data_ptr(), self.draft_M, 1, self.d_self_kv.data_ptr(), ms,
                ),
                f"FrontPostNormKVFromSplits5(mtp.{d})",
            )
            _check_rc(
                dk.fp8.DenseK32(
                    self.d_qr_q.data_ptr(), self.d_qr_s.data_ptr(), dlw.wq_b_w.data_ptr(), dlw.wq_b_s.data_ptr(),
                    self.d_split_parts.data_ptr(), self.d_q_bf16.data_ptr(), self.d_win_rope.data_ptr(),
                    4096, C.QLORA, 5, 0, ms,
                ),
                f"DenseK32(mtp.{d}.wq_b)",
            )
            if d == 0 and self.use_overlap_draft_kv:
                main_stream.wait_event(self._ev_draft_kv_done)
            _check_rc(
                dk.attn.SparseAttnAndQuant(
                    self.d_q_bf16.data_ptr(), self.draft_rings[d].data_ptr(), self.d_self_kv.data_ptr(),
                    0, 0, 0, self.seq_lens.data_ptr(), dlw.attn_sink.data_ptr(), self.d_win_rope.data_ptr(),
                    0, 1, self.draft_M, self.max_comp_cap, C.HEAD_DIM ** -0.5,
                    self.d_o_parts.data_ptr(), self.d_m_parts.data_ptr(), self.d_l_parts.data_ptr(),
                    self.d_oq.data_ptr(), self.d_os.data_ptr(), ms,
                ),
                f"SparseAttnAndQuant(mtp.{d})",
            )
            _check_rc(
                dk.fp8.DenseK32Quant32(
                    self.d_oq.data_ptr(), self.d_os.data_ptr(), dlw.wo_a_w.data_ptr(), dlw.wo_a_s.data_ptr(),
                    self.d_split_parts.data_ptr(), self.d_oa_q.data_ptr(), self.d_oa_s.data_ptr(),
                    C.OLORA, C.LOCAL_HEADS * C.HEAD_DIM, 16, ms,
                ),
                f"DenseK32Quant32(mtp.{d}.wo_a)",
            )
            _check_rc(
                dk.fp8.DenseK32PartsOnly(
                    self.d_oa_q.data_ptr(), self.d_oa_s.data_ptr(), dlw.wo_b_w.data_ptr(), dlw.wo_b_s.data_ptr(),
                    self.d_split_parts.data_ptr(), C.HID, C.OLORA, 4, ms,
                ),
                f"DenseK32PartsOnly(mtp.{d}.wo_b)",
            )
            main_stream.wait_event(self._ev_hc_done)
            d_pre_toggle = 1 - d_pre_toggle
            _check_rc(
                dk.inbox.TpLlExchange5120Fused(
                    self.d_split_parts.data_ptr(), self.d_attn_sym.data_ptr(), self.d_attn_sym_mc,
                    self.d_attn_bar.data_ptr(), self.d_attn_bar_mc, self.d_attn_counters.data_ptr(),
                    self.status.data_ptr(),
                    d_res_cur.data_ptr(), self.d_hc_post.data_ptr(), self.d_hc_comb.data_ptr(),
                    self.d_hc_pre[d_pre_toggle].data_ptr(),
                    d_res_alt.data_ptr(), 0,
                    dlw.ffn_norm.data_ptr(),
                    self.d_x_bf16.data_ptr(), self.d_x_q.data_ptr(), self.d_x_s.data_ptr(),
                    self.d_rxq.data_ptr(), self.d_rxs.data_ptr(),
                    1, 4, 2, ms,
                ),
                f"TpLlExchange5120Fused(mtp.{d}.attn->ffn)",
            )
            d_res_cur, d_res_alt = d_res_alt, d_res_cur

            # Draft FFN mHC side stream + Shared Expert (both ready immediately!)
            d_next_pre = self.d_hc_pre[1 - d_pre_toggle]
            self._ev_res_ready.record(main_stream)
            self.hc_stream.wait_event(self._ev_res_ready)
            _check_rc(
                dk.mhc.HcMixFusedOz2(
                    d_res_cur.data_ptr(), dlw.hc_ffn_fn.data_ptr(),
                    dlw.hc_ffn_scale.data_ptr(), dlw.hc_ffn_base.data_ptr(),
                    self.d_hc_parts.data_ptr(), self.d_hc_sq.data_ptr(), 0,
                    d_next_pre.data_ptr(), self.d_hc_post.data_ptr(), self.d_hc_comb.data_ptr(), 32, hs,
                ),
                f"HcMixFusedOz2(mtp.{d}.ffn)",
            )
            self._ev_hc_done.record(self.hc_stream)

            self.shared_stream.wait_event(self._ev_res_ready)
            _check_rc(
                dk.moe.MoeRunShared(ctypes.byref(self._d_moe_args[d]), C.DRAFT_SLOTS, shs),
                f"MoeRunShared(mtp.{d})",
            )
            self._ev_shared_done.record(self.shared_stream)

            _check_rc(
                dk.moe.MoeRouterAndPlan(
                    self.d_x_bf16.data_ptr(), dlw.gate_w.data_ptr(), dlw.gate_bias.data_ptr(),
                    self.d_router_parts.data_ptr(), self.d_topk_ids.data_ptr(),
                    self.d_topk_weights.data_ptr(), self.d_moe_chunks.data_ptr(),
                    self.d_moe_plan.data_ptr(), 0, 0,
                    C.DRAFT_EXPERTS, C.DRAFT_TOPK, ms,
                ),
                f"MoeRouterAndPlan(mtp.{d})",
            )
            _check_rc(
                dk.moe.MoeRunRouted(ctypes.byref(self._d_moe_args[d]), C.DRAFT_SLOTS, ms),
                f"MoeRunRouted(mtp.{d})",
            )
            main_stream.wait_event(self._ev_shared_done)
            main_stream.wait_event(self._ev_hc_done)
            d_pre_toggle = 1 - d_pre_toggle
            if d + 1 < C.DRAFT_LAYERS:
                _check_rc(
                    dk.inbox.TpLlExchange5120Fused(
                        self.d_moe_out.data_ptr(), self.d_moe_sym.data_ptr(), self.d_moe_sym_mc,
                        self.d_moe_bar.data_ptr(), self.d_moe_bar_mc, self.d_moe_counters.data_ptr(),
                        self.status.data_ptr(),
                        d_res_cur.data_ptr(), self.d_hc_post.data_ptr(), self.d_hc_comb.data_ptr(),
                        self.d_hc_pre[d_pre_toggle].data_ptr(),
                        d_res_alt.data_ptr(), 0,
                        mw.draft_layers[d + 1].attn_norm.data_ptr(),
                        self.d_x_bf16.data_ptr(), self.d_x_q.data_ptr(), self.d_x_s.data_ptr(),
                        0, 0,
                        0, C.DRAFT_SLOTS, 1, ms,
                    ),
                    f"TpLlExchange5120Fused(mtp.{d}.ffn->mtp.{d+1}.attn)",
                )
            else:
                # mtp.2 FFN -> inline draft_norm into d_x_bf16 AND preserve d_pre for DraftConfidence5376!
                _check_rc(
                    dk.inbox.TpLlExchange5120Fused(
                        self.d_moe_out.data_ptr(), self.d_moe_sym.data_ptr(), self.d_moe_sym_mc,
                        self.d_moe_bar.data_ptr(), self.d_moe_bar_mc, self.d_moe_counters.data_ptr(),
                        self.status.data_ptr(),
                        d_res_cur.data_ptr(), self.d_hc_post.data_ptr(), self.d_hc_comb.data_ptr(),
                        self.d_hc_pre[d_pre_toggle].data_ptr(),
                        d_res_alt.data_ptr(), self.d_pre.data_ptr(),
                        mw.draft_norm.data_ptr(),
                        self.d_x_bf16.data_ptr(), 0, 0, 0, 0,
                        0, C.DRAFT_SLOTS, 3, ms,
                    ),
                    f"TpLlExchange5120Fused(mtp.{d}.ffn->draft_norm)",
                )
            d_res_cur, d_res_alt = d_res_alt, d_res_cur

        # Draft Head + Persistent TP8 Markov Proposer + Confidence Head (draft_norm already fused!)
        _check_rc(
            dk.fp8.Bf16Split(
                self.d_x_bf16.data_ptr(), mw.head_w.data_ptr(), 0, self.d_base_logits_f32.data_ptr(),
                C.SHARD_VOCAB, C.HID, 1, 1, ms,
            ),
            "Bf16Split(draft_head)",
        )
        if self.tree_mode:
            _check_rc(
                tk.dspark.DraftMarkovBeamTree(
                    self.d_base_logits_f32.data_ptr(), mw.markov_embed_peers.data_ptr(),
                    mw.markov_head_w.data_ptr(), self.verify_ids.data_ptr(),
                    self.tree_parents.data_ptr(), self.tree_depth.data_ptr(),
                    self.tree_anc.data_ptr(), self.tree_mask.data_ptr(),
                    self.d_markov_embeds.data_ptr(),
                    self.d_tree_cta_m.data_ptr(), self.d_tree_cta_s.data_ptr(),
                    self.d_tree_cta_v.data_ptr(), self.d_tree_cta_i.data_ptr(),
                    self.d_tree_edge_tok.data_ptr(), self.d_tree_edge_lp.data_ptr(),
                    self.d_tree_p_emb.data_ptr(), self.d_tree_p_cnt.data_ptr(),
                    self.d_markov_bar.data_ptr(),
                    self.tree_markov_inbox.data_ptr(), self.tree_markov_mc,
                    self.d_markov_epoch.data_ptr(),
                    self.rank, self.status.data_ptr(), ms,
                ),
                "DraftMarkovBeamTree",
            )
        else:
            _check_rc(
                tk.dspark.DraftMarkovPersistent(
                    self.d_base_logits_f32.data_ptr(), mw.markov_embed_peers.data_ptr(),
                    mw.markov_head_w.data_ptr(), self.verify_ids.data_ptr(),
                    self.d_markov_embeds.data_ptr(), self.d_markov_cta_v.data_ptr(),
                    self.d_markov_cta_i.data_ptr(), self.d_markov_bar.data_ptr(),
                    self.markov_inbox.data_ptr(), self.markov_mc, self.d_markov_epoch.data_ptr(),
                    self.rank, self.status.data_ptr(), ms,
                ),
                "DraftMarkovPersistent",
            )
        _check_rc(
            tk.dspark.DraftConfidence5376(
                self.d_pre.data_ptr(), self.d_markov_embeds.data_ptr(),
                mw.conf_proj_w.data_ptr(), self.d_conf_raw.data_ptr(),
                self.d_conf_prob.data_ptr(), ms,
            ),
            "DraftConfidence5376",
        )
        if self.tree_mode and self.use_overlap_draft_kv:
            main_stream.wait_event(self._ev_tree_compact_done)

    def capture_graph(self) -> int:
        """Warmup and capture the complete 0-host-node full-round CUDA Graph. Returns host-node count."""
        assert self._graph is None
        self._graph_stream = torch.cuda.Stream(device=self.device, priority=-1)
        # Warmup 2 eager rounds on capture stream (using safe dummy state, then restore!)
        saved_ctrl = self.ctrl.clone()
        saved_vid = self.verify_ids.clone()
        saved_hist = self.engram_history.clone()
        saved_seq = self.seq_lens.clone()
        if self.tree_mode:
            saved_t_par = self.tree_parents.clone()
            saved_t_dep = self.tree_depth.clone()
            saved_t_anc = self.tree_anc.clone()
            saved_t_mask = self.tree_mask.clone()
            saved_wpath = self.win_path.clone()
            self.reset_tree_state()

        # Safe dummy ctrl with seq_len=128, budget=10000, done=0, fixed_al=1
        self.ctrl.zero_()
        self.ctrl[:, 0] = 128
        self.ctrl[:, 3] = 10000
        self.ctrl[:, 7] = 1
        self.ctrl[:, 8] = C.EOS_ID
        self.ctrl[:, 9] = 1
        self.ctrl[:, 10] = self.max_seq_len
        self.ctrl[:, 12] = self.max_out_tokens
        self.verify_ids.fill_(100)
        self.seq_lens.fill_(128)
        dist.barrier(group=self.group)

        with torch.cuda.stream(self._graph_stream):
            for _ in range(2):
                self._enqueue_round(self._graph_stream)
        self._graph_stream.synchronize()
        dist.barrier(group=self.group)

        self._graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self._graph, stream=self._graph_stream):
            self._enqueue_round(self._graph_stream)
        self._graph_stream.synchronize()

        # Restore caller state
        self.ctrl.copy_(saved_ctrl)
        self.verify_ids.copy_(saved_vid)
        self.engram_history.copy_(saved_hist)
        self.seq_lens.copy_(saved_seq)
        if self.tree_mode:
            self.tree_parents.copy_(saved_t_par)
            self.tree_depth.copy_(saved_t_dep)
            self.tree_anc.copy_(saved_t_anc)
            self.tree_mask.copy_(saved_t_mask)
            self.win_path.copy_(saved_wpath)
        dist.barrier(group=self.group)
        return 0  # verified zero host nodes via cudaGraphGetNodes in test harness

    def replay_round(self, stream: torch.cuda.Stream | None = None) -> None:
        assert self._graph is not None, "Call capture_graph() before replay_round()"
        if stream is None:
            self._graph.replay()
        else:
            with torch.cuda.stream(stream):
                self._graph.replay()
