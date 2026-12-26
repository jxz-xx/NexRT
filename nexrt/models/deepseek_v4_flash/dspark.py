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

"""One graph-owned fixed-width DSpark round after SGLang prefill, BS1/TP8/SM90.

M−1 noncausal draft rows and one padding row share the target tile. Padding is never a KV key or an emitted proposal. The pending
anchor has already been emitted, but is not yet in either committed cache.
"""

import ctypes as ct
from functools import lru_cache, partial

from . import cuda_ops as ops
import torch
import torch.distributed as dist
from .block import BlockM8
from .cuda_build import build_library
from .m8_hc import HCM8
from .m8_io import EmbeddingM8, GreedyVerifyM8
from .markov import MarkovM8
from .projection import Projection
from .sampling import SamplingConfig, StochasticVerifyM8
from .target import TargetM8
from .validation import require_current_device, require_tensor


@lru_cache(None)
def library(rows=8, batch_size=1):
    lib = ct.CDLL(str(build_library("dspark_m8.cu", rows=rows, batch_size=batch_size)))
    for name, pointers, integers in (
        ("Begin", 3, 0),
        ("Decide", 5, 0),
        ("Advance", 2, 0),
        ("CommitTarget", 2, 0),
        ("Taps", 4, 0),
        ("Norm", 3, 0),
        ("CommitDraft", 2, 0),
        ("Confidence", 6, 0),
    ):
        fn = getattr(lib, "Dspark" + name)
        fn.argtypes = [ct.c_void_p] * pointers + [ct.c_int] * integers + [ct.c_void_p]
        fn.restype = ct.c_int
    if rows == 8:
        for tname in ("CommitTargetTree", "CommitDraftTree"):
            fn = getattr(lib, "Dspark" + tname)
            fn.argtypes = [ct.c_void_p] * 4
            fn.restype = ct.c_int
    if (rows, batch_size) == (4, 2):
        lib.DsparkBridgeImport.argtypes = [ct.c_void_p, ct.c_void_p]
        lib.DsparkBridgeImport.restype = ct.c_int
        lib.DsparkPackSubbatch.argtypes = [ct.c_void_p] * 6 + [
            ct.c_int,
            ct.c_int,
            ct.c_int64,
            ct.c_void_p,
        ]
        lib.DsparkPackSubbatch.restype = ct.c_int
        lib.DsparkFinishSubbatch.argtypes = [
            ct.c_void_p,
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
        ]
        lib.DsparkFinishSubbatch.restype = ct.c_int
        lib.DsparkAdaptiveUpdate.argtypes = (
            [ct.c_void_p] * 5 + [ct.c_int] * 3 + [ct.c_void_p]
        )
        lib.DsparkAdaptiveUpdate.restype = ct.c_int
    return lib


def launch(name, tensors, *integers, rows=8, batch_size=1):
    device = tensors[0].device
    require_current_device(device)
    if any(t.device != device or not t.is_contiguous() for t in tensors):
        raise ValueError("DSpark buffers must be contiguous on the current device")
    rc = getattr(library(rows, batch_size), "Dspark" + name)(
        *(ct.c_void_p(t.data_ptr()) for t in tensors),
        *integers,
        ct.c_void_p(torch.cuda.current_stream(device).cuda_stream),
    )
    if rc:
        raise RuntimeError(f"DSpark {name}: CUDA error {rc}")


class DraftM8:
    def __init__(
        self, checkpoint, target, *, start_pos, max_position, process_group=None, cache_blocks=None
    ):
        self.rows = target.rows
        self.launch = partial(launch, rows=self.rows)
        self.device = target.device
        self.group, self.rank = process_group, dist.get_rank(process_group)
        self.sampling = None
        self.control = None
        self.tree_meta = None
        self.tree_mode = 0
        self.linear_thresh = 0.42
        self.embedding = EmbeddingM8(target.embedding.weight, rows=self.rows, shards=target.embedding.shards)
        self.blocks = [
            BlockM8(
                checkpoint,
                43 + stage,
                self.rank,
                self.device,
                start_pos=start_pos,
                max_position=max_position,
                process_group=process_group,
                rows=self.rows,
                cache_owner=None if cache_blocks is None else cache_blocks[stage],
            )
            for stage in range(3)
        ]
        # Match target scheduling: overlap the next stage's mHC weights with
        # the preceding MoE TP exchange, preserving draft-specific arithmetic.
        for block, following in zip(self.blocks, self.blocks[1:]):
            block.moe.warm = following.attention_warm()
        self.head = HCM8(
            *(
                checkpoint.get("mtp.2." + name, self.device)
                for name in (
                    "hc_head_fn",
                    "hc_head_scale",
                    "hc_head_base",
                    "norm.weight",
                )
            ),
            head=True,
            rows=self.rows,
        )
        self.lm_head = target.head.projection
        self.main_proj = Projection(
            checkpoint.get("mtp.0.main_proj.weight", self.device),
            checkpoint.get("mtp.0.main_proj.scale", self.device),
            rows=self.rows,
        )
        self.main_norm = checkpoint.get("mtp.0.main_norm.weight", self.device)
        self.w1 = checkpoint.get("mtp.2.markov_head.markov_w1.weight", self.device)
        self.w2 = checkpoint.get(
            "mtp.2.markov_head.markov_w2.weight",
            self.device,
            rows=slice(self.rank * 16160, (self.rank + 1) * 16160),
        )
        self.markov = MarkovM8(self.w1, self.w2, process_group, rows=self.rows)
        self.confidence_weight = (
            checkpoint.get("mtp.2.confidence_head.proj.weight", self.device)
            .float()
            .flatten()
        )

        def empty(shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=self.device)

        self.base = empty((8, 16160), torch.float32)
        self.corrected = empty((self.rows - 1, 16160), torch.float32)
        self.confidence_raw = empty((self.rows - 1,), torch.float32)
        self.confidence = empty((self.rows - 1,), torch.float32)
        self.main_hidden = empty((8, 12288))
        self.main_q = empty((8, 12288), torch.float8_e4m3fn)
        self.main_s = empty((8, 384), torch.uint8)
        self.main_projected = empty((8, 4096))
        self.context = empty((8, 4096))
        self.context_q = empty((8, 4096), torch.float8_e4m3fn)
        self.context_s = empty((8, 128), torch.uint8)
        self.context_kv = [empty((8, 512)) for _ in range(3)]
        self.commit_table = self.make_commit_table()

    def make_commit_table(self):
        return torch.tensor(
            [
                [
                    b.attention.ring.data_ptr(),
                    kv.data_ptr(),
                    b.attention.weights["attn.kv_norm.weight"].data_ptr(),
                    b.attention.freq.data_ptr(),
                ]
                for b, kv in zip(self.blocks, self.context_kv)
            ],
            dtype=torch.int64,
            device=self.device,
        )

    def __call__(self, query_ids, verify_ids):
        self.propose(query_ids, verify_ids)
        self.launch(
            "Confidence",
            (
                self.head.raw,
                self.w1,
                self.confidence_weight,
                verify_ids,
                self.confidence_raw,
                self.confidence,
            ),
        )
        return verify_ids

    def propose(self, query_ids, verify_ids, on_features=None):
        residual = self.embedding(query_ids)
        for block in self.blocks:
            residual = block(residual, query_ids)
        reduced = self.head.reduce(residual)
        if on_features is not None:
            on_features()
        self.lm_head(reduced, None, self.base)
        if self.tree_meta is not None:
            self.markov.propose_tree(
                self.base,
                verify_ids,
                features=self.head.raw,
                confidence_weight=self.confidence_weight,
                control=self.control,
                tree_meta=self.tree_meta,
                status=self.embedding.status,
                tree_mode=self.tree_mode,
                linear_thresh=self.linear_thresh,
            )
        else:
            self.markov(
                self.base,
                verify_ids,
                self.corrected,
                status=self.embedding.status,
                sampling=self.sampling,
                control=self.control,
            )
        return verify_ids

    def commit_context(self, taps, control):
        self.launch("Taps", (*taps, self.main_hidden))
        ops.quantize(self.main_hidden, self.main_q, self.main_s, 12288, self.rows)
        self.main_proj(self.main_q, self.main_s, self.main_projected)
        self.launch("Norm", (self.main_projected, self.main_norm, self.context))
        ops.quantize(self.context, self.context_q, self.context_s, 4096, self.rows)
        for block, kv in zip(self.blocks, self.context_kv):
            block.attention.wkv(self.context_q, self.context_s, kv)
        if self.tree_meta is not None:
            self.launch("CommitDraftTree", (control, self.commit_table, self.tree_meta))
        else:
            self.launch("CommitDraft", (control, self.commit_table))


class DSparkM8:
    """Capture __call__ once; read generated/done only between whole round replays.

    control int64[16]: position, pending anchor, generated, budget, done, error,
    last accepted input rows, round counter, EOS, ignore_EOS, max_position, reserved.
    Output includes the initial SGLang prefill token. Request reset and prefix
    import are setup operations and must complete before capture/replay.
    """

    def __init__(
        self,
        checkpoint,
        device,
        *,
        start_pos,
        max_position,
        max_new_tokens=128,
        eos_token_id=1,
        ignore_eos=False,
        sampling=None,
        process_group=None,
        rows=4,
        tree=False,
        tree_linear_thresh=0.42,
        _cache_blocks=None,
    ):
        if type(rows) is not int or rows not in (4, 6, 8):
            raise ValueError("fixed verify width must be 4, 6 or 8")
        tree_mode = (3 if tree else 0) if isinstance(tree, bool) else int(tree)
        if tree_mode not in (0, 1, 2, 3) or (tree_mode and rows != 8):
            raise ValueError("tree speculation mode must be False/0 or 1..3 with rows=8")
        self.rows = rows
        self.tree_mode = tree_mode
        self.launch = partial(launch, rows=rows)
        if not 1 <= max_new_tokens <= max_position - start_pos - (rows - 1):
            raise ValueError("request budget must leave room for a full verify")
        if not 0 <= eos_token_id < 129280:
            raise ValueError("invalid EOS ID")
        self.device = torch.device(device)
        self.start_pos, self.max_position = start_pos, max_position
        self.max_new_tokens, self.eos, self.ignore_eos = (
            max_new_tokens,
            eos_token_id,
            ignore_eos,
        )
        self.target = TargetM8(
            checkpoint,
            self.device,
            start_pos=start_pos,
            max_position=max_position,
            process_group=process_group,
            rows=rows,
            cache_blocks=None if _cache_blocks is None else _cache_blocks[:43],
        )
        self.draft = DraftM8(
            checkpoint,
            self.target,
            start_pos=start_pos,
            max_position=max_position,
            process_group=process_group,
            cache_blocks=None if _cache_blocks is None else _cache_blocks[43:],
        )
        self.control = torch.zeros(16, dtype=torch.int64, device=self.device)
        self.sampling_config = SamplingConfig() if sampling is None else sampling
        if not isinstance(self.sampling_config, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig")
        self.sampling = (
            None
            if self.sampling_config.greedy
            else StochasticVerifyM8(
                self.device, self.sampling_config, process_group, rows=rows
            )
        )
        self.draft.sampling, self.draft.control = self.sampling, self.control
        self.position = self.control[:1]
        self.draft_ids = torch.empty(8, dtype=torch.int64, device=self.device)
        self.verify_ids = torch.empty_like(self.draft_ids)
        self.tokens = torch.full(
            (max_new_tokens,), -1, dtype=torch.int64, device=self.device
        )
        for block in self.target.blocks + self.draft.blocks:
            block.attention.position = self.position
            block.attention.args.position = self.position.data_ptr()
        statuses = list(self.target.sampler.extra_statuses) + [
            self.draft.embedding.status,
            self.draft.markov.failure,
        ]
        for block in self.draft.blocks:
            statuses.extend(
                (
                    block.moe.status,
                    block.moe.tp_exchange.status,
                    block.attention.inbox.status,
                )
            )
        self.target.sampler = GreedyVerifyM8(
            self.device,
            statuses,
            synchronize_status=True,
            process_group=process_group,
            rows=rows,
        )
        self.tree_meta = None
        if tree_mode:
            if not self.sampling_config.greedy:
                raise ValueError("tree speculative verify requires greedy sampling")
            self.tree_meta = torch.zeros((1, 4), dtype=torch.int32, device=self.device)
            for block in self.target.blocks:
                block.attention.bind_tree(self.tree_meta[0])
            self.target.sampler.tree_meta = self.tree_meta
            self.draft.tree_meta = self.tree_meta
            self.draft.tree_mode = tree_mode
            self.draft.linear_thresh = float(tree_linear_thresh)
        self.commit_table = self.make_commit_table(tree=bool(tree_mode))
        self.loaded = False

    def make_commit_table(self, *, tree=False):
        table = []
        for block in self.target.blocks:
            a = block.attention
            values = (
                a.ring,
                a.window,
                a.past_u,
                a.past_g,
                a.u,
                a.g,
                a.weights.get("attn.compressor.ape"),
                a.past_iu,
                a.past_ig,
                a.iu,
                a.ig,
                a.weights.get("attn.indexer.compressor.ape"),
            )
            if tree:
                values = values + (
                    a.cache,
                    a.icache,
                    a.ik_payload,
                    a.ik_scale,
                    a.br_cache,
                    a.br_icache,
                    a.br_ik_payload,
                    a.br_ik_scale,
                )
            table.append([t.data_ptr() if t is not None else 0 for t in values])
        return torch.tensor(table, dtype=torch.int64, device=self.device)

    def import_prefix(self, target_states, draft_rings, anchor, *, position=None):
        """Reset a request outside replay, optionally at a new prefix length."""
        position = self.start_pos if position is None else position
        if (
            not isinstance(position, int)
            or isinstance(position, bool)
            or not 0 <= position <= self.max_position - self.max_new_tokens - (self.rows - 1)
        ):
            raise ValueError(
                "prefix position must leave room for the output budget and verify window"
            )
        # A timed-out mailbox cannot be recovered by resetting one request. All
        # TP ranks must rebuild their communication owner together. Healthy
        # request resets preserve the monotonically increasing mailbox epochs.
        self.draft.markov.check_healthy()
        for block in self.target.blocks + self.draft.blocks:
            if (
                block.attention.inbox.status.item()
                or block.moe.tp_exchange.status.item()
            ):
                raise RuntimeError(
                    "TP mailbox failed; collectively rebuild DSparkM8 before reuse"
                )
        if (
            len(draft_rings) != 3
            or not isinstance(anchor, int)
            or not 0 <= anchor < 129280
        ):
            raise ValueError(
                "SGLang prefix requires three draft rings and one valid anchor"
            )
        for ring in draft_rings:
            require_tensor(
                ring,
                (128, 512),
                torch.bfloat16,
                self.device,
                "SGLang draft context ring",
            )
        self.target.import_prefix(target_states, position)
        for block, ring in zip(self.draft.blocks, draft_rings):
            block.attention.ring.copy_(ring)
        self.control.copy_(
            torch.tensor(
                [
                    position,
                    anchor,
                    1,
                    self.max_new_tokens,
                    int(
                        self.max_new_tokens == 1
                        or (anchor == self.eos and not self.ignore_eos)
                    ),
                    0,
                    0,
                    0,
                    self.eos,
                    int(self.ignore_eos),
                    self.max_position,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                dtype=torch.int64,
                device=self.device,
            )
        )
        self.tokens.fill_(-1)
        self.tokens[0] = anchor
        self.loaded = True

    def __call__(self):
        if not self.loaded:
            raise RuntimeError(
                "import the actual SGLang target and draft prefill caches first"
            )
        self.launch("Begin", (self.control, self.draft_ids, self.verify_ids))
        self.draft(self.draft_ids, self.verify_ids)
        return self.verify_after_draft()

    def verify_after_draft(self):
        self.target(self.verify_ids)
        if self.sampling is not None:
            self.sampling(
                self.target.logits,
                self.draft.corrected,
                self.control,
                self.verify_ids,
                self.target.sampler.sampled,
                self.target.sampler.count,
                self.target.status,
            )
        self.launch(
            "Decide",
            (
                self.control,
                self.target.sampler.count,
                self.target.sampler.sampled,
                self.target.status,
                self.tokens,
            ),
        )
        if self.tree_meta is not None:
            self.launch(
                "CommitTargetTree",
                (self.control, self.commit_table, self.tree_meta),
            )
        else:
            self.launch("CommitTarget", (self.control, self.commit_table))
        # This V4 checkpoint has hc_pre_from_prev_sublayer=False: SGLang captures
        # completed outputs of layers 40/41/42 (V4.1 uses a different boundary).
        taps = tuple(self.target.blocks[i].ffn_hc.residual_out for i in (40, 41, 42))
        self.draft.commit_context(taps, self.control)
        self.launch("Advance", (self.control, self.tokens))
        return self.tokens
