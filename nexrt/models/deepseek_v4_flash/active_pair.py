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

"""Whole-round BS2–4 M4/M6 (and BS2 M8) subbatch dispatch with dynamic slot admission."""

import ctypes as ct
from functools import partial
from itertools import combinations

import torch

from .batch2_dspark import DSparkBatch, draft_commit_table, target_commit_table
from .dspark import DSparkM8, library as dspark_library
from .sampling import SamplingConfig
from .shared_setup import symmetric_overflow
from .validation import require_current_device, require_tensor


def _blocks(model):
    return model.target.blocks + model.draft.blocks


class ActivePairRounds:
    """All TP ranks replay the same pre-round mask, one complete graph at a time.

    Supports BS ∈ {2, 3, 4} at M ∈ {4, 6} (plus BS=2, M=8), greedy or stochastic
    (including mixed greedy + stochastic batches), and continuous dynamic slot
    admission/retirement across physical slots 0..B-1 without recapturing graphs.
    """

    def __init__(self, full, checkpoint):
        b, r = full.batch_size, full.rows
        if (b not in (2, 3, 4) or r not in (4, 6)) and not (b == 2 and r == 8):
            raise ValueError("ActivePairRounds requires BS2–4 M4/M6 (or BS2 M8)")
        self.full = full
        self.batch_size = b
        self.max_mask = (1 << b) - 1
        self._bridge_lib = dspark_library(rows=4, batch_size=2)
        slots = sorted(range(b), key=full.start_positions.__getitem__, reverse=True)
        proto_sampling = (
            None
            if full.sampling is None
            else next(c for c in full.sampling_config if not c.greedy)
        )
        kwargs = {
            "rows": r,
            "max_position": full.max_position,
            "process_group": full.draft.group,
            "sampling": proto_sampling,
            "tree": getattr(full, "tree_mode", 0),
            "tree_linear_thresh": getattr(full.draft, "linear_thresh", 0.42),
        }

        def batch(width):
            selected = slots[:width]
            return DSparkBatch(
                checkpoint,
                full.device,
                start_positions=[full.start_positions[i] for i in selected],
                max_new_tokens=[full.budgets[i] for i in selected],
                _cache_blocks=[
                    [blk.attention.owners[i] for i in selected] for blk in _blocks(full)
                ],
                **kwargs,
            )

        with symmetric_overflow():
            self.triple = batch(3) if b >= 4 else None
            self.pair = batch(2) if b >= 3 else full
            longest = slots[0]
            # The original token row and its budget are bound per replay. The
            # longest prefix may have less space than another request's budget.
            self.single = DSparkM8(
                checkpoint,
                full.device,
                start_pos=full.start_positions[longest],
                max_new_tokens=min(
                    max(full.budgets),
                    full.max_position - full.start_positions[longest] - (r - 1),
                ),
                _cache_blocks=[blk.attention.owners[longest] for blk in _blocks(full)],
                **kwargs,
            )
        if b == 4:
            self.models = (self.single, self.pair, self.triple, self.full)
        elif b == 3:
            self.models = (self.single, self.pair, self.full)
        else:
            self.models = (self.single, self.full)
        self.graphs = {}
        self.commit_tables = {}

    def _bind(self, model, slots):
        single = len(slots) == 1
        for compact, original in zip(_blocks(model), _blocks(self.full), strict=True):
            dest, source = compact.attention, original.attention
            owners = (dest,) if single else dest.owners
            for i, (owner, slot) in enumerate(zip(owners, slots, strict=True)):
                for name in (
                    "ring",
                    "cache",
                    "past_u",
                    "past_g",
                    "past_iu",
                    "past_ig",
                    "icache",
                    "ik_payload",
                    "ik_scale",
                ):
                    tensor = getattr(source.owners[slot], name)
                    if tensor is not None:
                        setattr(owner, name, tensor)
                        setattr(owner.args, name, tensor.data_ptr())
                        if not single:
                            setattr(dest.args[i], name, tensor.data_ptr())
        is_tree = bool(getattr(model, "tree_mode", 0))
        if single:
            model.tokens = self.full.tokens[slots[0]]
            model.commit_table = model.make_commit_table(tree=is_tree)
            model.draft.commit_table = model.draft.make_commit_table()
        else:
            model.tokens = self.full.tokens[slots[0] :]
            model.commit_table = target_commit_table(model.target, tree=is_tree)
            model.draft.commit_table = draft_commit_table(
                model.draft.blocks, model.draft.context_kv, model.rows, model.device
            )
        # Each executable embeds its own device table addresses.
        self.commit_tables[slots] = model.commit_table, model.draft.commit_table
        model.loaded = model.target.prefix_loaded = True

    def _record_subbatch(self, model, slots):
        mask = sum(1 << s for s in slots)
        stream = ct.c_void_p(torch.cuda.current_stream(self.full.device).cuda_stream)
        sub_sp = 0 if model.sampling is None else model.sampling.params.data_ptr()
        full_sp = (
            0 if self.full.sampling is None else self.full.sampling.params.data_ptr()
        )
        sub_sd = 0 if model.sampling is None else model.sampling.seed.data_ptr()
        full_sd = (
            0 if self.full.sampling is None else self.full.sampling.seed.data_ptr()
        )
        rc = self._bridge_lib.DsparkPackSubbatch(
            ct.c_void_p(model.control.data_ptr()),
            ct.c_void_p(self.full.control.data_ptr()),
            ct.c_void_p(sub_sp),
            ct.c_void_p(full_sp),
            ct.c_void_p(sub_sd),
            ct.c_void_p(full_sd),
            int(mask),
            int(self.batch_size),
            int(self.full.tokens.stride(0)),
            stream,
        )
        if rc:
            raise RuntimeError(f"DsparkPackSubbatch failed: CUDA error {rc}")
        model()
        rc = self._bridge_lib.DsparkFinishSubbatch(
            ct.c_void_p(self.full.control.data_ptr()),
            ct.c_void_p(model.control.data_ptr()),
            int(mask),
            int(self.batch_size),
            stream,
        )
        if rc:
            raise RuntimeError(f"DsparkFinishSubbatch failed: CUDA error {rc}")

    def _capture_graph(self, mask, forward):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        self.graphs[mask] = graph

    def _capture_all(self, restore):
        if self.graphs:
            raise RuntimeError("capture active-pair graphs once per owner")
        restore()
        self.full()
        torch.cuda.synchronize(self.full.device)
        restore()
        self._capture_graph(self.max_mask, self.full)
        for width, model in enumerate(self.models[:-1], start=1):
            for slots in combinations(range(self.batch_size), width):
                self._bind(model, slots)
                forward = partial(self._record_subbatch, model, slots)
                if slots == tuple(range(width)):
                    forward()
                    torch.cuda.synchronize(self.full.device)
                    restore()
                self._capture_graph(sum(1 << i for i in slots), forward)

    def capture(self, target_states, draft_rings, anchors, *, positions=None):
        def restore():
            self.full.import_prefix(
                target_states, draft_rings, anchors, positions=positions
            )

        self._capture_all(restore)
        return self

    def capture_pool(self):
        """Capture all 2^B - 1 subbatch graphs ahead of request arrival; leave all slots retired."""
        require_current_device(self.full.device)
        b = self.batch_size

        def reset_empty():
            controls = [
                [
                    0,
                    1,
                    1,
                    2,
                    0,
                    0,
                    0,
                    0,
                    self.full.eos[i],
                    1,
                    self.full.max_position,
                    self.full.max_new_tokens,
                    0,
                    0,
                    0,
                    0,
                ]
                for i in range(b)
            ]
            self.full.control.copy_(
                torch.tensor(controls, device=self.full.device, dtype=torch.int64)
            )
            self.full.tokens.fill_(-1)
            self.full.tokens[:, 0] = 1
            self.full.loaded = self.full.target.prefix_loaded = True

        self._capture_all(reset_empty)
        reset_empty()
        self.full.control[:, 4] = 1
        self.full.control[:, 6] = 0
        self.full.tokens.fill_(-1)
        return self

    def _check_healthy(self):
        for model in self.models:
            model.draft.markov.check_healthy()
            for block in _blocks(model):
                if (
                    block.attention.inbox.status.item()
                    or block.moe.tp_exchange.status.item()
                ):
                    raise RuntimeError(
                        "TP mailbox failed; collectively rebuild ActivePairRounds"
                    )

    def admit_slot(
        self,
        slot: int,
        *,
        bridge=None,
        handoff: dict | None = None,
        req_pool_idx: int | None = None,
        target_state: dict | None = None,
        draft_rings=None,
        position: int | None = None,
        anchor: int | None = None,
        max_new_tokens: int | None = None,
        eos_token_id: int | None = None,
        ignore_eos: bool | None = None,
        sampling: SamplingConfig | None = None,
        clear_tail: bool = False,
        **bridge_kwargs,
    ):
        """Admit a newly prefilled request into physical `slot` without disturbing active peers."""
        require_current_device(self.full.device)
        if type(slot) is not int or not 0 <= slot < self.batch_size:
            raise ValueError(f"slot must be in 0..{self.batch_size - 1}")
        self._check_healthy()
        if bridge is not None:
            if handoff is not None:
                bridge.import_handoff(
                    self.full,
                    slot,
                    handoff,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    ignore_eos=ignore_eos,
                    sampling=sampling,
                    clear_tail=clear_tail,
                    **bridge_kwargs,
                )
            else:
                if req_pool_idx is None or position is None or anchor is None:
                    raise ValueError(
                        "bridge admit_slot requires handoff or (req_pool_idx, position, anchor)"
                    )
                bridge.import_slot(
                    self.full,
                    slot,
                    req_pool_idx=req_pool_idx,
                    position=position,
                    anchor=anchor,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    ignore_eos=ignore_eos,
                    sampling=sampling,
                    clear_tail=clear_tail,
                    **bridge_kwargs,
                )
            return

        if target_state is None or draft_rings is None or position is None or anchor is None:
            raise ValueError(
                "dict admit_slot requires target_state, draft_rings, position, and anchor"
            )
        budget = self.full.budgets[slot] if max_new_tokens is None else int(max_new_tokens)
        eos = self.full.eos[slot] if eos_token_id is None else int(eos_token_id)
        ign = self.full.ignore_eos[slot] if ignore_eos is None else bool(ignore_eos)
        if not 1 <= budget <= self.full.tokens.shape[1]:
            raise ValueError("budget exceeds allocated token capacity")
        if not 0 <= position <= self.full.max_position - budget - (self.full.rows - 1):
            raise ValueError("position leaves insufficient room for budget and verify window")
        if not 0 <= anchor < 129280 or len(draft_rings) != 3:
            raise ValueError("admit_slot requires valid anchor and 3 draft rings")
        for ring in draft_rings:
            require_tensor(ring, (128, 512), torch.bfloat16, self.full.device, "draft ring")
        if set(target_state) != set(range(43)):
            raise ValueError("target_state must contain all 43 target layers")
        for layer, block in enumerate(self.full.target.blocks):
            attn = block.attention.owners[slot]
            src_layer = target_state[layer]
            if "attention" in src_layer:
                src_layer = src_layer["attention"]
            for name, value in src_layer.items():
                dest = getattr(attn, name)
                if name in ("cache", "icache", "ik_payload", "ik_scale") and value.shape[0] <= dest.shape[0]:
                    if clear_tail:
                        dest.fill_(1.0 if name == "ik_scale" else 0)
                    dest[: value.shape[0]].copy_(value)
                else:
                    dest.copy_(value)
        for block, ring in zip(self.full.draft.blocks, draft_rings):
            block.attention.owners[slot].ring.copy_(ring)
        if self.full.sampling is not None:
            cfg = self.full.sampling_config[slot] if sampling is None else sampling
            if not isinstance(cfg, SamplingConfig):
                raise TypeError("sampling must be a SamplingConfig")
            self.full.sampling.params[slot].copy_(
                torch.tensor(
                    [
                        max(cfg.temperature, 1e-5),
                        cfg.top_p,
                        1 if cfg.greedy else (129280 if cfg.top_k == -1 else cfg.top_k),
                        cfg.min_p,
                        max(cfg.temperature, 1e-5),
                    ],
                    device=self.full.device,
                    dtype=torch.float32,
                )
            )
            self.full.sampling.seed[slot] = cfg.seed
        elif sampling is not None and not sampling.greedy:
            raise ValueError("cannot admit stochastic request into greedy-only pool")
        done = int(budget == 1 or (anchor == eos and not ign))
        self.full.control[slot].copy_(
            torch.tensor(
                [
                    position,
                    anchor,
                    1,
                    budget,
                    done,
                    0,
                    0,
                    0,
                    eos,
                    int(ign),
                    self.full.max_position,
                    self.full.tokens.stride(0),
                    0,
                    0,
                    0,
                    0,
                ],
                device=self.full.device,
                dtype=torch.int64,
            )
        )
        if clear_tail:
            self.full.tokens[slot].fill_(-1)
        self.full.tokens[slot, 0] = anchor
        self.full.loaded = self.full.target.prefix_loaded = True

    def retire_slot(self, slot: int):
        """Mark physical `slot` retired (done=1, count=0) between rounds."""
        if type(slot) is not int or not 0 <= slot < self.batch_size:
            raise ValueError(f"slot must be in 0..{self.batch_size - 1}")
        self.full.control[slot, 4] = 1
        self.full.control[slot, 6] = 0

    def live_mask(self) -> int:
        """Return the current bitmask (0 .. 2^B - 1) of non-retired slots."""
        done = self.full.control[:, 4].tolist()
        return sum(1 << i for i, d in enumerate(done) if not d)

    def step(self) -> int:
        """Advance all live slots by one complete round using the exact survivor graph."""
        mask = self.live_mask()
        if mask:
            self.replay(mask)
        return mask

    def replay(self, live_mask):
        """Replay the captured graph for `live_mask` (1 .. 2^B - 1)."""
        if type(live_mask) is not int or not 0 < live_mask <= self.max_mask:
            raise ValueError(
                f"expected a nonempty {self.batch_size}-slot scheduler live mask"
            )
        if not self.graphs:
            raise ValueError("capture this owner before replay")
        self.graphs[live_mask].replay()

    def close(self):
        """Release graph-held NCCL resources before destroying the process group."""
        torch.cuda.synchronize(self.full.device)
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        self.commit_tables.clear()
