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

"""Wave 9.1: Confidence-switched co-resident M=4/6/8 DSpark dispatch on BS=1 and BS=2.

All co-resident verify widths share a single set of 43 target + 3 MTP draft KV/compressor
cache blocks, one control tensor, one output token buffer, and (when stochastic) one
sampling parameter/seed state. An in-graph epilogue warp updates EMA acceptance and
draft-confidence state on GPU and writes [next_width, live_mask] to mapped pinned memory
with zero CUDA Graph host nodes and zero cross-width KV copy.
"""

import ctypes as ct

import torch

from .batch2_dspark import DSparkBatch
from .dspark import DSparkM8, library as dspark_library
from .sampling import SamplingConfig
from .shared_setup import symmetric_overflow
from .validation import require_current_device


def _all_blocks(model):
    return model.target.blocks + model.draft.blocks


class AdaptiveDSpark:
    """Co-resident confidence-gated M ∈ {4, 6, 8} speculative decode runner (BS=1 or BS=2)."""

    def __init__(
        self,
        checkpoint,
        device,
        *,
        start_pos=None,
        start_positions=None,
        max_position,
        widths=(4, 6, 8),
        initial_width=None,
        max_new_tokens=128,
        eos_token_id=1,
        ignore_eos=False,
        sampling=None,
        process_group=None,
        tree_m8=True,
        tree_linear_thresh=0.42,
        up_conf_m6=0.62,
        up_conf_m8=0.72,
        down_al_m4=None,
    ):
        if (start_pos is None) == (start_positions is None):
            raise ValueError("Specify exactly one of start_pos (BS=1) or start_positions (BS=2)")
        if start_pos is not None:
            self.batch_size = 1
            self.start_positions = (int(start_pos),)
        else:
            pos_tuple = tuple(int(p) for p in start_positions)
            if len(pos_tuple) != 2:
                raise ValueError("AdaptiveDSpark batched mode strictly targets BS=2 (where M=4/6/8 exist)")
            self.batch_size = 2
            self.start_positions = pos_tuple

        widths = tuple(sorted(set(int(w) for w in widths)))
        if not widths or any(w not in (4, 6, 8) for w in widths):
            raise ValueError("widths must be a non-empty subset of (4, 6, 8)")
        self.widths = widths
        self.initial_width = (
            (6 if 6 in widths else widths[0])
            if initial_width is None
            else int(initial_width)
        )
        if self.initial_width not in self.widths:
            raise ValueError("initial_width must be in widths")

        self.device = torch.device(device)
        require_current_device(self.device)
        self.max_position = int(max_position)
        self._util_lib = dspark_library(rows=4, batch_size=2)

        # Determine whether sampling is purely greedy (tree M8 is greedy-only).
        if sampling is None:
            is_greedy = True
        elif isinstance(sampling, SamplingConfig):
            is_greedy = sampling.greedy
        else:
            is_greedy = all(c.greedy for c in sampling)

        if not is_greedy:
            self.tree_m8_mode = 0
        else:
            self.tree_m8_mode = (3 if tree_m8 else 0) if isinstance(tree_m8, bool) else int(tree_m8)

        # Build the widest owner first so max_new_tokens validation leaves room for max(widths)-1.
        primary_w = max(self.widths)
        self.models = {}

        def _make_model(w, cache_blocks=None):
            use_tree = self.tree_m8_mode if w == 8 else 0
            if self.batch_size == 1:
                return DSparkM8(
                    checkpoint,
                    self.device,
                    start_pos=self.start_positions[0],
                    max_position=self.max_position,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=eos_token_id,
                    ignore_eos=ignore_eos,
                    sampling=sampling,
                    process_group=process_group,
                    rows=w,
                    tree=use_tree,
                    tree_linear_thresh=tree_linear_thresh,
                    _cache_blocks=cache_blocks,
                )
            return DSparkBatch(
                checkpoint,
                self.device,
                start_positions=self.start_positions,
                max_position=self.max_position,
                rows=w,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                ignore_eos=ignore_eos,
                sampling=sampling,
                process_group=process_group,
                tree=use_tree,
                tree_linear_thresh=tree_linear_thresh,
                _cache_blocks=cache_blocks,
            )

        primary = _make_model(primary_w, cache_blocks=None)
        self.primary = primary
        self.models[primary_w] = primary

        shared_caches = (
            [blk.attention for blk in _all_blocks(primary)]
            if self.batch_size == 1
            else [blk.attention.owners for blk in _all_blocks(primary)]
        )

        with symmetric_overflow():
            for w in self.widths:
                if w == primary_w:
                    continue
                sec = _make_model(w, cache_blocks=shared_caches)
                self._bind_shared_state(sec, primary)
                self.models[w] = sec

        # Calibrated H200 round costs (ms) for BS=1 and BS=2.
        if self.batch_size == 1:
            costs = (3.97, 4.17, 4.35 if self.tree_m8_mode else 4.37)
            default_down_m4 = 2.0
        else:
            costs = (4.43, 5.33, 5.65 if self.tree_m8_mode else 5.71)
            default_down_m4 = 2.35

        self.down_al_m4 = float(default_down_m4 if down_al_m4 is None else down_al_m4)
        self.up_conf_m6 = float(up_conf_m6)
        self.up_conf_m8 = float(up_conf_m8)
        self.costs = costs

        allowed_mask = (
            (1 if 4 in self.widths else 0)
            | (2 if 6 in self.widths else 0)
            | (4 if 8 in self.widths else 0)
        )
        self.allowed_mask = allowed_mask

        self.state_f = torch.zeros(8, dtype=torch.float32, device=self.device)
        self.state_i = torch.zeros(8, dtype=torch.int32, device=self.device)
        self.pinned_out = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self._pinned_ptr = ct.c_void_p(self.pinned_out.data_ptr())
        self._step_event = torch.cuda.Event(enable_timing=False)
        self.graphs = {}
        self.width_trace = []
        self._reset_controller()

    @property
    def control(self):
        return self.primary.control

    @property
    def tokens(self):
        return self.primary.tokens

    def _bind_shared_state(self, sec, primary):
        sec.control = primary.control
        sec.tokens = primary.tokens
        sec.draft.control = primary.control
        if self.batch_size == 1:
            sec.position = sec.control[:1]
            for blk in _all_blocks(sec):
                blk.attention.position = sec.position
                blk.attention.args.position = sec.position.data_ptr()
        else:
            sec.positions = tuple(sec.control[i, :1] for i in range(self.batch_size))
            done_views = tuple(sec.control[i, 4:5] for i in range(self.batch_size))
            for blk in _all_blocks(sec):
                blk.attention.bind_positions(sec.positions, done=done_views)
                blk.moe.router_control = sec.control
        if primary.sampling is not None and sec.sampling is not None:
            sec.sampling.params = primary.sampling.params
            sec.sampling.seed = primary.sampling.seed

    def _mark_all_loaded(self):
        for m in self.models.values():
            m.loaded = True
            m.target.prefix_loaded = True

    def _reset_controller(self, live_mask=None):
        if live_mask is None:
            live_mask = (1 << self.batch_size) - 1
        self.state_f.copy_(
            torch.tensor(
                [
                    3.4,
                    0.68,
                    self.costs[0],
                    self.costs[1],
                    self.costs[2],
                    self.up_conf_m6,
                    self.up_conf_m8,
                    self.down_al_m4,
                ],
                dtype=torch.float32,
                device=self.device,
            )
        )
        self.state_i.copy_(
            torch.tensor(
                [self.allowed_mask, self.initial_width, 0, 0, 0, 0, 0, 0],
                dtype=torch.int32,
                device=self.device,
            )
        )
        self.pinned_out[0] = self.initial_width
        self.pinned_out[1] = int(live_mask)
        self.width_trace.clear()

    def _compute_live_mask_host(self):
        if self.batch_size == 1:
            return 0 if int(self.primary.control[4].item()) else 1
        done = self.primary.control[:, 4].tolist()
        return sum((1 << i) for i, d in enumerate(done) if not d)

    def import_prefix(self, target_states, draft_rings, anchor_or_anchors, *, position=None, positions=None):
        if self.batch_size == 1:
            self.primary.import_prefix(
                target_states, draft_rings, anchor_or_anchors, position=position
            )
        else:
            self.primary.import_prefix(
                target_states, draft_rings, anchor_or_anchors, positions=positions
            )
        self._mark_all_loaded()
        torch.cuda.current_stream(self.device).synchronize()
        self._reset_controller(live_mask=self._compute_live_mask_host())

    def admit_from_bridge(self, bridge, *, slot: int = 0, handoff: dict | None = None, **kwargs):
        """Zero-host-copy KV bridge import into the shared cache owner."""
        slot = int(slot)
        if self.batch_size == 1 and slot != 0:
            raise ValueError("AdaptiveDSpark(BS=1) only supports slot=0")
        if not 0 <= slot < self.batch_size:
            raise ValueError(f"slot {slot} out of range for batch_size={self.batch_size}")
        if handoff is not None:
            bridge.import_handoff(self.primary, slot, handoff, **kwargs)
        else:
            bridge.import_slot(self.primary, slot, **kwargs)
        self._mark_all_loaded()
        torch.cuda.current_stream(self.device).synchronize()
        self._reset_controller(live_mask=self._compute_live_mask_host())

    def _launch_adaptive_epilogue(self, w):
        model = self.models[w]
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        is_tree = 1 if self.tree_m8_mode == 1 else (2 if self.tree_m8_mode >= 2 else 0)
        rc = self._util_lib.DsparkAdaptiveUpdate(
            ct.c_void_p(self.primary.control.data_ptr()),
            ct.c_void_p(model.draft.confidence.data_ptr()),
            ct.c_void_p(self.state_f.data_ptr()),
            ct.c_void_p(self.state_i.data_ptr()),
            self._pinned_ptr,
            self.batch_size,
            int(w),
            is_tree,
            stream,
        )
        if rc:
            raise RuntimeError(f"DsparkAdaptiveUpdate failed: CUDA error {rc}")

    def capture(
        self,
        target_states=None,
        draft_rings=None,
        anchor_or_anchors=None,
        *,
        position=None,
        positions=None,
        keep_graph=False,
    ):
        """Warm and capture all co-resident width graphs (0 host nodes), restoring initial state."""
        if target_states is not None:
            self.import_prefix(
                target_states,
                draft_rings,
                anchor_or_anchors,
                position=position,
                positions=positions,
            )
        elif not self.primary.loaded:
            # Synthesize a dummy retired state at start_positions for pool-style capture,
            # matching ActivePairRounds.capture_pool.
            self._seed_dummy_capture_state()

        # Snapshot mutable prefix buffers once so every width warms and captures cleanly.
        saved_ctl = self.primary.control.clone()
        saved_tok = self.primary.tokens.clone()
        cur_positions = (
            [int(self.primary.control[0].item())]
            if self.batch_size == 1
            else [int(self.primary.control[i, 0].item()) for i in range(self.batch_size)]
        )
        owners_list = (
            [[blk.attention] for blk in _all_blocks(self.primary)]
            if self.batch_size == 1
            else [list(blk.attention.owners) for blk in _all_blocks(self.primary)]
        )
        saved_attn = []
        for layer_idx, owners in enumerate(owners_list):
            layer_snap = []
            for req_idx, o in enumerate(owners):
                snap = {"ring": o.ring.clone()}
                if layer_idx < 43 and o.ratio:
                    j0 = max(0, cur_positions[req_idx] // o.ratio)
                    j1 = min(o.cache.shape[0], j0 + 3)
                    snap["j_slice"] = (j0, j1)
                    snap["cache"] = o.cache[j0:j1].clone()
                    snap["past_u"] = o.past_u.clone()
                    snap["past_g"] = o.past_g.clone()
                    if o.ratio == 4:
                        snap["icache"] = o.icache[j0:j1].clone()
                        snap["ik_payload"] = o.ik_payload[j0:j1].clone()
                        snap["ik_scale"] = o.ik_scale[j0:j1].clone()
                        snap["past_iu"] = o.past_iu.clone()
                        snap["past_ig"] = o.past_ig.clone()
                layer_snap.append(snap)
            saved_attn.append(layer_snap)

        def _restore():
            self.primary.control.copy_(saved_ctl)
            self.primary.tokens.copy_(saved_tok)
            for layer_idx, (owners, layer_snap) in enumerate(zip(owners_list, saved_attn)):
                for o, snap in zip(owners, layer_snap):
                    o.ring.copy_(snap["ring"])
                    if "j_slice" in snap:
                        j0, j1 = snap["j_slice"]
                        o.cache[j0:j1].copy_(snap["cache"])
                        o.past_u.copy_(snap["past_u"])
                        o.past_g.copy_(snap["past_g"])
                        if "icache" in snap:
                            o.icache[j0:j1].copy_(snap["icache"])
                            o.ik_payload[j0:j1].copy_(snap["ik_payload"])
                            o.ik_scale[j0:j1].copy_(snap["ik_scale"])
                            o.past_iu.copy_(snap["past_iu"])
                            o.past_ig.copy_(snap["past_ig"])
            self._mark_all_loaded()

        self.graphs.clear()
        for w in self.widths:
            model = self.models[w]
            _restore()
            self._reset_controller()
            model()
            self._launch_adaptive_epilogue(w)
            torch.cuda.synchronize(self.device)
            _restore()
            self._reset_controller()
            g = torch.cuda.CUDAGraph(keep_graph=keep_graph)
            with torch.cuda.graph(g):
                model()
                self._launch_adaptive_epilogue(w)
            torch.cuda.synchronize(self.device)
            self.graphs[w] = g

        _restore()
        torch.cuda.synchronize(self.device)
        self._reset_controller(live_mask=self._compute_live_mask_host())
        return self

    def _seed_dummy_capture_state(self):
        max_new = (
            self.primary.max_new_tokens
            if self.batch_size == 1
            else max(self.primary.budgets)
        )
        if self.batch_size == 1:
            p = self.start_positions[0]
            self.primary.control.copy_(
                torch.tensor(
                    [p, 0, 1, max_new, 0, 0, 0, 0, self.primary.eos, int(self.primary.ignore_eos), self.max_position, 0, 0, 0, 0, 0],
                    dtype=torch.int64,
                    device=self.device,
                )
            )
            self.primary.tokens.fill_(-1)
            self.primary.tokens[0] = 0
        else:
            rows = []
            for i, p in enumerate(self.start_positions):
                rows.append(
                    [
                        p,
                        0,
                        1,
                        self.primary.budgets[i],
                        0,
                        0,
                        0,
                        0,
                        self.primary.eos[i],
                        int(self.primary.ignore_eos[i]),
                        self.max_position,
                        max_new,
                        0,
                        0,
                        0,
                        0,
                    ]
                )
            self.primary.control.copy_(torch.tensor(rows, dtype=torch.int64, device=self.device))
            self.primary.tokens.fill_(-1)
            self.primary.tokens[:, 0] = 0
        self._mark_all_loaded()

    def live_mask(self):
        return int(self.pinned_out[1].item())

    def current_width(self):
        return int(self.pinned_out[0].item())

    def step(self):
        """Execute one adaptive round and return (executed_width, next_width, live_mask)."""
        live = int(self.pinned_out[1].item())
        if live == 0:
            return 0, int(self.pinned_out[0].item()), 0
        w = int(self.pinned_out[0].item())
        if w not in self.graphs:
            w = self.initial_width
        self.graphs[w].replay()
        self._step_event.record()
        self._step_event.synchronize()
        next_w = int(self.pinned_out[0].item())
        next_live = int(self.pinned_out[1].item())
        self.width_trace.append(w)
        return w, next_w, next_live

    def run_to_completion(self, max_rounds=None):
        rounds = 0
        while self.live_mask() != 0:
            if max_rounds is not None and rounds >= max_rounds:
                break
            self.step()
            rounds += 1
        return self.tokens

    def stats(self):
        si = self.state_i.cpu().tolist()
        sf = self.state_f.cpu().tolist()
        total_rounds = si[4] + si[5] + si[6]
        return {
            "rounds_m4": si[4],
            "rounds_m6": si[5],
            "rounds_m8": si[6],
            "total_rounds": total_rounds,
            "total_accepted_tokens": si[7],
            "mean_al": (si[7] / (total_rounds * self.batch_size)) if total_rounds > 0 else 0.0,
            "ema_al": sf[0],
            "ema_conf": sf[1],
            "width_trace": list(self.width_trace),
        }
