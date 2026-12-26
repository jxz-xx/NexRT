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

"""Instrumented SGLang DSpark server: reference capture only, never timing.

Run under the SGLang environment with --speculative-num-draft-tokens 8 and
--disable-cuda-graph. Only requests whose rid starts with dsv4-dspark-fixture
are recorded. Both prefill and the complete draft-context preparation execute
in SGLang, including its actual packed cache writer.
"""

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.tools.sglang_capture import capture_state

ACTIVE = None
RECORD = {}
RINGS = None
ROUND = 0
INSTALLED = set()
LAYER_IDS = {}
CURRENT_BATCH = None
ATTENTION_DIAGNOSTIC = None


def install_attention_hooks(worker):
    """Record real operator boundaries and caches at a selected verify round."""
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.models import deepseek_v4 as model_module

    if getattr(worker, "_diagnostic_installed", False):
        return
    worker._diagnostic_installed = True
    # Capture the actual indexer scores and selected set without substituting
    # a second top-k algorithm. Only the requested diagnostic round records it.
    import flashinfer
    for name in ("top_k", "top_k_page_table_transform"):
        original_topk = getattr(flashinfer, name)

        def topk(*args, original=original_topk, name=name, **kwargs):
            result = original(*args, **kwargs)
            if ATTENTION_DIAGNOSTIC is not None:
                slot = RECORD.setdefault(ATTENTION_DIAGNOSTIC, {})
                slot["index_scores"] = host(args[0])
                if name == "top_k":
                    slot["index_selected_raw"] = host(result[1])
                else:
                    slot["index_page_table"] = host(args[1])
                    slot["index_lengths"] = host(args[2])
                    slot["index_page_size"] = kwargs["page_size"]
                    slot["index_selected_pages"] = host(kwargs["out"])
            return result

        setattr(flashinfer, name, topk)
    selected_round = int(os.environ.get("DSV4_DSPARK_DIAGNOSTIC_ROUND", "15"))
    for layer, block in enumerate(worker.model_runner.model.model.layers):
        attention = block.self_attn
        original = attention.forward

        def forward(*args, original=original, layer=layer, **kwargs):
            global ATTENTION_DIAGNOSTIC
            enabled = (
                ACTIVE is not None and ROUND == selected_round and "position" in RECORD
            )
            key = f"attention{layer}"
            if enabled:
                RECORD[key + "_prefix"] = capture_state(
                    worker.model_runner, CURRENT_BATCH, [layer], RECORD["position"]
                )[layer]["attention"]
            ATTENTION_DIAGNOSTIC = key if enabled else None
            try:
                result = original(*args, **kwargs)
                if enabled:
                    RECORD[key + "_after"] = capture_state(
                        worker.model_runner,
                        CURRENT_BATCH,
                        [layer],
                        RECORD["position"] + CURRENT_BATCH.input_ids.numel(),
                    )[layer]["attention"]
                return result
            finally:
                ATTENTION_DIAGNOSTIC = None

        attention.forward = forward
        for name in ("wqkv_a", "wq_a", "wkv", "q_norm", "wq_b", "wo_b"):
            module = getattr(attention, name, None)
            if module is None:
                continue

            def hook(module, inputs, output, name=name):
                if ATTENTION_DIAGNOSTIC is not None:
                    value = output[0] if isinstance(output, tuple) else output
                    if isinstance(value, torch.Tensor):
                        RECORD.setdefault(ATTENTION_DIAGNOSTIC, {})[name] = host(value)

            module.register_forward_hook(hook)
    old_core = DeepseekV4AttnBackend.forward

    def core(self, *args, **kwargs):
        if ATTENTION_DIAGNOSTIC is not None:
            RECORD.setdefault(ATTENTION_DIAGNOSTIC, {})["q"] = host(kwargs["q"])
        result = old_core(self, *args, **kwargs)
        if ATTENTION_DIAGNOSTIC is not None:
            RECORD[ATTENTION_DIAGNOSTIC]["core"] = host(result)
        return result

    DeepseekV4AttnBackend.forward = core
    old_woa = model_module._apply_wo_a_bf16_matmul

    def woa(o, *args, **kwargs):
        if ATTENTION_DIAGNOSTIC is not None:
            RECORD[ATTENTION_DIAGNOSTIC]["wo_a_input"] = host(o)
        result = old_woa(o, *args, **kwargs)
        if ATTENTION_DIAGNOSTIC is not None:
            RECORD[ATTENTION_DIAGNOSTIC]["wo_a"] = host(result)
        return result

    model_module._apply_wo_a_bf16_matmul = woa


def install_boundary_hooks(worker):
    from sglang.srt.models import deepseek_v4_boundary as boundary

    for name, layers in (
        ("target", worker.model_runner.model.model.layers),
        ("draft", worker.draft_model.stages),
    ):
        for i, layer in enumerate(layers):
            LAYER_IDS[id(layer)] = (name, i)
    if getattr(boundary, "_dspark_capture_installed", False):
        return
    boundary._dspark_capture_installed = True
    original_read, original_post = boundary.HcReadCall.read, boundary.HcUpdate.post

    def enabled(obj):
        return (
            ACTIVE is not None and "position" in RECORD and id(obj.layer) in LAYER_IDS
        )

    def slot(obj):
        name, index = LAYER_IDS[id(obj.layer)]
        return RECORD.setdefault(name + "_layers", {}).setdefault(index, {})

    def read(self, residual, *args, **kwargs):
        if enabled(self):
            slot(self)["attn_residual" if self.attention else "ffn_residual"] = host(
                residual
            )
        result = original_read(self, residual, *args, **kwargs)
        if enabled(self):
            key = "attn" if self.attention else "ffn"
            slot(self)[key + "_input"] = host(result[0])
            for field in ("post", "comb"):
                value = getattr(result[1], field, None)
                if isinstance(value, torch.Tensor):
                    slot(self)[key + "_" + field] = host(value)
        return result

    def post(self, output, state, **kwargs):
        if enabled(self):
            slot(self)["attn_output" if self.attention else "ffn_output"] = host(output)
        result = original_post(self, output, state, **kwargs)
        if enabled(self) and not self.attention:
            slot(self)["output"] = host(result)
        return result

    boundary.HcReadCall.read, boundary.HcUpdate.post = read, post


def host(t):
    return None if t is None else t.detach().cpu().clone()


def requested(batch):
    return len(batch.reqs) == 1 and batch.reqs[0].rid.startswith("dsv4-dspark-fixture")


def directory():
    path = Path(os.environ["DSV4_DSPARK_CAPTURE_DIR"]) / ACTIVE
    path.mkdir(parents=True, exist_ok=True)
    return path


def install_model_hooks(model):
    if id(model) in INSTALLED:
        return
    INSTALLED.add(id(model))
    old_forward = model.forward

    def forward(*args, **kwargs):
        result = old_forward(*args, **kwargs)
        if ACTIVE is not None:
            RECORD["draft_residual"] = host(result.hidden_states)
        return result

    model.forward = forward
    old_logits = model.compute_base_logits

    def logits(*args, **kwargs):
        result = old_logits(*args, **kwargs)
        if ACTIVE is not None:
            RECORD["base_logits"], RECORD["confidence_features"] = map(host, result)
        return result

    model.compute_base_logits = logits
    old_kv = model.project_commit_kv

    def kv(*args, **kwargs):
        result = old_kv(*args, **kwargs)
        if ACTIVE is not None:
            RECORD["target_hidden"] = host(kwargs["main_hidden"])
            RECORD["context_kv"] = list(map(host, result))
        return result

    model.project_commit_kv = kv


old_inject = TargetHiddenKvInjector._inject_mla


def inject(self, **kw):
    global RINGS
    old_inject(self, **kw)
    if ACTIVE is None:
        return
    from sglang.test.kernels.deepseek_v4.k_cache_reference import (
        dequantize_k_cache_paged_ref,
    )

    pool = kw["pool"]
    loc = kw["swa_loc"]
    if loc is None:
        loc = self.committed_swa_loc(
            **{k: v for k, v in kw.items() if k != "target_hidden" and k != "swa_loc"}
        )
    valid = loc >= 0
    positions, loc = kw["positions"][valid], loc[valid]
    # Prefill can write only its tail to a per-request ring. Consume the actual
    # writer locations, never reconstruct context KV from hidden states here.
    positions, loc = positions[-128:], loc[-128:]
    if RINGS is None:
        RINGS = [torch.zeros((128, 512), dtype=torch.bfloat16) for _ in range(3)]
    for i, stage in enumerate(self.draft_model.stages):
        kv = dequantize_k_cache_paged_ref(
            pool.get_swa_raw_buffer(stage.self_attn.layer_id),
            loc,
            pool.get_swa_key_page_size(),
        ).reshape(-1, 512)
        RINGS[i][host(positions).long() % 128] = host(kv)
    RECORD["draft_rings"] = [r.clone() for r in RINGS]


TargetHiddenKvInjector._inject_mla = inject


old_prefill = DSparkWorkerV2._forward_prefill


def prefill(self, batch, *args, **kwargs):
    global ACTIVE, RECORD, RINGS, ROUND
    if not requested(batch):
        return old_prefill(self, batch, *args, **kwargs)
    ACTIVE, RECORD = batch.reqs[0].rid, {}
    # A continuation chunk still needs the preceding chunk's last KV rows.
    # Only a fresh prefix starts a new ring; RECORD remains per-forward.
    if int(batch.prefix_lens[0]) == 0:
        RINGS, ROUND = None, 0
    install_model_hooks(self.draft_model)
    install_boundary_hooks(self)
    install_attention_hooks(self)
    result = old_prefill(self, batch, *args, **kwargs)
    context = int(batch.seq_lens[0])
    if context < len(batch.reqs[0].origin_input_ids):
        ACTIVE, RECORD = None, {}
        return result
    RECORD.update(
        context=context,
        anchor=int(result.next_token_ids[0]),
        layers=capture_state(self.model_runner, batch, list(range(43)), context),
        prompt_ids=list(batch.reqs[0].origin_input_ids),
        sglang_taps=list(self.model_runner.model.model.dspark_layers_to_capture),
    )
    torch.save(RECORD, directory() / f"prefill-rank{dist.get_rank()}.pt")
    print(f"DSpark capture: prefill {context}, rank {dist.get_rank()}", flush=True)
    ACTIVE, RECORD = None, {}
    return result


DSparkWorkerV2._forward_prefill = prefill


old_propose = DraftBlockProposer.propose


def propose(self, **kwargs):
    result = old_propose(self, **kwargs)
    if ACTIVE is not None:
        RECORD["draft_ids"] = host(result.draft_block_ids)
        RECORD["draft_tokens"] = host(result.draft_block.draft_tokens)
        RECORD["corrected_logits"] = host(result.draft_block.corrected_logits)
    return result


DraftBlockProposer.propose = propose


old_verify = TargetVerifyExecutor.run_non_compact


def verify(self, **kwargs):
    result = old_verify(self, **kwargs)
    if ACTIVE is not None:
        RECORD["verify_ids"] = host(kwargs["verify_ids_2d"])
        RECORD["target_logits"] = host(result.logits_output.next_token_logits)
        RECORD["verify_hidden"] = host(result.logits_output.hidden_states)
    return result


TargetVerifyExecutor.run_non_compact = verify


old_decode = DSparkWorkerV2._forward_decode


def decode(self, batch, *args, **kwargs):
    global ACTIVE, RECORD, ROUND, CURRENT_BATCH
    if not requested(batch):
        return old_decode(self, batch, *args, **kwargs)
    ACTIVE, RECORD = batch.reqs[0].rid, {"position": int(batch.seq_lens[0])}
    CURRENT_BATCH = batch
    result = old_decode(self, batch, *args, **kwargs)
    RECORD.update(
        emitted=host(result.next_token_ids),
        accepted=host(result.accept_lens),
        next_position=host(result.new_seq_lens),
    )
    torch.save(RECORD, directory() / f"round{ROUND:03d}-rank{dist.get_rank()}.pt")
    if dist.get_rank() == 0:
        print(
            f"DSpark capture: round {ROUND}, accepted {RECORD['accepted'].tolist()}",
            flush=True,
        )
    ROUND += 1
    ACTIVE, RECORD = None, {}
    return result


DSparkWorkerV2._forward_decode = decode


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
