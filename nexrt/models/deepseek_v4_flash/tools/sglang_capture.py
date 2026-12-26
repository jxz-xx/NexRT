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

"""Export committed SGLang attention state for one request."""
from typing import Any

def capture_state(runner: Any, batch: Any, layers: list[int], context: int) -> dict:
    import torch
    from sglang.test.kernels.deepseek_v4.k_cache_reference import (
        dequantize_k_cache_paged_ref,
    )

    pool = runner.token_to_kv_pool
    req_index = int(batch.reqs[0].kv.req_pool_idx)
    loc = runner.req_to_token_pool.req_to_token[req_index, :context].long()
    positions = torch.arange(context, device=loc.device)
    swa_loc = pool.translate_loc_from_full_to_swa(loc)
    result = {}
    for layer_id in layers:
        layer = runner.model.model.layers[layer_id]
        ratio = layer.self_attn.compress_ratio
        state = {}
        ring = torch.zeros((128, 512), device=loc.device, dtype=torch.bfloat16)
        tail = positions[-128:]
        ring[tail % 128] = dequantize_k_cache_paged_ref(
            pool.get_swa_raw_buffer(layer_id),
            swa_loc[-128:],
            pool.get_swa_key_page_size(),
        ).reshape(-1, 512)
        state["ring"] = ring
        capacity = (context + 256) // (ratio or 128)
        cache = torch.zeros((capacity, 512), device=loc.device, dtype=torch.bfloat16)
        state["cache"] = cache
        if ratio:
            slots = loc[ratio - 1 :: ratio] // ratio
            cache[: slots.numel()] = dequantize_k_cache_paged_ref(
                pool.get_extra_key_buffer(layer_id),
                slots,
                pool.get_extra_key_page_size(layer_id),
            ).reshape(-1, 512)
            for indexer in [False, True] if ratio == 4 else [False]:
                compressor = (
                    layer.self_attn.indexer.compressor
                    if indexer
                    else layer.self_attn.compressor
                )
                cp = (
                    pool.get_indexer_compress_states(layer_id)
                    if indexer
                    else pool.get_attention_compress_states(layer_id)
                )
                assert not cp.online, "fixture importer requires raw compressor history"
                history = 16 if ratio == 4 else 128
                width = (128 if indexer else 512) * (2 if ratio == 4 else 1)
                # Pending c128 block; c4 also carries the previous overlap block.
                count = context % ratio + (4 if ratio == 4 else 0)
                pos = positions[-count:] if count else positions[:0]
                if cp.request_scoped:
                    indices = cp.translate_from_req_position_to_state_loc(
                        torch.full_like(pos, req_index),
                        pos,
                    )
                else:
                    indices = cp.translate_from_swa_loc_to_state_loc(swa_loc[pos])
                raw = cp.get_state_by_state_loc(indices)
                u = torch.zeros((history, width), device=loc.device)
                g = torch.full_like(u, -float("inf"))
                # SGLang stores raw scores and adds APE during compression.
                # Its load-time overlap APE hotfix stores [coff, ratio, D].
                ape = compressor.ape.detach()
                if ratio == 4:
                    ape = (
                        ape.reshape(2, 4, width // 2).permute(1, 0, 2).reshape(4, width)
                    )
                u[pos % history] = raw.kv.float()
                g[pos % history] = raw.score.float() + ape[pos % ratio]
                state["past_iu" if indexer else "past_u"] = u
                state["past_ig" if indexer else "past_g"] = g
            if ratio == 4:
                icache = torch.zeros(
                    (capacity, 128), device=loc.device, dtype=torch.float32
                )
                index_pool = pool.index_pools[4]
                assert not index_pool.use_fp4_indexer, "SM90 baseline uses FP8 indexer"
                buf = pool.get_index_k_with_scale_buffer(layer_id)
                p = index_pool.page_size
                page, off = slots // p, slots % p
                cols = off[:, None] * 128 + torch.arange(128, device=loc.device)
                payload = (
                    buf[page[:, None], cols].contiguous().view(torch.float8_e4m3fn)
                )
                scale_cols = (
                    p * 128 + off[:, None] * 4 + torch.arange(4, device=loc.device)
                )
                scale = buf[page[:, None], scale_cols].contiguous().view(torch.float32)
                icache[: slots.numel()] = payload.float() * scale
                state["icache"] = icache
                iq = torch.zeros((capacity, 128), device=loc.device, dtype=torch.uint8)
                isc = torch.ones((capacity,), device=loc.device)
                iq[: slots.numel()] = payload.view(torch.uint8)
                isc[: slots.numel()] = scale.flatten()
                state["ik_payload"], state["ik_scale"] = iq, isc
        result[layer_id] = {"attention": {k: v.cpu() for k, v in state.items()}}
    return result
