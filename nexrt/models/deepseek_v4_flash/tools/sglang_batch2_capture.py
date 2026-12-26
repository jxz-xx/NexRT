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

"""Actual SGLang BS2 DSpark fixtures; instrumented reference, never timing.

Preserve SGLang prefill/draft KV writes. Save each prefill and complete batched
rounds with row ownership, including rounds after one request finishes.
"""
import os,sys
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
import pathlib as _pathlib
import sys as _sys

if __package__ in (None, ""):
    _repo_root = str(_pathlib.Path(__file__).resolve().parents[4])
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

from nexrt.models.deepseek_v4_flash.tools import sglang_dspark_capture as C
from nexrt.models.deepseek_v4_flash.tools.sglang_capture import capture_state

BATCH=None
RINGS={}
ROUND=int(os.environ.get("DSV4_CAPTURE_START_ROUND",0))
PAIR_STARTS=set()
PLACEMENT=None
ROOT=Path(os.environ['DSV4_DSPARK_CAPTURE_DIR'])


def wanted(batch):
    return bool(batch.reqs) and all(r.rid.startswith(('dsv4-bs2-', 'dsv4-bs3-', 'dsv4-bs4-')) for r in batch.reqs)


old_place_prefill=C.TargetHiddenKvInjector.place_prefill


def place_prefill(self,batch):
    global PLACEMENT
    result=old_place_prefill(self,batch)
    if BATCH is batch:
        # A shared draft/target pool has no ring state_slot. Keep the actual
        # SGLang placement's request ownership, including later tail selection.
        repeats=torch.tensor(batch.extend_lens,device=result.cache_loc.device,dtype=torch.int64)
        owners=torch.repeat_interleave(batch.req_pool_indices.long(),repeats,output_size=sum(batch.extend_lens))
        locations=result.cache_loc.flatten()
        assert locations.numel()==owners.numel()==result.positions.numel()
        keys,order=locations.sort()
        assert torch.all(keys[1:]!=keys[:-1]),'prefill placement must identify unique token rows'
        PLACEMENT=(keys,owners[order],result.positions.flatten()[order])
    return result


C.TargetHiddenKvInjector.place_prefill=place_prefill


def inject(self,**kw):
    C.old_inject(self,**kw)
    if BATCH is None:
        return
    from sglang.test.kernels.deepseek_v4.k_cache_reference import dequantize_k_cache_paged_ref
    loc=kw['swa_loc']
    if loc is None:
        loc=self.committed_swa_loc(**{k:v for k,v in kw.items() if k not in ('target_hidden','swa_loc')})
    slots=kw.get('state_slot')
    if slots is None:
        layout=kw.get('cache_loc_2d')
        if layout is not None:
            assert layout.shape[0]==len(BATCH.reqs)
            slots=BATCH.req_pool_indices[:layout.shape[0]].view(-1,1).expand_as(layout).reshape(-1)
        else:
            assert PLACEMENT is not None,'missing actual SGLang prefill placement'
            keys,owners,positions=PLACEMENT
            indexes=torch.searchsorted(keys,kw['cache_loc'].flatten())
            assert torch.all(indexes<keys.numel())
            assert torch.equal(keys[indexes],kw['cache_loc'].flatten())
            assert torch.equal(positions[indexes],kw['positions'].flatten())
            slots=owners[indexes]
    assert slots.numel()==loc.numel()
    for request in BATCH.reqs:
        mask=(slots==int(request.kv.req_pool_idx)) & (loc>=0)
        positions,locations=kw['positions'][mask][-128:],loc[mask][-128:]
        rings=RINGS.setdefault(request.rid,[torch.zeros((128,512),dtype=torch.bfloat16) for _ in range(3)])
        for stage,block in enumerate(self.draft_model.stages):
            kv=dequantize_k_cache_paged_ref(kw['pool'].get_swa_raw_buffer(block.self_attn.layer_id),
                locations,kw['pool'].get_swa_key_page_size()).reshape(-1,512)
            rings[stage][C.host(positions).long()%128]=C.host(kv)


C.TargetHiddenKvInjector._inject_mla=inject


def prefill(self,batch,*args,**kwargs):
    global BATCH,PLACEMENT
    if not wanted(batch): return C.old_prefill(self,batch,*args,**kwargs)
    BATCH=batch;PLACEMENT=None
    C.ACTIVE='batch2'; C.RECORD={}
    for request,prefix in zip(batch.reqs,batch.prefix_lens):
        if int(prefix)==0: RINGS.pop(request.rid,None)
    C.install_model_hooks(self.draft_model); C.install_boundary_hooks(self)
    result=C.old_prefill(self,batch,*args,**kwargs)
    for index,request in enumerate(batch.reqs):
        context=int(batch.seq_lens[index])
        if context<len(request.origin_input_ids): continue
        assert request.rid in RINGS
        state=capture_state(self.model_runner,SimpleNamespace(reqs=[request]),list(range(43)),context)
        record=dict(context=context,anchor=int(result.next_token_ids[index]),layers=state,
                    draft_rings=[r.clone() for r in RINGS[request.rid]],prompt_ids=list(request.origin_input_ids),
                    sglang_taps=list(self.model_runner.model.model.dspark_layers_to_capture),
                    rid=request.rid,prefill_batch_size=len(batch.reqs))
        folder=ROOT/request.rid; folder.mkdir(parents=True,exist_ok=True)
        torch.save(record,folder/f'prefill-rank{dist.get_rank()}.pt')
        if dist.get_rank()==0: print('BS2 reference prefill',request.rid,context,flush=True)
    BATCH=None;PLACEMENT=None; C.ACTIVE=None; C.RECORD={}
    return result


C.DSparkWorkerV2._forward_prefill=prefill


def decode(self,batch,*args,**kwargs):
    global BATCH,ROUND
    if not wanted(batch): return C.old_decode(self,batch,*args,**kwargs)
    BATCH=batch
    pair=frozenset(r.rid for r in batch.reqs)
    expected = int(batch.reqs[0].rid.split('-')[1][2:])
    if len(pair)==expected and pair not in PAIR_STARTS:
        # Chunked prefill may let the shorter request decode before its peer.
        # Freeze the actual two-request boundary, including its pending anchors.
        for index,request in enumerate(batch.reqs):
            context=int(batch.seq_lens[index])
            record=dict(context=context,anchor=int(batch.spec_info.bonus_tokens[index]),
                layers=capture_state(self.model_runner,SimpleNamespace(reqs=[request]),list(range(43)),context),
                draft_rings=[r.clone() for r in RINGS[request.rid]],
                prompt_ids=list(request.origin_input_ids),
                sglang_taps=list(self.model_runner.model.model.dspark_layers_to_capture),
                rid=request.rid,expected_offset=context-len(request.origin_input_ids),prefill_batch_size=len(pair),
                pair_start_order=[r.rid for r in batch.reqs])
            folder=ROOT/'pair-start'/request.rid;folder.mkdir(parents=True,exist_ok=True)
            torch.save(record,folder/f'prefill-rank{dist.get_rank()}.pt')
        PAIR_STARTS.add(pair)
    C.ACTIVE='batch2'; C.RECORD={'position':C.host(batch.seq_lens),'rids':[r.rid for r in batch.reqs],
                               'batch_size':len(batch.reqs)}
    result=C.old_decode(self,batch,*args,**kwargs)
    C.RECORD['draft_rings']=[[r.clone() for r in RINGS[req.rid]] for req in batch.reqs]
    C.RECORD.update(emitted=C.host(result.next_token_ids),accepted=C.host(result.accept_lens),
                    next_position=C.host(result.new_seq_lens))
    folder=ROOT/'rounds';folder.mkdir(parents=True,exist_ok=True)
    torch.save(C.RECORD,folder/f'round{ROUND:03d}-rank{dist.get_rank()}.pt')
    if dist.get_rank()==0:
        print('BS2 reference round',ROUND,C.RECORD['rids'],C.RECORD['accepted'].tolist(),flush=True)
    ROUND+=1;BATCH=None;C.ACTIVE=None;C.RECORD={}
    return result


C.DSparkWorkerV2._forward_decode=decode

if __name__=='__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try: run_server(prepare_server_args(sys.argv[1:]))
    finally: kill_process_tree(os.getpid(),include_parent=False)
