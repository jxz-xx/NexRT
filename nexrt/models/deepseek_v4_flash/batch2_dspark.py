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

"""Native BS2–4 DSpark M4/M6 full rounds with independent request state."""
from functools import partial

from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from . import cuda_ops as ops
from .batch2_block import BlockBS2
from .batch2_io import GreedyVerifyBS2
from .batch2_target import TargetBS2
from .dspark import launch
from .m8_hc import HCM8
from .m8_io import EmbeddingM8
from .markov import MarkovM8
from .projection import Projection
from .sampling import SamplingConfig
from .validation import require_current_device, require_tensor


def draft_commit_table(blocks, context_kv, rows, device):
    table = []
    for request in range(len(blocks[0].attention.owners)):
        entries = []
        for block, kv in zip(blocks, context_kv):
            a = block.attention.owners[request]
            entries.append([a.ring.data_ptr(), kv[request * rows:].data_ptr(),
                            a.weights['attn.kv_norm.weight'].data_ptr(), a.freq.data_ptr()])
        table.append(entries)
    return torch.tensor(table, device=device, dtype=torch.int64)


def target_commit_table(target, *, tree=False):
    tables=[]
    for request in range(target.batch_size):
        table=[]
        for block in target.blocks:
            a=block.attention.owners[request]
            values=(a.ring,a.window,a.past_u,a.past_g,a.u,a.g,a.weights.get('attn.compressor.ape'),
                    a.past_iu,a.past_ig,a.iu,a.ig,a.weights.get('attn.indexer.compressor.ape'))
            if tree:
                values = values + (
                    a.cache,a.icache,a.ik_payload,a.ik_scale,
                    a.br_cache,a.br_icache,a.br_ik_payload,a.br_ik_scale,
                )
            table.append([t.data_ptr() if t is not None else 0 for t in values])
        tables.append(table)
    return torch.tensor(tables, device=target.device, dtype=torch.int64)


class DraftBS2:
    def __init__(self, checkpoint, target, *, start_positions, max_position, process_group=None, cache_blocks=None):
        self.batch_size = target.batch_size
        self.rows, self.verify_rows = target.rows, target.verify_rows
        self.storage_rows, self.device = target.storage_rows, target.device
        self.launch = partial(launch, rows=self.verify_rows, batch_size=self.batch_size)
        self.group, self.rank = process_group, dist.get_rank(process_group)
        self.sampling = self.control = None
        self.tree_meta = None
        self.tree_mode = 0
        self.linear_thresh = 0.42
        self.embedding = EmbeddingM8(target.embedding.weight, rows=self.rows, shards=target.embedding.shards)
        self.blocks = [BlockBS2(checkpoint,43+stage,self.rank,self.device,
            verify_rows=self.verify_rows,start_positions=start_positions,max_position=max_position,
            process_group=process_group, cache_owners=None if cache_blocks is None else cache_blocks[stage])
            for stage in range(3)]
        for block,following in zip(self.blocks,self.blocks[1:]):
            block.moe.warm = following.attention_warm()
        self.head = HCM8(*(checkpoint.get('mtp.2.'+name,self.device) for name in
            ('hc_head_fn','hc_head_scale','hc_head_base','norm.weight')),head=True,rows=self.rows)
        self.lm_head = target.head.projection
        self.main_proj = Projection(checkpoint.get('mtp.0.main_proj.weight',self.device),
                                   checkpoint.get('mtp.0.main_proj.scale',self.device),rows=self.rows)
        self.main_norm = checkpoint.get('mtp.0.main_norm.weight',self.device)
        self.w1 = checkpoint.get('mtp.2.markov_head.markov_w1.weight',self.device)
        self.w2 = checkpoint.get('mtp.2.markov_head.markov_w2.weight',self.device,
                                 rows=slice(self.rank*16160,(self.rank+1)*16160))
        self.markov = MarkovM8(self.w1,self.w2,process_group,rows=self.verify_rows,batch_size=self.batch_size)
        self.confidence_weight = checkpoint.get('mtp.2.confidence_head.proj.weight',self.device).float().flatten()
        def empty(shape,dtype=torch.bfloat16):
            return torch.zeros(shape,device=self.device,dtype=dtype)
        r = self.storage_rows
        self.base = empty((r,16160),torch.float32)
        self.corrected = empty((self.batch_size*(self.verify_rows-1),16160),torch.float32)
        self.confidence_raw = empty((self.batch_size*(self.verify_rows-1),),torch.float32)
        self.confidence = torch.empty_like(self.confidence_raw)
        self.main_hidden = empty((r,12288))
        self.main_q = empty((r,12288),torch.float8_e4m3fn)
        self.main_s = empty((r,384),torch.uint8)
        self.main_projected = empty((r,4096))
        self.context = torch.empty_like(self.main_projected)
        self.context_q = empty((r,4096),torch.float8_e4m3fn)
        self.context_s = empty((r,128),torch.uint8)
        self.context_kv = [empty((r,512)) for _ in range(3)]
        self.context_wkv = [block.attention.wkv for block in self.blocks]
        self.commit_table = draft_commit_table(self.blocks, self.context_kv, self.verify_rows, self.device)

    def __call__(self,query_ids,verify_ids):
        self.propose(query_ids, verify_ids)
        self.launch('Confidence',(self.head.raw,self.w1,self.confidence_weight,
                                  verify_ids,self.confidence_raw,self.confidence))
        return verify_ids

    def propose(self, query_ids, verify_ids, on_features=None):
        residual = self.embedding(query_ids)
        for block in self.blocks:
            residual = block(residual,query_ids)
        reduced = self.head.reduce(residual)
        if on_features is not None:
            on_features()
        self.lm_head(reduced, None, self.base)
        if self.tree_meta is not None:
            self.markov.propose_tree(
                self.base,verify_ids,features=self.head.raw,
                confidence_weight=self.confidence_weight,control=self.control,
                tree_meta=self.tree_meta,status=self.embedding.status,
                tree_mode=self.tree_mode,linear_thresh=self.linear_thresh)
        else:
            self.markov(self.base,verify_ids,self.corrected,status=self.embedding.status,
                        sampling=self.sampling,control=self.control)
        return verify_ids

    def commit_context(self,taps,control):
        self.launch('Taps',(*taps,self.main_hidden))
        ops.quantize(self.main_hidden,self.main_q,self.main_s,12288,self.rows)
        self.main_proj(self.main_q,self.main_s,self.main_projected)
        self.launch('Norm',(self.main_projected,self.main_norm,self.context))
        ops.quantize(self.context,self.context_q,self.context_s,4096,self.rows)
        for wkv,kv in zip(self.context_wkv,self.context_kv):
            wkv(self.context_q,self.context_s,kv)
        if self.tree_meta is not None:
            self.launch('CommitDraftTree',(control,self.commit_table,self.tree_meta))
        else:
            self.launch('CommitDraft',(control,self.commit_table))


class DSparkBatch:
    """One TP8 complete round for B independent M4/M6 requests (B=2,3,4)."""

    def __init__(self,checkpoint,device,*,start_positions,max_position,rows,
                 max_new_tokens=128,eos_token_id=1,ignore_eos=False,sampling=None,process_group=None,
                 tree=False,tree_linear_thresh=0.42,_cache_blocks=None):
        self.batch_size = len(start_positions)
        if (rows not in (4,6) and not (self.batch_size == 2 and rows == 8)) or self.batch_size not in (2, 3, 4):
            raise ValueError('DSparkBatch requires M4/M6 (or BS2 M8) and 2–4 prefix positions')
        tree_mode = (3 if tree else 0) if isinstance(tree, bool) else int(tree)
        if tree_mode not in (0, 1, 2, 3) or (tree_mode and not (self.batch_size == 2 and rows == 8)):
            raise ValueError('batched tree speculation requires BS=2, rows=8 and tree mode 1..3')
        self.tree_mode = tree_mode
        self.rows,self.total_rows,self.storage_rows = rows, self.batch_size * rows, storage_rows(self.batch_size * rows)
        self.device = torch.device(device)
        require_current_device(self.device)
        self.start_positions,self.max_position = tuple(start_positions),max_position
        self.budgets = (max_new_tokens,)*self.batch_size if type(max_new_tokens) is int else tuple(max_new_tokens)
        self.eos = (eos_token_id,)*self.batch_size if type(eos_token_id) is int else tuple(eos_token_id)
        self.ignore_eos = (ignore_eos,)*self.batch_size if type(ignore_eos) is bool else tuple(ignore_eos)
        if not all(len(x)==self.batch_size for x in (self.budgets,self.eos,self.ignore_eos)):
            raise ValueError('provide one budget and EOS policy per request')
        for p,budget,eos in zip(self.start_positions,self.budgets,self.eos):
            if type(p) is not int or p<0 or type(budget) is not int or not 1<=budget<=max_position-p-(rows-1):
                raise ValueError('budget must leave room for a complete verify window')
            if type(eos) is not int or not 0<=eos<129280:
                raise ValueError('invalid EOS token')
        self.max_new_tokens = max(self.budgets)
        configs = (SamplingConfig(),)*self.batch_size if sampling is None else ((sampling,)*self.batch_size if isinstance(sampling,SamplingConfig) else tuple(sampling))
        if len(configs)!=self.batch_size or not all(isinstance(c,SamplingConfig) for c in configs):
            raise TypeError('sampling requires one SamplingConfig per request')
        self.sampling_config = configs
        self.launch = partial(launch,rows=rows,batch_size=self.batch_size)
        self.target = TargetBS2(checkpoint,self.device,verify_rows=rows,start_positions=start_positions,
                                max_position=max_position,process_group=process_group,
                                cache_blocks=None if _cache_blocks is None else _cache_blocks[:43])
        self.draft = DraftBS2(checkpoint,self.target,start_positions=start_positions,
                             max_position=max_position,process_group=process_group,
                             cache_blocks=None if _cache_blocks is None else _cache_blocks[43:])
        self.control = torch.zeros((self.batch_size,16),device=self.device,dtype=torch.int64)
        for blocks, live in ((self.target.blocks, rows), (self.draft.blocks, rows-1)):
            for block in blocks:
                block.moe.router_control = self.control
                block.moe.router_live_rows = live
        self.sampling = None
        if not all(c.greedy for c in configs):
            from .batch2_sampling import StochasticVerifyBS2
            self.sampling = StochasticVerifyBS2(self.device,configs,process_group,rows=rows)
        self.draft.sampling,self.draft.control = self.sampling,self.control
        self.positions = tuple(self.control[i,:1] for i in range(self.batch_size))
        self.draft_ids = torch.zeros(self.storage_rows,device=self.device,dtype=torch.int64)
        self.verify_ids = torch.zeros_like(self.draft_ids)
        self.tokens = torch.full((self.batch_size,self.max_new_tokens),-1,device=self.device,dtype=torch.int64)
        for block in self.target.blocks+self.draft.blocks:
            block.attention.bind_positions(self.positions,done=tuple(self.control[i,4:5] for i in range(self.batch_size)))
        statuses = list(self.target.sampler.extra_statuses)+[self.draft.embedding.status,self.draft.markov.failure]
        for block in self.draft.blocks:
            statuses.extend((block.moe.status,block.moe.tp_exchange.status,block.attention.inbox.status))
        self.target.sampler = GreedyVerifyBS2(self.device,statuses,process_group=process_group,rows=rows,batch_size=self.batch_size)
        self.tree_meta = None
        if tree_mode:
            if not all(c.greedy for c in configs):
                raise ValueError('batched tree speculative verify requires greedy sampling')
            self.tree_meta = torch.zeros((self.batch_size, 4), device=self.device, dtype=torch.int32)
            for block in self.target.blocks:
                block.attention.bind_tree(self.tree_meta)
            self.target.sampler.tree_meta = self.tree_meta
            self.draft.tree_meta = self.tree_meta
            self.draft.tree_mode = tree_mode
            self.draft.linear_thresh = float(tree_linear_thresh)
        self.commit_table = target_commit_table(self.target, tree=bool(tree_mode))
        self.loaded=False

    def import_prefix(self,target_states,draft_rings,anchors,*,positions=None):
        positions=self.start_positions if positions is None else tuple(positions)
        if any(len(v) != self.batch_size for v in (positions, draft_rings, anchors)):
            raise ValueError('provide target/draft prefixes and anchors for every request')
        self.draft.markov.check_healthy()
        for block in self.target.blocks+self.draft.blocks:
            if block.attention.inbox.status.item() or block.moe.tp_exchange.status.item():
                raise RuntimeError('rebuild BS2 after a TP mailbox failure')
        for request in range(self.batch_size):
            p=positions[request]
            if type(p) is not int or not 0<=p<=self.max_position-self.budgets[request]-(self.rows-1):
                raise ValueError('prefix must leave room for its budget and verify window')
            if type(anchors[request]) is not int or not 0<=anchors[request]<129280 or len(draft_rings[request])!=3:
                raise ValueError('each request needs one valid anchor and three draft rings')
            for ring in draft_rings[request]:
                require_tensor(ring,(128,512),torch.bfloat16,self.device,'draft prefix ring')
        self.target.import_prefix(target_states,positions)
        controls=[]
        for request in range(self.batch_size):
            for block,ring in zip(self.draft.blocks,draft_rings[request]):
                block.attention.owners[request].ring.copy_(ring)
            anchor,budget,eos,ignore=anchors[request],self.budgets[request],self.eos[request],self.ignore_eos[request]
            controls.append([positions[request],anchor,1,budget,int(budget==1 or (anchor==eos and not ignore)),
                             0,0,0,eos,int(ignore),self.max_position,self.max_new_tokens,0,0,0,0])
        self.control.copy_(torch.tensor(controls,device=self.device,dtype=torch.int64))
        self.tokens.fill_(-1)
        self.tokens[:,0]=torch.tensor(anchors,device=self.device,dtype=torch.int64)
        self.loaded=True

    def capture(self, target_states, draft_rings, anchors, *, positions=None):
        """Warm and capture one complete round, restoring the imported prefix.

        All ranks call this once for a given (batch size, verify width) owner.
        Keep the owner alive along with the graph. Future rounds only replay it.
        """
        def restore():
            self.import_prefix(target_states, draft_rings, anchors, positions=positions)

        restore()
        self()
        torch.cuda.synchronize(self.device)
        restore()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self()
        restore()
        return graph

    def __call__(self):
        if not self.loaded:
            raise RuntimeError('import all SGLang prefixes before capture')
        self.launch('Begin',(self.control,self.draft_ids,self.verify_ids))
        self.draft(self.draft_ids,self.verify_ids)
        return self.verify_after_draft()

    def verify_after_draft(self):
        self.target(self.verify_ids)
        if self.sampling is not None:
            self.sampling(self.target.logits,self.draft.corrected,self.control,self.verify_ids,
                          self.target.sampler.sampled,self.target.sampler.count,self.target.status)
        self.launch('Decide',(self.control,self.target.sampler.count,self.target.sampler.sampled,
                              self.target.status,self.tokens))
        if self.tree_meta is not None:
            self.launch('CommitTargetTree',(self.control,self.commit_table,self.tree_meta))
        else:
            self.launch('CommitTarget',(self.control,self.commit_table))
        taps=tuple(self.target.blocks[i].ffn_hc.residual_out for i in (40,41,42))
        self.draft.commit_context(taps,self.control)
        self.launch('Advance',(self.control,self.tokens))
        return self.tokens


class DSparkBS2(DSparkBatch):
    """Existing two-request entry point."""
    def __init__(self, checkpoint, device, *, start_positions, **kwargs):
        if len(start_positions) != 2:
            raise ValueError("DSparkBS2 requires two start positions")
        super().__init__(checkpoint, device, start_positions=start_positions, **kwargs)
