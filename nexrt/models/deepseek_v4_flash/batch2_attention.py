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

"""Batched attention with layer-major projections and request-indexed CUDA stages.

Setup creates a cache owner per request. Replay launches each stage for the batch;
no Python request loop or host read of a context position occurs in forward.
"""
import copy
import ctypes as ct

from .cuda_build import storage_rows
import torch
from . import cuda_ops as ops
from .attention import Args, ArgsM8, AttentionM8, _key_stream, library
from .projection import Bf16ProjectionGroup, MixedFront, ProjectionPair
from .validation import require_current_device, require_tensor


def projection_rows(projection, rows):
    """Share setup-packed weights; own the batch's scratch and compiled launch."""
    if rows not in (8, 12, 16, 18, 24):
        raise ValueError('batched dense projection requires 8, 12, 16, 18 or 24 rows and a dense weight')
    out = copy.copy(projection)
    out.rows, out.storage_rows = rows, storage_rows(rows)
    if projection.parts is not None:
        out.parts = torch.empty((projection.parts.shape[0], out.storage_rows, out.n),
                                device=out.device, dtype=torch.float32)
    out.bind_library()
    return out


class AttentionBS2:
    def __init__(self, weights, layer, *, verify_rows, start_positions,
                 max_position, process_group=None, local_only=True, cp=None, cache_owners=None):
        self.batch_size = len(start_positions)
        if cp is None:
            cp = (None,) * self.batch_size
        if (verify_rows not in (4, 6) and not (self.batch_size == 2 and verify_rows == 8)) or self.batch_size not in (2, 3, 4) or len(cp) != self.batch_size:
            raise ValueError('batched attention requires 2–4 positions and M4/M6 (or BS2 M8)')
        self.verify_rows, self.rows = verify_rows, self.batch_size * verify_rows
        self.storage_rows = storage_rows(self.rows)
        self.owners = tuple(AttentionM8(weights, layer, rows=verify_rows,
            start_pos=p, max_position=max_position, local_only=True,
            cp=inbox, cp_size=8 if inbox is not None else 1,
            cache_owner=None if cache_owners is None else cache_owners[i],
            batch_size=self.batch_size)
            for i, (p, inbox) in enumerate(zip(start_positions, cp)))
        first = self.owners[0]
        self.device, self.ratio = first.device, first.ratio
        arg_cls = ArgsM8 if verify_rows == 8 else Args
        self.args = (arg_cls * self.batch_size)()
        projections = ('wqa','wkv','wqb','woa','wob','cu','cg','icu','icg','iqb','iwp')
        for name in projections:
            if hasattr(first, name):
                setattr(self, name, projection_rows(getattr(first, name), self.rows))
        # Projection output rows are contiguous across requests. Every request
        # kernel sees only M rows, via the corresponding base pointer.
        fields = ('qa','kv','qr','qraw','q','xq','xs','qrq','qrs','core_output',
                  'oq','os','middle','mq','ms','local','output','u','g','iu','ig',
                  'iqraw','iq','index_weights','iq_payload','iq_scale','index_effective_weights')
        for name in fields:
            old = getattr(first, name)
            tensor = None if old is None else torch.zeros((self.storage_rows,*old.shape[1:]),
                                                         dtype=old.dtype,device=self.device)
            setattr(self, name, tensor)
            if tensor is not None:
                for request, owner in enumerate(self.owners):
                    view = tensor[request * verify_rows:(request + 1) * verify_rows]
                    setattr(owner, name, view)
                    arg = 'output' if name == 'core_output' else name
                    if name != 'output' and arg in dict(Args._fields_):
                        setattr(owner.args, arg, view.data_ptr())
        for i, owner in enumerate(self.owners):
            # The batch owns the projection and its readiness epochs.
            owner.q_ready = owner.q_consumed = owner.key_stream = None
            owner.args.q_ready = None
            if owner.cp_size == 8 and owner.ratio == 4:
                # The largest rank slice through 256K fits the 12,288-key
                # register selector. Each rank publishes one exact top-512.
                owner.select_parts = owner.args.select_parts = 1
            self.args[i] = owner.args
        self.front_pair = ProjectionPair(self.wqa, self.wkv)
        self.compressor_group = None
        if self.ratio:
            group = [self.cu,self.cg]
            if self.ratio == 4: group += [self.icu,self.icg,self.iwp]
            self.compressor_group = Bf16ProjectionGroup(group)
        self.mixed_front = MixedFront(self.front_pair,self.compressor_group) if self.ratio else None
        self.query_pair = ProjectionPair(self.wqb,self.iqb) if self.ratio == 4 else None
        self.prepare_stage = 0
        self.key_stream = None
        if self.batch_size in (2, 3, 4) and self.ratio == 4:
            self.key_stream = _key_stream(self.device)
        elif verify_rows == 4 and self.ratio == 4 and max(start_positions) >= 65536:
            # Each owner publishes its four Q rows. All projection CTAs wait
            # for all live row epochs before consuming the shared activation.
            self.q_ready = torch.zeros((self.batch_size, verify_rows), dtype=torch.int32, device=self.device)
            tiles = (self.wqb.n + self.iqb.n) // 32
            self.q_consumed = torch.zeros(tiles, dtype=torch.int32, device=self.device)
            for i in range(self.batch_size):
                self.args[i].q_ready = self.q_ready[i].data_ptr()
            self.query_pair.args.q_ready = self.q_ready.data_ptr()
            self.query_pair.args.q_consumed = self.q_consumed.data_ptr()
            self.prepare_stage = 8
        self.lib = library(verify_rows, batch_size=self.batch_size)
        rc = self.lib.AttentionConfigure()
        if rc: raise RuntimeError(f'batched attention configure failed: {rc}')
        self.warm = ()
        self.inbox = None
        if not local_only:
            from .tp_ll_inbox import TpLlInbox
            self.inbox = TpLlInbox(self.device, process_group, attention=True, rows=self.rows)

    def bind_positions(self, positions, *, done=None):
        if len(positions) != self.batch_size: raise ValueError('one position per request required')
        if done is not None and len(done) != self.batch_size: raise ValueError('one completion flag per request required')
        for i, (owner, position) in enumerate(zip(self.owners,positions)):
            require_tensor(position,(1,),torch.int64,self.device,'position')
            owner.position = position
            owner.args.position = position.data_ptr()
            self.args[i].position = position.data_ptr()
            owner.done = None if done is None else done[i]
            if owner.done is not None:
                require_tensor(owner.done,(1,),torch.int64,self.device,'done')
            owner.args.done = self.args[i].done = None if owner.done is None else owner.done.data_ptr()

    def bind_tree(self, tree_meta):
        if self.verify_rows != 8:
            raise ValueError('batched tree speculation requires verify_rows=8')
        require_tensor(tree_meta, (self.batch_size, 4), torch.int32, self.device, 'tree_meta')
        for i, owner in enumerate(self.owners):
            owner.bind_tree(tree_meta[i])
            self.args[i] = owner.args

    def stage(self, stage):
        require_current_device(self.device)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if stage == 3 and self.batch_size in (2, 3, 4):
            w = self.woa.weight
            rc = self.lib.AttentionCorePrefetch(self.args, w.data_ptr(),
                                                w.numel() * w.element_size(), stream)
        else:
            rc = self.lib.AttentionStage(self.args, stage, stream)
        if rc: raise RuntimeError(f'batched attention stage{stage}: CUDA error{rc}')

    def __call__(self, x, *, quantized=False, post=None):
        require_tensor(x,(self.storage_rows,4096),torch.bfloat16,self.device,'batch attention input')
        if not quantized: ops.quantize(x,self.xq,self.xs,4096,self.rows)
        if self.mixed_front is None:
            self.front_pair(self.xq,self.xs,self.qa,self.kv)
        else:
            outputs = (self.u,self.g,self.iu,self.ig,self.index_weights) if self.ratio==4 else (self.u,self.g)
            self.mixed_front(x,self.xq,self.xs,self.qa,self.kv,*outputs)
        if self.key_stream is not None:
            main_stream = torch.cuda.current_stream(self.device)
            self.key_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.key_stream):
                self.stage(7)
            self.stage(6)
        else:
            self.stage(self.prepare_stage)
        if self.query_pair:
            self.query_pair(self.qrq,self.qrs,self.qraw,self.iqraw)
            self.stage(1)
        elif self.batch_size in (2, 3, 4):
            rc = self.lib.AttentionBatchQuery(
                self.args, self.wqb.weight.data_ptr(), self.wqb.scales.data_ptr(),
                torch.cuda.current_stream(self.device).cuda_stream)
            if rc: raise RuntimeError(f'batched clustered query failed: {rc}')
        else:
            self.wqb(self.qrq,self.qrs,self.qraw)
            self.stage(1)
        if self.key_stream is not None:
            main_stream.wait_stream(self.key_stream)
        if self.ratio==4: self.stage(2)
        self.stage(3)
        self.woa(self.core_output,None,self.middle,mode=5,quantized=(self.mq,self.ms))
        self.wob(self.mq,self.ms,self.local,mode=8)
        if self.inbox is None:
            return self.local if post is None else post[1].expand(self.local,post[0])
        if post is None:
            return self.inbox(self.local,None,self.output,warm=self.warm)
        residual,hc=post
        hc.join()
        return self.inbox(self.local,None,self.output,residual=residual,post=hc.post,
                          comb=hc.comb,residual_out=hc.residual_out,warm=self.warm)
