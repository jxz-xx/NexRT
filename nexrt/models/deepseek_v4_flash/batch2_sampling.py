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

"""Batched sort/filter/rejection with request-local sampling and RNG state."""
from .cuda_build import storage_rows
import torch
import torch.distributed as dist
from .sampling import StochasticVerifyM8, library
from .validation import require_current_device, require_tensor


class StochasticVerifyBS2(StochasticVerifyM8):
    def __init__(self,device,configs,process_group=None,*,rows):
        self.batch_size = len(configs)
        if (rows not in (4,6) and not (self.batch_size==2 and rows==8)) or self.batch_size not in (2,3,4) or all(c.greedy for c in configs):
            raise ValueError('batched stochastic sampling requires M4/M6 (or BS2 M8) and a stochastic request')
        self.rows,self.total_rows,self.storage_rows = rows,self.batch_size*rows,storage_rows(self.batch_size*rows)
        self.device,self.group,self.config = torch.device(device),process_group,configs
        require_current_device(self.device)
        self.lib=library(rows,batch_size=self.batch_size)
        self.params=torch.tensor([[max(c.temperature,1e-5),c.top_p,
            1 if c.greedy else (129280 if c.top_k==-1 else c.top_k),c.min_p,max(c.temperature,1e-5)]
            for c in configs],device=self.device,dtype=torch.float32)
        self.seed=torch.tensor([c.seed for c in configs],device=self.device,dtype=torch.int64)
        if not torch.isfinite(self.params).all().item() or not (self.params[:,0]>0).all().item() or not (self.params[:,1]>0).all().item():
            raise ValueError('sampling parameters must fit float32')
        def empty(shape,dtype=torch.float32):
            return torch.empty(shape,device=self.device,dtype=dtype)
        r=self.storage_rows
        self.ids=empty((r,129280),torch.int32)
        self.offsets=empty((self.total_rows+1,),torch.int32)
        self.sorted=empty((r,129280))
        self.sorted_ids=empty((r,129280),torch.int32)
        self.cdf=empty((r,129280))
        self.prefix=empty((r,127))
        self.sums=empty((r,))
        self.probabilities=empty((r,129280))
        self.totals=empty((r,127))
        self.draft_shards=empty((8*self.batch_size*(rows-1),16160))
        self.stats=empty((self.batch_size*(rows-1),127,2))
        self.lse=empty((self.batch_size*(rows-1),2))
        self.partial=empty((r,127,4))
        self.workspace_bytes=self.lib.DsparkSortBytes()
        if not self.workspace_bytes:
            raise RuntimeError('CUB batched sampling workspace query failed')
        self.workspace=empty((self.workspace_bytes,),torch.uint8)
        self._call('DsparkSampleInit',(self.ids,self.offsets))

    def prepare_probabilities(self,logits,status):
        require_tensor(logits,(self.storage_rows,129280),torch.float32,self.device,'batch logits')
        self._call('DsparkProbabilities',(logits,self.params,self.ids,self.offsets,self.sorted,
            self.sorted_ids,self.cdf,self.prefix,self.sums,self.probabilities,self.totals,
            status,self.workspace),self.workspace_bytes)
        return self.probabilities

    def __call__(self,logits,corrected,control,ids,sampled,count,status):
        require_tensor(control,(self.batch_size,16),torch.int64,self.device,'request controls')
        require_tensor(corrected,(self.batch_size*(self.rows-1),16160),torch.float32,self.device,'draft logits')
        self.prepare_probabilities(logits,status)
        dist.all_gather_into_tensor(self.draft_shards,corrected,group=self.group)
        self._call('DsparkSampleAccept',(self.probabilities,self.draft_shards,self.params,self.seed,
            control,ids,self.stats,self.lse,self.partial,sampled,count,status))
        dist.all_reduce(status,op=dist.ReduceOp.MAX,group=self.group)
        return count
