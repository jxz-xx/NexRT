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

"""Actual batched SGLang DSpark multiround oracle, 46 layers and committed caches."""
import argparse,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import torch
import torch.distributed as dist
from nexrt.models.deepseek_v4_flash.batch2_dspark import DSparkBatch
from nexrt.models.deepseek_v4_flash.tools.check_dspark import stage_cache_check,finish_cache_check
from nexrt.models.deepseek_v4_flash.tools.check_sglang import metrics
from nexrt.models.deepseek_v4_flash.shared_setup import SharedSetup
from nexrt.models.deepseek_v4_flash.reproduce.ipc_bank import live_checkpoint


def gate(m):
    return m['finite'] and m['relative_l2']<=.01 and m['max_over_peak']<=.04


def reference_to_device(value, device):
    if isinstance(value,torch.Tensor):
        return value.to(device)
    if isinstance(value,dict):
        return {k:reference_to_device(v,device) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(reference_to_device(v,device) for v in value)
    return value


def load_pair(root,contexts,rank,device):
    case = '-'.join(map(str,contexts))
    served=json.loads((root/f'generation-{case}.json').read_text())
    rids=served['request']['rid']
    prefix_root=root/'pair-start' if all((root/'pair-start'/rid/f'prefill-rank{rank}.pt').exists() for rid in rids) else root
    prefills=[torch.load(prefix_root/rid/f'prefill-rank{rank}.pt',map_location=device,weights_only=True) for rid in rids]
    expected=[r['output_ids'][prefill.get('expected_offset',0):] for r,prefill in zip(served['response'],prefills)]
    refs=[{} for _ in rids]
    bs2_rounds=0
    first_pair_positions=None
    for path in sorted((root/'rounds').glob(f'round*-rank{rank}.pt')):
        ref=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        if not set(ref['rids'])<=set(rids):continue
        ref=reference_to_device(ref,device)
        bs=ref['batch_size']
        assert bs==len(ref['rids'])
        if bs==len(rids) and first_pair_positions is None:
            first_pair_positions={rid:int(ref['position'][index]) for index,rid in enumerate(ref['rids'])}
        bs2_rounds+=bs==len(rids)
        for index,rid in enumerate(ref['rids']):
            request=rids.index(rid)
            position=int(ref['position'][index])
            assert position not in refs[request]
            refs[request][position]=(ref,index)
    assert bs2_rounds>=2,'need actual batched SGLang rounds, not two BS1 traces'
    assert all(int(pre['context'])==first_pair_positions[rid] for rid,pre in zip(rids,prefills)), 'pair-start must be the first actual shared decode boundary'
    return prefills,expected,refs,bs2_rounds,rids


def pad_prefix(model,prefills):
    states=[{i:s['attention'] for i,s in prefill['layers'].items()} for prefill in prefills]
    for request in range(len(prefills)):
        for layer,block in enumerate(model.target.blocks):
            a=block.attention.owners[request]
            for name,value in list(states[request][layer].items()):
                dest=getattr(a,name)
                if value.shape!=dest.shape:
                    assert name in ('cache','icache','ik_payload','ik_scale')
                    assert value.shape[0]<=dest.shape[0] and value.shape[1:]==dest.shape[1:]
                    padded=torch.zeros_like(dest);padded[:value.shape[0]].copy_(value)
                    states[request][layer][name]=padded
    return states


def layer_metrics(model,ref,index,request,rows):
    result={};lo=request*rows;bs=ref['batch_size']
    for kind,blocks in (('target',model.target.blocks),('draft',model.draft.blocks)):
        live=rows-(kind=='draft');layers=ref[kind+'_layers']
        assert set(layers)==set(range(len(blocks)))
        for layer,block in enumerate(blocks):
            for key,value in (('attn_input',block.attn_hc.normalized),('attn_output',block.attention.output),
                    ('ffn_input',block.ffn_hc.normalized),('ffn_output',block.moe.output),('output',block.ffn_hc.residual_out)):
                wanted=layers[layer][key].reshape(bs,live,*value.shape[1:])[index]
                result[f'{kind}{layer}.{key}']=metrics(value[lo:lo+live],wanted)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--contexts',type=int,nargs='+',required=True)
    p.add_argument('--rows',type=int,choices=(4,6),required=True)
    p.add_argument('--tokens',type=int,nargs='+',help='Must match the remaining served budgets; defaults to complete reference streams')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check-cache-state',action='store_true')
    p.add_argument('--require-hca-crossing',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if len(args.contexts) not in (2, 3, 4):
        p.error("supply 2 to 4 prefix lengths")
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(1)
    device=torch.device('cuda',rank);dist.init_process_group('nccl',device_id=device)
    source_root=Path(__file__).resolve().parents[1]
    def source_inventory():
        return {str(path.relative_to(source_root)):hashlib.sha256(path.read_bytes()).hexdigest()
                for path in source_root.rglob('*') if path.suffix in ('.py','.cu','.cuh')}
    source_identity=source_inventory()
    prefills,expected,refs,reference_bs2_rounds,request_rids=load_pair(args.reference,args.contexts,rank,device)
    if args.tokens is None: args.tokens=[len(value) for value in expected]
    assert list(args.tokens)==[len(value) for value in expected], 'Completion changes attention partitions; match actual served budgets'
    assert all(len(v)>=n for v,n in zip(expected,args.tokens))
    assert all(p['sglang_taps']==[40,41,42] for p in prefills)
    positions=[p['context'] for p in prefills]
    if rank==0:print('Loading oracle graph',len(positions),args.rows,args.contexts,flush=True)
    # Pool mailboxes at setup; avoids repeated NVLS rendezvous handles. Kernels
    # still own disjoint packets and epochs, exactly as in standalone owners.
    with live_checkpoint(device) as ckpt,SharedSetup(device,capacity_bytes=256*1024*1024*len(positions)):
        model=DSparkBatch(ckpt,device,rows=args.rows,start_positions=positions,
            max_position=min(262400,max(positions)+256),max_new_tokens=args.tokens,ignore_eos=True)
    states=pad_prefix(model,prefills)
    def reset():
        model.import_prefix(states,[p['draft_rings'] for p in prefills],[p['anchor'] for p in prefills])
    proxies=[SimpleNamespace(device=device,rows=args.rows,target=SimpleNamespace(blocks=[
        SimpleNamespace(attention=b.attention.owners[r]) for b in model.target.blocks])) for r in range(len(args.contexts))]
    graph=model.capture(states,[p['draft_rings'] for p in prefills],[p['anchor'] for p in prefills])
    records=[];passed=True;done_request_seen=False
    expected_rings=[[r.clone() for r in pre["draft_rings"]] for pre in prefills]
    for iteration in range(sum(args.tokens)):
        before=model.control.clone();done=before[:,4].bool().tolist()
        if all(done):break
        positions=before[:,0].tolist();remaining=(before[:,3]-before[:,2]).tolist()
        snapshots=[stage_cache_check(proxy,pos) for proxy,pos in zip(proxies,positions)] if args.check_cache_state else None
        graph.replay();torch.cuda.synchronize()
        row={'round':iteration,'positions':positions,'controls':model.control.tolist(),'requests':[]}
        for request in range(len(args.contexts)):
            lo=request*args.rows;count=int(model.control[request,6]);generated=int(model.control[request,2])
            actual=model.tokens[request,:generated].tolist()
            rec={'request':request,'tokens_exact':actual==expected[request][:generated],
                 'count':count,'done_before':done[request]}
            passed &= rec['tokens_exact'] and not int(model.control[request,5])
            if snapshots is not None:
                rec['cache']=finish_cache_check(proxies[request],snapshots[request],positions[request],count)
                passed &= all(all(x.values()) for x in rec['cache'])
            if done[request]:
                done_request_seen=True
                assert count==0 and torch.equal(model.control[request,:6],before[request,:6])
                row['requests'].append(rec);continue
            assert positions[request] in refs[request],('missing actual reference',request,positions[request])
            ref,index=refs[request][positions[request]];bs=ref['batch_size']
            active_positions={rid:positions[r] for r,rid in enumerate(request_rids) if not done[r]}
            reference_positions={rid:int(ref['position'][i]) for i,rid in enumerate(ref['rids'])}
            assert reference_positions==active_positions, ('active batch mismatch',reference_positions,active_positions)
            rec.update(reference_batch_size=bs,reference_index=index,reference_rids=ref['rids'])
            assert ref['verify_ids'].numel()==bs*args.rows
            rec['layers']=layer_metrics(model,ref,index,request,args.rows)
            passed &= all(gate(m) for m in rec['layers'].values())
            ids=ref['verify_ids'].reshape(bs,args.rows)[index]
            logits=ref['target_logits'].reshape(bs,args.rows,129280)[index]
            rec['ids_exact']=torch.equal(model.verify_ids[lo:lo+args.rows],ids)
            rec['argmax_exact']=torch.equal(model.target.sampler.sampled[lo:lo+args.rows],logits.argmax(-1))
            rec['count_exact']=count==min(int(ref['accepted'][index]),remaining[request])
            passed &= rec['ids_exact'] and rec['argmax_exact'] and rec['count_exact']
            rec['metrics']={
                'logits':metrics(model.target.logits[lo:lo+args.rows],logits),
                'taps':metrics(model.draft.main_hidden[lo:lo+args.rows],ref['verify_hidden'].reshape(bs,args.rows,12288)[index]),
                'base':metrics(model.draft.base[lo:lo+args.rows-1].bfloat16().float(),ref['base_logits'].reshape(bs,args.rows-1,16160)[index]),
                'confidence_features':metrics(model.draft.head.raw[lo:lo+args.rows-1],ref['confidence_features'].reshape(bs,args.rows-1,4096)[index]),
                'corrected':metrics(model.draft.corrected[request*(args.rows-1):(request+1)*(args.rows-1)],
                    ref['corrected_logits'].reshape(bs,args.rows-1,129280)[index,:,rank*16160:(rank+1)*16160]),
            }
            for stage,kv in enumerate(model.draft.context_kv):
                wanted=ref['context_kv'][stage].reshape(bs,args.rows,512)[index]
                rec['metrics'][f'context_kv{stage}']=metrics(kv[lo:lo+args.rows],wanted)
            # The SGLang writer's accepted rows, not reconstructed hidden KV,
            # are the authority for draft ring contents. Budget-clipped tail
            # leaves later rows untouched, so update only the committed span.
            for stage,block in enumerate(model.draft.blocks):
                ring=block.attention.owners[request].ring
                slots=torch.arange(positions[request],positions[request]+count,device=device)%128
                wanted=expected_rings[request][stage]
                wanted[slots]=ref['draft_rings'][index][stage][slots]
                rec['metrics'][f'draft_ring{stage}']=metrics(ring,wanted)
            passed &= all(gate(m) for m in rec['metrics'].values())
            row['requests'].append(rec)
        records.append(row)
        agreed=torch.tensor(int(passed),device=device);dist.all_reduce(agreed,op=dist.ReduceOp.MIN)
        passed=bool(agreed)
        if rank==0:print('Round',iteration,'AL',model.control[:,6].tolist(),'passed',passed,flush=True)
        if not passed:break
    finished=bool(model.control[:,4].all())
    passed &= finished and all(model.tokens[r,:n].tolist()==expected[r][:n] for r,n in enumerate(args.tokens))
    crossings=[]
    for iteration,row in enumerate(records):
        for request in range(len(args.contexts)):
            before,after=row['positions'][request],row['controls'][request][0]
            if after//128>before//128:
                boundary=after//128*128
                consumed=any(later['positions'][request]>=boundary and not later['requests'][request]['done_before']
                             for later in records[iteration+1:])
                crossings.append(dict(request=request,boundary=boundary,consumed=consumed))
    if args.require_hca_crossing:
        passed &= any(crossing['consumed'] for crossing in crossings)
    # Forced completion has a different active-query schedule from the saved
    # two-active-request reference. These extra probes check state isolation;
    # all numerical gates above use the actual matching BS2-to-BS1 trajectory.
    def peer_progress(peer,before,tokens_before):
        lo=peer*args.rows
        count=int(model.control[peer,6]);generated=int(model.control[peer,2])
        wanted=min(int(model.target.sampler.count[peer]),int(before[3]-before[2]))
        finite=all(bool(torch.isfinite(value[lo:lo+args.rows]).all())
                   for b in model.target.blocks+model.draft.blocks
                   for value in (b.attn_hc.normalized,b.attention.output,b.ffn_hc.normalized,b.moe.output,b.ffn_hc.residual_out))
        return (count==wanted and 0<count<=args.rows and not int(model.control[peer,5])
                and int(model.control[peer,0])==int(before[0])+count and generated==int(before[2])+count
                and torch.equal(model.tokens[peer,:int(before[2])],tokens_before[:int(before[2])])
                and torch.equal(model.tokens[peer,int(before[2]):generated],model.target.sampler.sampled[lo:lo+count])
                and finite)
    inactive_checks=[]
    if passed:
        for stopped in range(len(args.contexts)):
            reset();model.control[stopped,4]=1
            snapshot=stage_cache_check(proxies[stopped],int(model.control[stopped,0]))
            rings=[b.attention.owners[stopped].ring.clone() for b in model.draft.blocks]
            frozen=model.control[stopped].clone();frozen_tokens=model.tokens[stopped].clone()
            peer=(stopped+1)%len(args.contexts)
            for iteration in range(2):
                peer_before=model.control[peer].clone();tokens_before=model.tokens[peer].clone()
                graph.replay();torch.cuda.synchronize()
                exact=(int(model.control[stopped,6])==0 and torch.equal(model.control[stopped],frozen)
                       and torch.equal(model.tokens[stopped],frozen_tokens)
                       and all(all(v.values()) for v in finish_cache_check(proxies[stopped],snapshot,int(frozen[0]),0))
                       and all(torch.equal(b.attention.owners[stopped].ring,r) for b,r in zip(model.draft.blocks,rings)))
                exact &= peer_progress(peer,peer_before,tokens_before)
                inactive_checks.append(dict(stopped=stopped,round=iteration,passed=bool(exact),scope='state isolation and peer progress'))
        passed &= all(check['passed'] for check in inactive_checks)
    eos_checks=[]
    if passed:
        for stopped in range(len(args.contexts)):
            reset();model.control[stopped,8]=expected[stopped][1];model.control[stopped,9]=0
            position=int(model.control[stopped,0])
            snapshot=stage_cache_check(proxies[stopped],position)
            graph.replay();torch.cuda.synchronize()
            exact=(int(model.control[stopped,4])==1 and int(model.control[stopped,6])==1
                   and int(model.control[stopped,2])==2 and not int(model.control[stopped,5])
                   and model.tokens[stopped,:2].tolist()==expected[stopped][:2]
                   and bool((model.tokens[stopped,2:]==-1).all())
                   and all(all(v.values()) for v in finish_cache_check(proxies[stopped],snapshot,position,1)))
            snapshot=stage_cache_check(proxies[stopped],int(model.control[stopped,0]))
            rings=[b.attention.owners[stopped].ring.clone() for b in model.draft.blocks]
            frozen=model.control[stopped].clone();frozen[6]=0
            frozen_tokens=model.tokens[stopped].clone()
            peer=(stopped+1)%len(args.contexts);peer_before=model.control[peer].clone();tokens_before=model.tokens[peer].clone()
            graph.replay();torch.cuda.synchronize()
            exact &= (torch.equal(model.control[stopped],frozen) and torch.equal(model.tokens[stopped],frozen_tokens)
                      and all(all(v.values()) for v in finish_cache_check(proxies[stopped],snapshot,int(frozen[0]),0))
                      and all(torch.equal(b.attention.owners[stopped].ring,r) for b,r in zip(model.draft.blocks,rings))
                      and peer_progress(peer,peer_before,tokens_before))
            eos_checks.append(dict(stopped=stopped,passed=bool(exact),scope='EOS cutoff, state isolation and peer progress'))
        passed &= all(check['passed'] for check in eos_checks)
    agreed=torch.tensor(int(passed),device=device);dist.all_reduce(agreed,op=dist.ReduceOp.MIN)
    passed=bool(agreed)
    assert source_identity==source_inventory(),'source changed during validation'
    result=dict(passed=passed,rows=args.rows,bs=len(args.contexts),contexts=args.contexts,start_positions=[p['context'] for p in prefills],reference=str(args.reference),
                actual_full_batch_reference_rounds=reference_bs2_rounds,
                **({"actual_bs2_reference_rounds":reference_bs2_rounds} if len(args.contexts)==2 else {}),finished=finished,
                served_remaining_budgets=args.tokens,
                used_reference_batch_sizes=sorted({request['reference_batch_size'] for row in records
                    for request in row['requests'] if not request['done_before']}),
                one_finished_request_exercised=done_request_seen,inactive_owner_checks=inactive_checks,
                eos_checks=eos_checks,
                hca_crossings=crossings,records=records,source_sha256=source_identity,
                device_name=torch.cuda.get_device_name(device),tp_rank=rank)
    (args.output/f'rank{rank}.json').write_text(json.dumps(result,indent=2)+'\n')
    graph.reset();dist.barrier();dist.destroy_process_group()
    if not passed:raise SystemExit(1)

if __name__=='__main__':main()
