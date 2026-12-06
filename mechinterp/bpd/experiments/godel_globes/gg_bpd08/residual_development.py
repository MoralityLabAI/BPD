"""Local-only GG-BPD-08B factor fit and unsealed development pilot."""
import argparse, hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil
import torch
from safetensors.torch import save_file, load_file
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
sys.path[:0]=[str(ROOT),str(HERE.parents[1]/'inkling_routing')]
from gg_bpd08a_engineering import EXPECTED_WEIGHT_HASH, EXPECTED_TOKEN_HASH, EXPECTED_SOURCE_BLOB, sha, blob
from pretrained_message_hook import AdditivePatchSpec, InklingAdditiveHook, _adapter_digest
from residual_math import windows, fit_factors, account
import adapter
from mechinterp.bpd.experiments.inkling_component_flow.factor_flow import (
    ExecutionSite, ReaderSpec, WriteLedger, component_reader_flow, to_jsonable)

TRAIN=[(10,11),(12,13),(14,17),(16,19),(18,21),(20,23),(22,25),(24,27)]
CAL=[(15,28),(19,37)]
DEV=[(18,29),(23,34),(31,42),(44,38)]


def cases(tok, pairs, role):
    result=[]
    for i,(a,b) in enumerate(pairs):
        prompt=f'Compute the sum {a} + {b}. Answer: '
        ids=tok.encode(prompt).ids
        labels=[tok.encode(str(a+b+j),add_special_tokens=False).ids for j in (0,1)]
        if any(len(x)!=1 for x in labels) or any(tok.encode(prompt+str(a+b+j)).ids!=ids+labels[j] for j in (0,1)):
            raise ValueError('one-token verifier boundary failed')
        result.append({'root_id':f'gg08b-{role}-{i:02d}','role':role,'a':a,'b':b,'prompt':prompt,
                       'tokens':ids,'correct':labels[0][0],'distractor':labels[1][0]})
    return result


def capture(model, ids):
    layer=model.model.layers[17]; saved={}; counts={'layer':0,'attn':0,'conv':0,'reader':0}
    def lp(m,args,kw):
        if counts['layer']==0: saved['incoming']=(args[0] if args else kw['hidden_states']).detach().cpu().float().numpy()
        counts['layer']+=1
    def ao(m,args,out):
        if counts['attn']==0: saved['attention']=out.detach().cpu().float().numpy()
        counts['attn']+=1
    def co(m,args,out):
        if counts['conv']==0:
            saved['x']=args[0].detach().cpu().float().numpy();saved['y']=out.detach().cpu().float().numpy()
        counts['conv']+=1
    def rp(m,args):
        if counts['reader']==0:
            saved['block2']=args[0].detach().cpu().float().numpy();saved['block3']=args[1].detach().cpu().float().numpy()
        counts['reader']+=1
    handles=[layer.register_forward_pre_hook(lp,with_kwargs=True),layer.post_attention_convolution.register_forward_hook(ao),
             layer.post_mlp_convolution.register_forward_hook(co),model.model.message_input.register_forward_pre_hook(rp)]
    try:
        with torch.inference_mode():
            x=torch.tensor([ids],device='cuda')
            h=model.model(x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
            logits=model.logit_softcap(model.lm_head(h[:,-1]).float())[0,:200058].detach().cpu().numpy().copy()
    finally:
        for h in handles:h.remove()
    if counts!={'layer':3,'attn':3,'conv':3,'reader':24}:raise RuntimeError('incomplete capture')
    saved.update(weight=layer.post_mlp_convolution.conv1d.weight.detach().cpu().float().numpy(),
                 queries=model.model.message_input.query[0].detach().cpu().float().numpy(),
                 eps=np.array(float(model.model.message_input.norm.eps)),logits=logits)
    return saved


def make_case(case, arrays, factors, checkpoint):
    dev='cuda'
    t=lambda name:torch.as_tensor(arrays[name],device=dev,dtype=torch.bfloat16)
    w=torch.as_tensor(arrays['weight'],device=dev,dtype=torch.float32)
    values=account(t('x'),w,t('y'),t('incoming'),t('attention'),t('block3'),factors['V'],factors['U'])
    token=len(case['tokens'])-1
    ws=ExecutionSite(case['root_id'],checkpoint,case['root_id'],token,0,18,'layers.17.post_mlp_convolution','depth')
    rs=ExecutionSite(case['root_id'],checkpoint,case['root_id'],token,1,7,'message_input.layer0','depth')
    ledger=WriteLedger(ws,values['components'],values['residual'],torch.zeros_like(values['residual']),
        values['observed'],values['activations'],values['writer_error'],1e-5,1e-5,'bfloat16','bfloat16')
    reader=ReaderSpec(rs,('Q','K','V','MoE'),torch.tensor(arrays['queries']),float(arrays['eps']))
    flow=component_reader_flow(ledger,reader,torch.tensor(arrays['block2'][0,-1,0]),
        torch.tensor(arrays['block3'][0,-1]),values['other'],atol=1e-5,rtol=1e-5)
    item={'observed_output':values['observed'].tolist(),'flow':to_jsonable(flow)}
    adapter.inspect(item)
    return item, {'writer_error':values['writer_error'],'boundary_error':values['boundary_error']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['fit','develop'],required=True)
    for s in ('weights','snapshot','tokenizer','research-packages','looped-repo','bpd-repo','evalmath','out'):
        p.add_argument('--'+s,type=Path,required=True)
    p.add_argument('--factors',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        target=a.out/name;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    def beat(stage,**kw):
        save('heartbeat.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),
                               'cuda_reserved':torch.cuda.memory_reserved(),**kw})
    try:
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<14*1024**3 or psutil.virtual_memory().available<8*1024**3:
            raise RuntimeError('insufficient starting resources')
        beat('hashing')
        if sha(a.weights)!=EXPECTED_WEIGHT_HASH or sha(a.tokenizer)!=EXPECTED_TOKEN_HASH or blob(a.research_packages/'transformers/models/inkling2_loop/modeling_inkling2_loop.py')!=EXPECTED_SOURCE_BLOB:
            raise RuntimeError('native source hash mismatch')
        if sha(a.snapshot/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise RuntimeError('snapshot mismatch')
        if sha(a.looped_repo/'research_gym/inkling_routing_01/checkpoint.py')!='62752d07695129126dadb5579a652d495fb294fedc2555987893740e1e951cee':raise RuntimeError('loader mismatch')
        if sha(a.bpd_repo/'tournament/storyworld_sae/phase2/trn08_direct_weights.py')!='1179fd9fbe00fbd2ab3126b59e0fcae69902ca3cf234f6a2879613b2f840601c':raise RuntimeError('direct reader mismatch')
        sys.path[:0]=[str(a.research_packages),str(a.looped_repo),str(a.bpd_repo/'tournament/storyworld_sae')]
        from research_gym.inkling_routing_01 import checkpoint as ck
        from phase2.trn08_direct_weights import DirectWeights
        tok=Tokenizer.from_file(str(a.tokenizer))
        train=cases(tok,TRAIN,'train'); cal=cases(tok,CAL,'calibration'); dev=cases(tok,DEV,'development')
        save('roster.json',{'train':train,'calibration':cal,'development':dev})
        if a.stage=='develop':
            if a.factors is None or not a.factors.is_file():raise ValueError('frozen factor file required')
            factors=load_file(a.factors,device='cpu');factor_sha=sha(a.factors)
        beat('loading_model');started=time.monotonic(); torch.cuda.reset_peak_memory_stats()
        with DirectWeights(a.weights) as weights:
            model,n=ck.load_model(a.snapshot,weights,'cuda')
            if n!=176:raise RuntimeError('packed model mismatch')
            chosen=train if a.stage=='fit' else cal+dev
            captures={}
            for row in chosen:
                rid=row['root_id'];beat('capture_start',root=rid)
                arrays=capture(model,row['tokens']);captures[rid]=arrays
                target=a.out/'captures';target.mkdir(exist_ok=True)
                np.savez_compressed(target/(rid+'.npz'),**arrays)
                beat('capture_saved',root=rid)
            if a.stage=='fit':
                xs=[];ys=[]
                for row in train:
                    z=captures[row['root_id']];k=z['weight'].shape[-1]
                    xs.append(windows(torch.tensor(z['x'][0]),k));ys.append(torch.tensor(z['y'][0,k-1:]))
                beat('factor_fit')
                v,u,lam=fit_factors(torch.cat(xs).cuda(),torch.cat(ys).cuda(),rank=8,ridge=1e-4)
                v=v.float().cpu().contiguous();u=u.float().cpu().contiguous()
                x=torch.cat(xs).double();y=torch.cat(ys).double();pred=x@v.double()@u.double()
                save_file({'V':v,'U':u},str(a.out/'factors.safetensors'))
                save('fit.json',{'status':'FACTOR_FIT_COMPLETE','rank':8,'ridge_lambda':lam,'training_roots':len(train),
                     'token_windows':len(x),'mse':float((pred-y).square().mean()),'target_mse':float(y.square().mean()),
                     'factor_sha256':sha(a.out/'factors.safetensors'),'model_forwards':len(train),
                     'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),
                     'peak_cuda_reserved':torch.cuda.max_memory_reserved()})
                beat('fit_complete');return
            allrows=cal+dev;case_data=[];audits={}
            for row in allrows:
                case_data_item, audit=make_case(row,captures[row['root_id']],factors,EXPECTED_WEIGHT_HASH)
                case_data.append(case_data_item);audits[row['root_id']]=audit
            splits={r['root_id']:('dev' if r['role']=='calibration' else 'confirm') for r in allrows}
            hook=HERE.parents[1]/'inkling_routing/pretrained_message_hook.py'
            endpoint={'type':'frozen_logit_contrasts','dimension':1,'definition':'native full-head logit exact sum minus sum+1 at last prompt token'}
            cap={'schema':'gg-bpd08/native-capture/v1','evidence_class':'NATIVE_CAPTURE_DECLARED',
                 'checkpoint_sha256':EXPECTED_WEIGHT_HASH,'decomposition_sha256':factor_sha,'hook_sha256':sha(hook),
                 'root_split':splits,'split_sha256':adapter.digest(splits),'endpoint_spec':endpoint,'cases':case_data}
            save('capture.json',cap);save('closure.json',audits)
            plan=adapter.plan(cap,k=1,relative_dose=.02);save('plan.json',plan)
            byroot={r['root_id']:r for r in dev}; rows=[];failures=[];clean={}; model_calls=len(allrows)
            module=model.model.message_input
            def forward(row):
                nonlocal model_calls
                model_calls+=1
                with torch.inference_mode():
                    x=torch.tensor([row['tokens']],device='cuda')
                    h=model.model(x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
                    return model.logit_softcap(model.lm_head(h[:,-1]).float())[0,:200058].detach().cpu().numpy().copy()
            for site in plan['sites']:
                row=byroot[site['root']]; arr=captures[row['root_id']];base=arr['block3'][0,-1].tolist();clean[site['site_id']]=bool(int(arr['logits'].argmax())==row['correct'])
                zero=[0.]*len(base);zr={'component':0,'kind':'component','sign':1,'delta':zero,'delta_sha256':_adapter_digest(zero)}
                beat('zero_start',root=row['root_id'])
                try:
                    with InklingAdditiveHook(module,AdditivePatchSpec(site['site_id'],zr,tuple(base))) as h:z=forward(row)
                    parity=float(np.max(np.abs(z-arr['logits'])))
                    if parity>.003:raise ValueError('zero-hook full-head parity failure')
                    save('zero/'+row['root_id']+'.json',{'max_abs':parity,'receipt':h.finish()})
                except Exception as e:
                    failures.append({'root':row['root_id'],'arm':'zero','type':type(e).__name__,'reason':str(e)})
                    for q in site['requests']:failures.append({'root':row['root_id'],'request':q,'reason':'zero-hook failed'})
                    save('failures.json',failures);continue
                for q in site['requests']:
                    beat('arm_start',root=row['root_id'],component=q['component'],kind=q['kind'],sign=q['sign'])
                    try:
                        base_t=torch.tensor(base,dtype=torch.bfloat16);delta=torch.tensor(q['delta'],dtype=torch.float64)
                        delivered=(base_t.float().double()+delta).bfloat16().float()-base_t.float()
                        err=torch.linalg.vector_norm(delivered.double()-delta).item();norm=torch.linalg.vector_norm(delta).item()
                        if err>.01*norm:
                            failures.append({'root':row['root_id'],'request':q,'reason':'preflight cast delivery above 1%',
                                             'delivered_delta':delivered.tolist(),'error_l2':err,'requested_l2':norm})
                            save('failures.json',failures);continue
                        spec=AdditivePatchSpec(site['site_id'],q,tuple(base))
                        with InklingAdditiveHook(module,spec) as h:z=forward(row)
                        contrast=float(z[row['correct']]-z[row['distractor']]);correct=bool(int(z.argmax())==row['correct'])
                        rows.append(h.outcome_row(contrasts=[contrast],task_correct=correct))
                        name=f"{row['root_id']}-{q['component']}-{q['kind']}-{q['sign']}"
                        save('arms/'+name+'.json',h.finish());save('partial_rows.json',rows)
                    except Exception as e:
                        failures.append({'root':row['root_id'],'request':q,'type':type(e).__name__,'reason':str(e)})
                        save('failures.json',failures)
            out={'schema':'gg-bpd08/native-outcomes/v1','plan_sha256':plan['plan_sha256'],
                 'endpoint_sha256':plan['endpoint_sha256'],'clean_task_correct':clean,'rows':rows}
            save('outcomes.json',out);save('failures.json',failures)
            try:save('audit.json',adapter.evaluate(plan,out)); audit_status='PASS'
            except Exception as e:audit_status='INCOMPLETE';save('audit_failure.json',{'type':type(e).__name__,'reason':str(e)})
            pilot=[]; lookup={(z['site_id'],z['component'],z['kind'],z['sign']):z for z in rows}
            for site in plan['sites']:
                c=site['selected']['matched'][0];sid=site['site_id']
                try:
                    comp=sum(int(lookup[sid,c,'component',s]['task_correct']) for s in (-1,1))/2
                    sham=sum(int(lookup[sid,c,'radial_sham',s]['task_correct']) for s in (-1,1))/2
                except KeyError:continue
                pilot.append({'unit_id':site['root'],'paired_effect':str(comp-sham),'sham_effects':[str(sham-int(clean[sid]))]})
            if len(pilot)==4:
                spec={'schema_version':1,'experiment_id':'GG-BPD-08B','independent_unit':'development arithmetic root within one grammar and one checkpoint',
                      'alpha':'0.05','scientific_min_effect':'0.05','target_effect':'0.20','measurement_resolution':'0.125',
                      'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':6,'confirm_units_planned':128,
                      'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':pilot}
                save('evalmath_input.json',spec)
                r=subprocess.run([sys.executable,str(a.evalmath/'skills/evalmath-mechinterp-power/scripts/preflight.py'),
                                  '--pilot',str(a.out/'evalmath_input.json'),'--out',str(a.out/'evalmath_output.json'),'--strict'],capture_output=True,text=True)
                save('evalmath_run.json',{'exit_code':r.returncode,'stderr':r.stderr})
            else:save('evalmath_run.json',{'status':'NOT_RUN_INCOMPLETE_PRIMARY_ARMS','complete_primary_roots':len(pilot)})
            save('run.json',{'status':audit_status,'assigned_roots':4,'assigned_requests':sum(len(s['requests']) for s in plan['sites']),
                 'completed_requests':len(rows),'failures':len(failures),'model_forwards':model_calls,
                 'elapsed_seconds':time.monotonic()-started,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),
                 'peak_cuda_reserved':torch.cuda.max_memory_reserved(),'factor_sha256':factor_sha})
            beat('complete')
    except Exception as e:
        save('fatal.json',{'type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
