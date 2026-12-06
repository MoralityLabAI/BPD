"""Fresh-root native continuation after the frozen exposed-root lattice gate."""
import argparse,gzip,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil,torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'gg_bpd08'),str(HERE.parents[1]/'inkling_routing')]
from residual_development import capture,make_case,cases
from gg_bpd08a_engineering import EXPECTED_WEIGHT_HASH,EXPECTED_TOKEN_HASH,EXPECTED_SOURCE_BLOB,sha,blob
from pretrained_message_hook import AdditivePatchSpec,InklingAdditiveHook,_adapter_digest
from calibrate import build,charts

PAIRS=[(26,35),(32,47),(45,29),(51,36)]
CAL_HASH='16618c2f2e0f890e15613c5cf87d631d61c9efef1fe9c7a2835eeb30394e737a'
FACTOR_HASH='817ef343a9dc02b8d843869680bff7e967b59b78e0232f68ddfcbf7435fe2a8f'


def save_logits(path, logits):
    z=np.asarray(logits)
    if z.ndim!=1 or z.size==0 or not np.isfinite(z).all():raise ValueError('invalid full-head logits')
    np.savez_compressed(path,logits=z)


def verify_gate(cal,factors):
    if sha(cal)!=CAL_HASH or sha(factors)!=FACTOR_HASH:raise ValueError('frozen calibration or factor hash mismatch')
    data=json.loads(gzip.decompress(cal.read_bytes()))
    if data.get('primary_gate') is not True or len(data.get('calibration_roots',[]))!=4:
        raise ValueError('offline admission gate not passed')


def evalmath_spec(records):
    pilot=[]
    for rec in records:
        if rec.get('primary') is None:continue
        p=rec['primary'];pilot.append({'unit_id':rec['root'],'paired_effect':str(p['component_correct']-p['sham_correct']),
                                      'sham_effects':[str(p['sham_correct']-int(rec['clean_correct']))]})
    return {'schema_version':1,'experiment_id':'GG-BPD-08C','independent_unit':'one fresh arithmetic input, one shared grammar and checkpoint',
      'alpha':'0.05','scientific_min_effect':'0.05','target_effect':'0.20','measurement_resolution':'0.125',
      'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':6,'confirm_units_planned':128,
      'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':pilot}


def main():
    p=argparse.ArgumentParser()
    for s in ('weights','snapshot','tokenizer','research-packages','looped-repo','bpd-repo','evalmath','factors','calibration','out'):
        p.add_argument('--'+s,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    def save(name,obj,compressed=False):
        path=a.out/name;path.parent.mkdir(parents=True,exist_ok=True)
        raw=(json.dumps(obj,indent=None if compressed else 2,allow_nan=False)+'\n').encode()
        path.write_bytes(gzip.compress(raw,mtime=0) if compressed else raw)
    def beat(stage,**kw):
        save('heartbeat.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),
                               'cuda_reserved':torch.cuda.memory_reserved(),**kw})
    try:
        verify_gate(a.calibration,a.factors)
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<14*1024**3 or psutil.virtual_memory().available<8*1024**3:
            raise RuntimeError('insufficient starting resources')
        beat('hashing')
        if sha(a.weights)!=EXPECTED_WEIGHT_HASH or sha(a.tokenizer)!=EXPECTED_TOKEN_HASH or blob(a.research_packages/'transformers/models/inkling2_loop/modeling_inkling2_loop.py')!=EXPECTED_SOURCE_BLOB:
            raise RuntimeError('checkpoint or source mismatch')
        if sha(a.snapshot/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':raise RuntimeError('snapshot mismatch')
        if sha(a.looped_repo/'research_gym/inkling_routing_01/checkpoint.py')!='62752d07695129126dadb5579a652d495fb294fedc2555987893740e1e951cee':raise RuntimeError('loader mismatch')
        if sha(a.bpd_repo/'tournament/storyworld_sae/phase2/trn08_direct_weights.py')!='1179fd9fbe00fbd2ab3126b59e0fcae69902ca3cf234f6a2879613b2f840601c':raise RuntimeError('direct reader mismatch')
        sys.path[:0]=[str(a.research_packages),str(a.looped_repo),str(a.bpd_repo/'tournament/storyworld_sae')]
        from research_gym.inkling_routing_01 import checkpoint as ck
        from phase2.trn08_direct_weights import DirectWeights
        tok=Tokenizer.from_file(str(a.tokenizer));roster=cases(tok,PAIRS,'c-development')
        for i,row in enumerate(roster):row['root_id']=f'gg08c-development-{i:02d}'
        save('roster.json',roster)
        factors=load_file(a.factors,device='cpu');basis=np.linalg.qr(factors['U'].numpy().astype(np.float64).T)[0]
        beat('load_model');started=time.monotonic();torch.cuda.reset_peak_memory_stats()
        failures=[];results=[];plans=[];forwards=0
        with DirectWeights(a.weights) as weights:
            model,n=ck.load_model(a.snapshot,weights,'cuda')
            if n!=176:raise RuntimeError('packed model mismatch')
            module=model.model.message_input
            def forward(row):
                nonlocal forwards
                forwards+=1
                with torch.inference_mode():
                    x=torch.tensor([row['tokens']],device='cuda')
                    h=model.model(x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
                    return model.logit_softcap(model.lm_head(h[:,-1]).float())[0,:200058].detach().cpu().numpy().copy()
            for row in roster:
                rid=row['root_id'];beat('capture_start',root=rid);forwards+=1
                try:
                    arr=capture(model,row['tokens']);(a.out/'captures').mkdir(exist_ok=True)
                    np.savez_compressed(a.out/'captures'/(rid+'.npz'),**arr)
                    case,closure=make_case(row,arr,factors,EXPECTED_WEIGHT_HASH)
                    save('flows/'+rid+'.json.gz',{'case':case,'closure':closure},True)
                    plan=build(case,basis);plans.append(plan);save('plans/'+rid+'.json.gz',plan,True)
                    base=arr['block3'][0,-1].tolist();sid=plan['site_id'];clean=arr['logits']
                    zero=[0.]*len(base);q={'component':6,'kind':'component','sign':1,'delta':zero,'delta_sha256':_adapter_digest(zero)}
                    beat('zero_start',root=rid)
                    with InklingAdditiveHook(module,AdditivePatchSpec(sid,q,tuple(base))) as hook:z=forward(row)
                    parity=float(np.max(np.abs(z-clean)))
                    if parity>.003:raise RuntimeError('zero-hook full-head parity failed')
                    (a.out/'logits').mkdir(exist_ok=True)
                    save_logits(a.out/'logits'/(rid+'-zero.npz'),z)
                    save('zero/'+rid+'.json.gz',{'max_abs':parity,'receipt':hook.finish()},True)
                    record={'root':rid,'clean_correct':bool(int(clean.argmax())==row['correct']),
                            'clean_contrast':float(clean[row['correct']]-clean[row['distractor']]),
                            'zero_max_abs':parity,'doses':[],'primary':None}
                    for dose_row in plan['rows']:
                        dose=dose_row['relative_dose'];entry={'dose':dose,'admitted':dose_row['admitted'],'arms':[]}
                        if not dose_row['admitted']:
                            failures.append({'root':rid,'dose':dose,'reason':'geometry admission failed','pair':dose_row['pair'],
                                             'component_metrics':dose_row['symmetric']['metrics'],'sham_metrics':dose_row['sham']['metrics']})
                            record['doses'].append(entry);save('failures.json',failures);continue
                        for kind,source in [('component','symmetric'),('radial_sham','sham')]:
                            for sign,name in [(-1,'minus'),(1,'plus')]:
                                delta=dose_row[source][name]
                                q={'component':6,'kind':kind,'sign':sign,'delta':delta,'delta_sha256':_adapter_digest(delta)}
                                beat('arm_start',root=rid,dose=dose,kind=kind,sign=sign)
                                try:
                                    with InklingAdditiveHook(module,AdditivePatchSpec(sid,q,tuple(base))) as hook:z=forward(row)
                                    receipt=hook.finish();c=float(z[row['correct']]-z[row['distractor']]);correct=bool(int(z.argmax())==row['correct'])
                                    namefile=f'{rid}-{dose:.2f}-{kind}-{sign}.json.gz'
                                    save_logits(a.out/'logits'/(namefile[:-8]+'.npz'),z)
                                    save('arms/'+namefile,{'contrast':c,'correct':correct,'receipt':receipt},True)
                                    entry['arms'].append({'kind':kind,'sign':sign,'contrast':c,'correct':correct,'delivery_error_l2':receipt['delivered']['error_l2']})
                                except Exception as e:
                                    failures.append({'root':rid,'dose':dose,'kind':kind,'sign':sign,'type':type(e).__name__,'reason':str(e)})
                                    save('failures.json',failures)
                        if dose==.05 and len(entry['arms'])==4:
                            cc=np.mean([x['correct'] for x in entry['arms'] if x['kind']=='component'])
                            sc=np.mean([x['correct'] for x in entry['arms'] if x['kind']=='radial_sham'])
                            record['primary']={'component_correct':float(cc),'sham_correct':float(sc)}
                        record['doses'].append(entry);save('partial_results.json',results+[record])
                    results.append(record);save('results.json',results);beat('root_complete',root=rid)
                except Exception as e:
                    failures.append({'root':rid,'type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc()})
                    save('failures.json',failures);results.append({'root':rid,'primary':None,'error':type(e).__name__});save('results.json',results)
            save('failures.json',failures)
            if plans:save('charts.json.gz',charts(plans),True)
            spec=evalmath_spec(results)
            if spec['pilot']:
                save('evalmath_input.json',spec)
                proc=subprocess.run([sys.executable,str(a.evalmath/'skills/evalmath-mechinterp-power/scripts/preflight.py'),
                    '--pilot',str(a.out/'evalmath_input.json'),'--out',str(a.out/'evalmath_output.json'),'--strict'],capture_output=True,text=True)
                save('evalmath_run.json',{'exit_code':proc.returncode,'stderr':proc.stderr,
                     'complete_roots':len(spec['pilot']),'selection_warning':'incomplete roots omitted; no imputation'})
            else:save('evalmath_run.json',{'status':'NOT_RUN_NO_ADMITTED_EFFECTS','complete_roots':0})
            save('run.json',{'status':'COMPLETE' if len(results)==4 and not failures else 'INCOMPLETE',
                 'roots':len(results),'complete_primary_roots':len(spec['pilot']),'failure_count':len(failures),
                 'native_forwards':forwards,'elapsed_seconds':time.monotonic()-started,
                 'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()})
            beat('complete')
    except Exception as e:
        save('fatal.json',{'type':type(e).__name__,'reason':str(e),'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
