"""Single-process native pilot, fixed rank-four paired tournament."""
import hashlib,json,os,sys,time,traceback,faulthandler
faulthandler.enable(all_threads=True)
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np
import psutil,torch
from phase2.trn08_direct_weights import DirectWeights
from safetensors.torch import load_file
from tokenizers import Tokenizer
from gym.atlas import factor_bank
from phase2.transport_native import collect_panel,rows_from_panel,capture
from phase2.transport import save_bank
from phase2.response_controls import archive_raw
from phase2.loop_lens_native import head_digest,save_clean,load_clean
from phase2.trn08_data import make_cases
import phase2.lens_tournament as tournament
from phase2.lens_tournament_native import fit_native,evaluate_native

OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59')
OUT=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-tournament-direct')
sys.path[:0]=[str(OLD/'work/gpu-research-packages'),str(OLD/'outputs/LoopedTransformers')]
from research_gym.inkling_routing_01 import checkpoint as ck

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False))
    for attempt in range(100):
        try:t.replace(p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def beat(stage,**kw):dump(OUT/'heartbeat-resume2.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved(),**kw})

def main():
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<14*1024**3 or psutil.virtual_memory().available<8*1024**3:raise RuntimeError('insufficient starting resources')
    shard=Path('D:/models/inkling-2-mini')/ck.WEIGHTS; snap=OLD/'work/bpd-site17/snapshot'; factor=OLD/'work/native-optimizer-fit/fit.safetensors'
    beat('hashing_checkpoint')
    if sha(shard)!=ck.FILE_HASHES[ck.WEIGHTS] or sha(snap/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5' or sha(factor)!='c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3':raise ValueError('source hash mismatch')
    tokenfile=next((x for x in Path(r'C:\Users\patri\.cache\huggingface\hub\models--thinkingmachines--Inkling-2-Mini\snapshots').glob('*/tokenizer.json') if sha(x)==ck.FILE_HASHES['tokenizer.json']),None)
    if tokenfile is None:raise RuntimeError('pinned tokenizer missing')
    tok=Tokenizer.from_file(str(tokenfile)); cases=make_cases(tok)
    if cases!=json.loads((OUT/'case_plan.json').read_text()):raise ValueError('resume case plan differs')
    label_ids=sorted({r['label_id'] for r in cases if r['split'] in ('train','lens_train')});monitor_ids=label_ids[:min(12,len(label_ids))]
    if len(label_ids)<4 or len(monitor_ids)<2:raise ValueError('insufficient label diversity')
    f=load_file(factor,device='cpu');stem='model.layers.17.self_attn.q_proj.linear.';v=f[stem+'V'].float().numpy();u=f[stem+'U'].float().numpy()
    beat('loading_model');started=time.monotonic()
    with DirectWeights(shard) as weights:
        model,n=ck.load_model(snap,weights,'cuda')
        if n!=176:raise ValueError('packed model mismatch')
        source=model.model.layers[17].self_attn.q_proj.linear;target=model.model.layers[17]
        weight=source.weight.detach().float().cpu().numpy();bias=np.zeros(weight.shape[0],np.float32) if source.bias is None else source.bias.detach().float().cpu().numpy();bank,fd=factor_bank(weight,v,u,bias)
        identity=json.loads((OUT/'identity.json').read_text());expected_head=identity.pop('head_sha256');identity.pop('visits')
        if fd!=identity['factor_digest'] or identity['checkpoint_sha256']!=ck.FILE_HASHES[ck.WEIGHTS] or identity['factor_source_sha256']!=sha(factor):raise ValueError('resume source identity differs')
        class NativeHead(torch.nn.Module):
            def __init__(self):super().__init__();self.norm=model.model.norm;self.unembed=model.lm_head;self.cap=model.logit_softcap
            def forward(self,h):return self.cap(self.unembed(self.norm(h)).float())[:,:200058]
        head=NativeHead().eval();hh=head_digest(head)
        if hh!=expected_head:raise ValueError('resume head differs')
        dump(OUT/'resume-provenance.json',{'original_adapter_sha256':identity['adapter_source_sha256'],'resume_orchestrator_sha256':sha(Path(__file__)),'original_partial_sha256':sha(OUT/'lens_train-partial-before-resume.npz'),'original_failure_sha256':sha(OUT/'failure-before-resume.json'),'head_sha256':hh})
        cursor=[None];logits=[];forwards=[0]
        def forward():
            forwards[0]+=1;beat('forward_start',case_id=cursor[0]['case_id'],call=forwards[0]);ids=torch.tensor([cursor[0]['token_ids']],device='cuda')
            h=model.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state
            z=model.logit_softcap(model.lm_head(h[:,-1]).float())[0,:200058];logits.append(z.detach().float().cpu().numpy().copy());beat('forward_complete',case_id=cursor[0]['case_id'],call=forwards[0]);return z
        if not (OUT/'map/manifest.json').is_file() or not (OUT/'map-labels.json').is_file():raise ValueError('missing preserved map bank')
        def clean_bank(split):
            selected=[r for r in cases if r['split']==split];states=[];refs=[]
            if split=='lens_train':
                with np.load(OUT/'lens_train-partial-before-resume.npz',allow_pickle=False) as z:states=list(z['states'].copy())
                if len(states)!=11 or any(x.shape!=(2,2304) for x in states):raise ValueError('unexpected partial training capture')
                with torch.no_grad():refs.append(head(torch.as_tensor(states[0],device='cuda',dtype=torch.bfloat16)).float().cpu().numpy())
            for c in selected[len(states):]:
                cursor[0]=c;logits.clear();tr=capture(source,target,forward,position=c['read_position'],source_call=0,target_calls=[1,2]);states.append(tr['target'])
                if len(refs)<1:
                    with torch.no_grad():refs.append(head(torch.as_tensor(tr['target'],device='cuda',dtype=torch.bfloat16)).float().cpu().numpy())
                temp=OUT/(split+'-partial.tmp.npz');np.savez_compressed(temp,states=np.stack(states));temp.replace(OUT/(split+'-partial.npz'))
                beat('clean_saved',case_id=c['case_id'],count=len(states))
            rows=[{k:r[k] for k in ('case_id','root_id','split','read_position','prompt_sha256','token_ids_sha256','family')} for r in selected]
            save_clean(OUT/split,identity,rows,np.stack(states),np.stack(refs),hh,split=split)
            manifest=OUT/split/'manifest.json';metadata=json.loads(manifest.read_text());metadata['capture_orchestrator_sha256']=sha(Path(__file__));metadata['resume_provenance_sha256']=sha(OUT/'resume-provenance.json');dump(manifest,metadata)
            dump(OUT/(split+'-labels.json'),{r['case_id']:r['label_id'] for r in selected})
        clean_bank('lens_train')
        # Record progress after every sequential fit so the supervisor detects hangs.
        original=tournament.fit_arm
        def tracked(*args,**kwargs):
            beat('fit_start',arm=kwargs['arm']);result=original(*args,**kwargs);beat('fit_complete',arm=kwargs['arm']);return result
        tournament.fit_arm=tracked
        beat('map_fit_start');fit_native(head,identity,OUT/'map/manifest.json',OUT/'map-labels.json',OUT/'lens_train/manifest.json',OUT/'lens_train-labels.json',OUT/'frozen',label_ids=label_ids,monitor_ids=monitor_ids,budgets=[8,32],target_parameters=150000,steps=120,batch=4,device='cuda',head_dtype=torch.bfloat16)
        beat('frozen_complete');clean_bank('evaluation');beat('evaluation_start')
        scores=evaluate_native(head,identity,OUT/'frozen',OUT/'evaluation/manifest.json',OUT/'evaluation-labels.json',OUT/'evaluation-results',device='cuda',head_dtype=torch.bfloat16,batch=4)['scores']
        em,ea=load_clean(OUT/'evaluation/manifest.json','evaluation'); gold=json.loads((OUT/'evaluation-labels.json').read_text()); evaluations=[]
        with torch.no_grad():
            for row,h in zip(em['rows'],ea['states']):
                z=head(torch.as_tensor(h,device='cuda',dtype=torch.bfloat16)).float();y=torch.full((len(h),),gold[row['case_id']],device='cuda',dtype=torch.long)
                top=z.topk(10,dim=-1).indices.cpu().numpy();loss=torch.nn.functional.cross_entropy(z,y,reduction='none').cpu().numpy()
                evaluations.append({'case_id':row['case_id'],'family':row['family'],'gold':gold[row['case_id']],'top_ids':top.tolist(),'nll':loss.tolist()})
        dump(OUT/'evaluation-results'/'ordinary-logit.json',evaluations)
        # Random-map versus raw is an observed control contrast, not an independently calibrated sham repeat.
        b=scores['8-111-joint_bpd__learned']['root_accuracy']; r=scores['8-111-joint_random_source__learned']['root_accuracy']; q=scores['8-111-raw__learned']['root_accuracy']
        if not (b.keys()==r.keys()==q.keys()):raise ValueError('paired root roster mismatch')
        pilot={'schema_version':1,'experiment_id':'TRN08-native-eight-arm-development','independent_unit':'generated task root; grammar dependence unverified','alpha':'0.05','scientific_min_effect':'0.05','target_effect':'0.1','measurement_resolution':'0.00001','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':16,'confirm_units_planned':64,'pilot':[{'unit_id':k,'paired_effect':str(b[k]-r[k]),'sham_effects':[str(r[k]-q[k])]} for k in sorted(b)],'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False}
        dump(OUT/'evaluation-results'/'preflight-input.json',pilot)
        import importlib.util
        spec=importlib.util.spec_from_file_location('evalmath_preflight',r'C:\Users\patri\Documents\Codex\2026-11-22\reiv\work\EvalMath\skills\evalmath-mechinterp-power\scripts\preflight.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result=module.preflight(pilot);result['control_limitation']='Random-source versus raw is a matched observational control contrast, not independent sham-repeat calibration; no confirmation claim.';dump(OUT/'evaluation-results'/'preflight.json',result)
        beat('complete',forwards=forwards[0]);dump(OUT/'runtime.json',{'seconds':time.monotonic()-started,'forwards':forwards[0],'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()})
    beat('cleanup_complete')
if __name__=='__main__':
    try:main()
    except BaseException as e:
        OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise




