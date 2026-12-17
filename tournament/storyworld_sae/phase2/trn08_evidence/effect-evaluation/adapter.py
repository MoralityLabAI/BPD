"""Held-out finite native effect prediction after the complete lens freeze."""
import hashlib,json,os,sys,time,traceback
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import numpy as np,psutil,torch
from safetensors.torch import load_file
from gym.atlas import factor_bank
from phase2.trn08_direct_weights import DirectWeights
from phase2.transport_native import collect_panel,rows_from_panel
from phase2.transport import save_bank,root_average
from phase2.response_controls import archive_raw
from phase2.constrained_lens import centered_effect_bank
from phase2.loop_lens_native import guard,exposure
from phase2.lens_tournament import load_suite,reload_lens,effects
OLD=Path(r'C:\Users\patri\Documents\Codex\2026-12-04\deadline-saturday-dec-5-7-59');RUN=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-tournament-direct');OUT=Path(r'C:\Users\patri\Documents\Codex\2026-12-05\files-pasted-by-the-user-trn\work\trn08-effect-evaluation')
sys.path[:0]=[str(OLD/'work/gpu-research-packages'),str(OLD/'outputs/LoopedTransformers')]
from research_gym.inkling_routing_01 import checkpoint as ck

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,o):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(o,indent=2,allow_nan=False))
    for attempt in range(100):
        try:t.replace(p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def beat(stage,**kw):dump(OUT/'heartbeat.json',{'stage':stage,'time':time.time(),'cuda_allocated':torch.cuda.memory_allocated(),'cuda_reserved':torch.cuda.memory_reserved(),**kw})
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<14*1024**3 or psutil.virtual_memory().available<8*1024**3:raise RuntimeError('insufficient starting resources')
    frozen=json.loads((RUN/'frozen/fit.json').read_text());
    if not frozen['complete']:raise ValueError('lens freeze incomplete')
    cases=[dict(r,split='evaluation') for r in json.loads((RUN/'case_plan.json').read_text()) if r['split']=='effect_evaluation'][:4]
    guard(cases,frozen['exposure']);ev=json.loads((RUN/'evaluation/manifest.json').read_text());guard(cases,exposure(ev['rows']))
    dump(OUT/'plan.json',{'root_ids':[r['root_id'] for r in cases],'reason':'first four preregistered effect roots, one per family','frozen_fit_sha256':sha(RUN/'frozen/fit.json'),'dose':8.,'component':3,'small_fraction':.75})
    shard=Path('D:/models/inkling-2-mini')/ck.WEIGHTS;snap=OLD/'work/bpd-site17/snapshot';factor=OLD/'work/native-optimizer-fit/fit.safetensors';beat('hashing_checkpoint')
    if sha(shard)!=ck.FILE_HASHES[ck.WEIGHTS] or sha(snap/'model.safetensors')!='efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5' or sha(factor)!='c7f1049f5964ce3c7e03127e5dafd6ffb81e2201d6d9c74defc989b9cd7747d3':raise ValueError('source mismatch')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;f=load_file(factor,device='cpu');stem='model.layers.17.self_attn.q_proj.linear.';v=f[stem+'V'].float().numpy();u=f[stem+'U'].float().numpy();beat('loading_model');started=time.monotonic()
    with DirectWeights(shard) as weights:
        model,n=ck.load_model(snap,weights,'cuda');assert n==176
        source=model.model.layers[17].self_attn.q_proj.linear;target=model.model.layers[17];weight=source.weight.detach().float().cpu().numpy();bias=np.zeros(weight.shape[0],np.float32) if source.bias is None else source.bias.detach().float().cpu().numpy();bank,digest=factor_bank(weight,v,u,bias)
        identity=dict(frozen['identity']);identity['adapter_source_sha256']=sha(Path(__file__))
        if digest!=identity['factor_digest']:raise ValueError('factor geometry mismatch')
        class NativeHead(torch.nn.Module):
            def __init__(self):super().__init__();self.norm=model.model.norm;self.unembed=model.lm_head;self.cap=model.logit_softcap
            def forward(self,h):return self.cap(self.unembed(self.norm(h)).float())[:,:200058]
        head=NativeHead().eval();loaded=load_suite(RUN/'frozen',head,frozen['identity']);allrows=[];alldata=[];reports=[];cursor=[None];logs=[];nforwards=[0]
        def forward():
            nforwards[0]+=1;beat('forward_start',case_id=cursor[0]['case_id'],call=nforwards[0]);ids=torch.tensor([cursor[0]['token_ids']],device='cuda');hidden=model.model(ids,attention_mask=torch.ones_like(ids),use_cache=False).last_hidden_state;z=model.logit_softcap(model.lm_head(hidden[:,-1]).float())[0,:200058];logs.append(z.detach().cpu().numpy().copy());beat('forward_complete',case_id=cursor[0]['case_id'],call=nforwards[0]);return z
        for case in cases:
            cursor[0]=case;logs.clear();r,tr=collect_panel(source,target,forward,position=case['read_position'],source_call=0,target_calls=[1,2],component=3,dose=8.,seed=111,bank=bank,tangent_fraction=.75,parity_atol=1e-5)
            names=['clean','sham','component_plus','component_small_plus','component_minus','component_small_minus','random_plus','random_small_plus','random_minus','random_small_minus']
            if len(logs)==10:
                for name,z in zip(names,logs):
                    if name in tr:tr[name]['logits']=z
            r.update(archive_raw(OUT/'raw',case['case_id']+'.npz',tr));meta={k:case[k] for k in ('case_id','root_id','split','prompt_sha256','token_ids_sha256')};meta.update(component=3,dose=8.);r.update(meta);reports.append(r);dump(OUT/'panel-ledger.json',reports)
            if not r['eligible']:raise ValueError('held-out panel failed admission')
            rr,dd=rows_from_panel(r,tr,meta);allrows.extend(rr);alldata.extend(dd);beat('panel_saved',case_id=case['case_id'])
        save_bank(OUT/'bank',identity,allrows,alldata,reports);em,ea,E,audit=centered_effect_bank(OUT/'bank/manifest.json',frozen['monitor_ids']);den=float(root_average(np.mean(E*E,axis=-1),em['rows']))
        if den<=1e-16:raise ValueError('unresolved held-out effects')
        scores={}
        for key,receipt in frozen['fits'].items():
            beat('effect_score_start',key=key);lens=reload_lens(RUN/'frozen',loaded,key,device='cuda');pred=effects(lens,ea['clean'],ea['response'],receipt['causal_scale'],device='cuda',batch=4)
            p=OUT/(key+'-effects.npz');np.savez_compressed(p,predicted=pred);scores[key]={'relative_mse_by_visit':(root_average(np.mean((pred-E[:,None,:])**2,axis=-1),em['rows'])/den).tolist(),'predicted_sha256':sha(p)};dump(OUT/'scores-partial.json',scores);del lens
        dump(OUT/'results.json',{'scope':'four held-out effect roots; separate orchestration adapter hash','fit_sha256':sha(RUN/'frozen/fit.json'),'bank_manifest_sha256':sha(OUT/'bank/manifest.json'),'effect_audit':audit,'zero_effect_mse':den,'scores':scores,'seconds':time.monotonic()-started,'peak_cuda_allocated':torch.cuda.max_memory_allocated(),'peak_cuda_reserved':torch.cuda.max_memory_reserved()})
    beat('cleanup_complete')
if __name__=='__main__':
    try:main()
    except BaseException as e:OUT.mkdir(parents=True,exist_ok=True);dump(OUT/'failure.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
