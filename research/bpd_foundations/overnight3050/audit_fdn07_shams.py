"""Replay historical FDN-07 clean and matched random-sham native states."""
import argparse,json,math,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM,roster,roll,head
from research.bpd_foundations.fdn05.behavior import WORDS,REV,future
from research.bpd_foundations.overnight3050.audit_fdn07_native import ROOT,PINNED,sha,norm,digest,write,rotate90

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for path,blob in PINNED.items():
        got=subprocess.check_output(['git','hash-object',str(ROOT/path)],text=True,cwd=ROOT).strip()
        if got!=blob:raise ValueError('native source mismatch: '+path)
    manifest_path=a.archive/'raw-manifest.json';manifest=json.loads(manifest_path.read_text())
    inventory={x['path']:x for x in manifest['files']}
    def verify(name):
        path=a.archive/name;entry=inventory[name]
        if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:raise ValueError('archive hash mismatch: '+name)
        return path
    receipt_path=verify('fdn07/receipt.json');old=json.loads(receipt_path.read_text())
    if old['scope']!='fresh development only' or old['budgets']!=[128,32,32] or [x['seed'] for x in old['roots']]!=list(range(1261201,1261213)):
        raise ValueError('unexpected historical roster or budget')
    a.out.mkdir(parents=True,exist_ok=False);records=[];start=time.monotonic()
    try:
        for previous in old['roots']:
            seed=previous['seed'];path=verify('fdn07/raw-%d.npz'%seed)
            if sha(path)!=old['raw_sha256'][path.name]:raise ValueError('historical receipt hash mismatch')
            with np.load(path,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
            torch.manual_seed(seed);tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
            if tokens.tolist()!=previous['tokens'] or not np.array_equal(tokens.numpy(),data['tokens']):raise ValueError('symbol mismatch')
            m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
            opt=torch.optim.AdamW(m.parameters(),lr=.004)
            for _ in range(128):
                loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
            m.eval().requires_grad_(False);teacher_digest=digest(m)
            if teacher_digest!=previous['weight_sha256']:raise ValueError('teacher digest mismatch: '+str(seed))
            with torch.no_grad():
                h0,l0,state=roll(m,roster(3),tokens)[-1]
                if not np.array_equal(state.numpy(),data['state']):raise ValueError('state roster mismatch')
                h=h0.double();l=l0.double();_,sing,basis=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False)
                basis=basis[sing>sing[0]*1e-8];project=lambda x:x-(x@basis.T)@basis
                hidden_null=project(h);gen=torch.Generator().manual_seed(seed+60000)
                permutation=torch.randperm(len(data['train_state']),generator=gen)
                if not np.array_equal(permutation.numpy(),data['shuffle']):raise ValueError('sham RNG prefix mismatch')
                scores={};physical={};errors={};mismatches={}
                for arm in ('clean','sham0','sham1','sham2','sham3'):
                    if arm=='clean':new_h,new_l=h0,l0
                    else:
                        direction=torch.randn((len(h),2,*h.shape[1:]),dtype=h.dtype,generator=gen)
                        new_h=(h-hidden_null+rotate90(hidden_null,project(direction[:,0]))).float()
                        new_l=rotate90(l,direction[:,1]).float()
                    checks={'head':float((head(m,new_h)-head(m,h0)).abs().max()),
                            'h_radius':float((norm(new_h)-norm(h0)).abs().max()),
                            'l_radius':float((norm(new_l)-norm(l0)).abs().max())}
                    if arm!='clean':
                        checks.update(h_chord=float((norm(new_h-h0)-math.sqrt(2)*norm(hidden_null)).abs().max()),
                                      l_chord=float((norm(new_l-l0)-math.sqrt(2)*norm(l)).abs().max()))
                    logits=future(m,new_h,new_l,tokens,WORDS);saved=torch.tensor(data[arm+'_logits'])
                    if logits.shape!=saved.shape or not torch.isfinite(logits).all():raise ValueError('invalid replay logits')
                    errors[arm]=float((logits-saved).abs().max());mismatches[arm]=int((logits.argmax(-1)!=saved.argmax(-1)).sum())
                    physical[arm]=checks
                    if max(checks.values())>1e-4 or errors[arm]>1e-4 or mismatches[arm]:
                        raise ValueError('replay discrepancy seed=%d arm=%s logit=%g mismatch=%d physical=%s'%(seed,arm,errors[arm],mismatches[arm],checks))
                    hit=logits.argmax(-1)==torch.tensor(data['counterfactual']);scores[arm]=int(hit[:,REV].all(1).sum())
                    if scores[arm]!=previous['arms'][arm]['rev_all']:raise ValueError('historical score mismatch')
                shams=[(scores['sham%d'%j]-scores['clean'])/128 for j in range(4)]
                shams += [(scores['sham%d'%j]-scores['sham%d'%(j+1)])/128 for j in (0,2)]
                if shams!=previous['shams']:raise ValueError('historical sham contrast mismatch')
                records.append({'seed':seed,'teacher_sha256':teacher_digest,'raw_sha256':sha(path),'scores':scores,
                                'sham_contrasts':shams,'maximum_absolute_logit_error':errors,
                                'prediction_mismatches':mismatches,'physical_error':physical})
                write(a.out/'partial.json',{'status':'in_progress','roots':records})
                print(json.dumps({'seed':seed,'completed_roots':len(records),'max_logit_error':max(errors.values())}),flush=True)
        totals={arm:sum(r['scores'][arm] for r in records) for arm in ('clean','sham0','sham1','sham2','sham3')}
        result={'status':'PASS','scope':'same-host native replay of historical clean and random shams; no new roots',
                'roots':records,'totals':totals,'input_receipt_sha256':sha(receipt_path),
                'input_manifest_sha256':sha(manifest_path),'source_sha256':sha(Path(__file__)),
                'edit_helper_sha256':sha(ROOT/'research/bpd_foundations/overnight3050/audit_fdn07_native.py'),
                'native_source_git_blobs':PINNED,'torch':str(torch.__version__),'numpy':np.__version__,
                'wall_seconds':time.monotonic()-start}
        write(a.out/'report.json',result)
    except Exception as exc:
        write(a.out/'failure.json',{'error':repr(exc),'completed_roots':len(records),'wall_seconds':time.monotonic()-start})
        raise
if __name__=='__main__':main()
