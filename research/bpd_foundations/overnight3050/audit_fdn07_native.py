"""Reconstruct the historical FDN-07 primary edits from SHA-locked policies."""
import argparse,hashlib,json,math,random,subprocess,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM,roster,roll,head
from research.bpd_foundations.fdn05.behavior import WORDS,REV,future

ROOT=Path(__file__).resolve().parents[3]
PINNED={'research/bpd_foundations/fdn03/causal.py':'877ec48ae8cddce0251ac60e90a3b13c3382916f',
        'research/bpd_foundations/fdn05/behavior.py':'0024528acf94f0e384c7ce057bd3535c0cfced38',
        'mechinterp/loopscope02/scripts/trm_sudoku.py':'bd77914c409e997bd343d47b1f6f0ba4d9915913'}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(x):return torch.linalg.vector_norm(x,dim=-1,keepdim=True)
def digest(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()
def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def rotate90(state,direction):
    radius=norm(state);unit=state/radius.clamp_min(1e-30)
    tangent=direction-torch.sum(direction*unit,dim=-1,keepdim=True)*unit
    tangent_norm=norm(tangent)
    if bool(((tangent_norm<1e-10)&(radius>1e-10)).any()):raise ValueError('degenerate audit direction')
    return torch.where(radius>1e-10,tangent*(radius/tangent_norm.clamp_min(1e-30)),state)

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
                basis=basis[sing>sing[0]*1e-8]
                project=lambda x:x-(x@basis.T)@basis
                hidden_null=project(h);scores={};hits={};physical={};logit_errors={};mismatches={}
                for arm in ('mean6','maximin6'):
                    policy=torch.tensor(data[arm+'_policy'],dtype=torch.float64)[1-state]
                    new_h=(h-hidden_null+rotate90(hidden_null,project(policy[:,0]))).float()
                    new_l=rotate90(l,policy[:,1]).float()
                    checks={'head':float((head(m,new_h)-head(m,h0)).abs().max()),
                            'h_radius':float((norm(new_h)-norm(h0)).abs().max()),
                            'l_radius':float((norm(new_l)-norm(l0)).abs().max()),
                            'h_chord':float((norm(new_h-h0)-math.sqrt(2)*norm(hidden_null)).abs().max()),
                            'l_chord':float((norm(new_l-l0)-math.sqrt(2)*norm(l)).abs().max())}
                    logits=future(m,new_h,new_l,tokens,WORDS);saved=torch.tensor(data[arm+'_logits'])
                    if logits.shape!=saved.shape or not torch.isfinite(logits).all():raise ValueError('invalid replay logits')
                    logit_errors[arm]=float((logits-saved).abs().max());mismatches[arm]=int((logits.argmax(-1)!=saved.argmax(-1)).sum())
                    physical[arm]=checks
                    if max(checks.values())>1e-4 or logit_errors[arm]>1e-4 or mismatches[arm]:
                        raise ValueError('replay discrepancy seed=%d arm=%s logit=%g mismatch=%d physical=%s'%(seed,arm,logit_errors[arm],mismatches[arm],checks))
                    target=torch.tensor(data['counterfactual']);hit=logits.argmax(-1)==target
                    hits[arm]=hit[:,REV].all(1);scores[arm]=int(hits[arm].sum())
                    if scores[arm]!=previous['arms'][arm]['rev_all']:raise ValueError('historical score mismatch')
                gains=int((hits['maximin6']&~hits['mean6']).sum());losses=int((~hits['maximin6']&hits['mean6']).sum())
                if gains!=previous['paired_gain'] or losses!=previous['paired_loss']:raise ValueError('paired-count mismatch')
                records.append({'seed':seed,'teacher_sha256':teacher_digest,'raw_sha256':sha(path),'scores':scores,
                                'paired_gains':gains,'paired_losses':losses,'maximum_absolute_logit_error':logit_errors,
                                'prediction_mismatches':mismatches,'physical_error':physical})
                write(a.out/'partial.json',{'status':'in_progress','roots':records})
                print(json.dumps({'seed':seed,'completed_roots':len(records),'max_logit_error':max(logit_errors.values())}),flush=True)
        totals={arm:sum(r['scores'][arm] for r in records) for arm in ('mean6','maximin6')}
        result={'status':'PASS','scope':'same-host native replay of historical primary arms; no new roots',
                'roots':records,'totals':totals,'paired_gains':sum(r['paired_gains'] for r in records),
                'paired_losses':sum(r['paired_losses'] for r in records),'input_receipt_sha256':sha(receipt_path),
                'input_manifest_sha256':sha(manifest_path),'source_sha256':sha(Path(__file__)),
                'native_source_git_blobs':PINNED,'torch':str(torch.__version__),'numpy':np.__version__,
                'wall_seconds':time.monotonic()-start}
        write(a.out/'report.json',result)
    except Exception as exc:
        write(a.out/'failure.json',{'error':repr(exc),'completed_roots':len(records),'wall_seconds':time.monotonic()-start})
        raise
if __name__=='__main__':main()
