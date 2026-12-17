"""LDT17 fixed-weight feedback intervention: recovery/corruption, norm-matched shams."""
import argparse, json, sys, time
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from experiment import Feedback, tests, labels, sha, chain_state

@torch.no_grad()
def edit(model,xx,table,start,arm,mode,shift):
    info={}
    def hook(mod,inp,d):
        norm=d.norm(dim=-1)
        if mode=='zero':v=torch.zeros_like(d)
        else:
            v=d.roll(shift,0)
            if mode=='norm_shuffle':
                vn=v.norm(dim=-1);v=torch.where((vn>1e-12).unsqueeze(-1),v*(norm/vn.clamp_min(1e-12)).unsqueeze(-1),d)
                assert torch.allclose(v.norm(dim=-1),norm,atol=2e-5,rtol=2e-5)
        info.update(original_norm=float(norm.mean()),edited_norm=float(v.norm(dim=-1).mean()),displacement=float((d-v).norm(dim=-1).mean()),max_norm_error=float((v.norm(dim=-1)-norm).abs().max()))
        return v
    handle=model.inject.register_forward_hook(hook) if mode!='clean' else None
    try: z,_,_,_=model(xx,arm,table,start)
    finally:
        if handle:handle.remove()
    return z[:,-1].numpy(),info

@torch.no_grad()
def audit(model,table,m,panels,arm):
    result={}
    for name,roots in panels.items():
        rows=[]
        for root,x in roots:
            _,y=labels(m,x);gold=y[:,-1]>0;xx=torch.from_numpy(x);clean,_=edit(model,xx,table,m.start,arm,'clean',0);correct=(clean>0)==gold
            entry={'root':root,'n':len(x),'clean_correct':int(correct.sum()),'edits':{}}
            for mode,shift in [('zero',1),('shuffle',1),('norm_shuffle',1),('norm_shuffle_7',7),('norm_shuffle_13',13)]:
                logit,info=edit(model,xx,table,m.start,arm,'norm_shuffle' if mode.startswith('norm_shuffle') else mode,shift);after=(logit>0)==gold
                recovered=int((~correct&after).sum());corrupted=int((correct&~after).sum());assert int(after.sum())==entry['clean_correct']+recovered-corrupted
                entry['edits'][mode]=dict(correct=int(after.sum()),recovered=recovered,corrupted=corrupted,flipped=int(((logit>0)!=(clean>0)).sum()),mean_abs_logit_change=float(np.mean(np.abs(logit-clean))),**info)
            # Exact direct decoder is a structural ceiling, not the trained transformer readout.
            entry['direct_state_correct']=int((np.array(m.Y)[chain_state(xx,table,m.start)[:,-1].numpy()]==gold).sum())
            rows.append(entry)
        n=sum(r['n'] for r in rows);summary={}
        for k in rows[0]['edits']:
            r=[x['edits'][k] for x in rows];summary[k]={z:sum(x[z] for x in r) for z in ('correct','recovered','corrupted','flipped')};summary[k].update({z:float(np.mean([x[z] for x in r])) for z in ('mean_abs_logit_change','original_norm','edited_norm','displacement')});summary[k]['max_norm_error']=max(x['max_norm_error'] for x in r)
        result[name]=dict(n=n,clean_correct=sum(r['clean_correct'] for r in rows),direct_state_correct=sum(r['direct_state_correct'] for r in rows),edits=summary,rows=rows)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.prior/'ldt15'));from neural import Net;from exact import Machine
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);panels,_=tests();r=json.loads((a.run/'receipt.json').read_text());rows=[]
    for row in r['rows']:
        seed=row['seed'];m=Machine(**row['machine']);base=torch.load(a.prior/f'ldt16/state/{seed}-state.pt',map_location='cpu',weights_only=True);arms={}
        for arm in ('learned','chain'):
            ck=torch.load(a.run/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True);model=Feedback(Net,base);model.load_state_dict(ck['model']);model.eval();arms[arm]=audit(model,ck['table'],m,panels,arm)
            for name,x in arms[arm].items():assert x['clean_correct']==sum(q['correct'] for q in row['arms'][arm]['eval'][name]['rows'])
            print(seed,arm,{k:{'clean':v['clean_correct'],'norm_shuffle':v['edits']['norm_shuffle']['correct'],'zero':v['edits']['zero']['correct'],'n':v['n']} for k,v in arms[arm].items()},flush=True)
        rows.append(dict(seed=seed,arms=arms))
    # Separate conservative chain-specific preflight; the norm-shuffle contrast is a causal channel edit on toy weights.
    inputs=[]
    for i in range(64):
        effects=[];shams=[]
        for r in rows:
            q=r['arms']['chain']['long']['rows'][i];n=q['n'];e=q['edits'];ss=[e[k]['correct'] for k in ('norm_shuffle','norm_shuffle_7','norm_shuffle_13')];effects.append(Fraction(q['clean_correct']-max(ss),n));shams.extend(Fraction(s-t,n) for j,s in enumerate(ss) for t in ss[:j])
        inputs.append(dict(unit_id=str(218000+i),paired_effect=str(sum(effects)/len(effects)),sham_effects=list(map(str,shams))))
    inp=dict(schema_version=1,experiment_id='LDT17-chain-feedback-edit-pilot',independent_unit='generated world root; model seeds shared across roots; independence not certified',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/32',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=inputs)
    (a.run/'edit_preflight_input.json').write_text(json.dumps(inp,indent=2)+'\n');(a.run/'edit_receipt.json').write_text(json.dumps(dict(source_sha256=sha(__file__),base_receipt_sha256=sha(a.run/'receipt.json'),rows=rows,limitations='post-pilot diagnostic on exposed roots; norm matched per position but not displacement matched between directions; shuffled across examples, not native BPD intervention; root unit repeated across seeds'),indent=2)+'\n')
if __name__=='__main__':main()
