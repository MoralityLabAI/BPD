"""Independent CV-08 receipt replay. Does not run TRM or reproduce tensor bytes."""
import argparse, hashlib, itertools, json, zipfile
from fractions import Fraction as F
from pathlib import Path

BITS=tuple(''.join(map(str,b)) for b in itertools.product((0,1),repeat=3))
NAMES=('H','L','X')
SHA='932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3'
PRIORS=('1fb6c504712b9b59f7ec4821fc909228450ed0fc660f5c54a5e38c201b5d6a96','072f54db6ffb82acc16d4f4d5b866944477172f3ce533e4776b463e3ae03bd6b')
DIGITS=set('123456789')
UNITS=[[9*r+c for c in range(9)] for r in range(9)]+[[9*r+c for r in range(9)] for c in range(9)]+[[9*(br+r)+bc+c for r in range(3) for c in range(3)] for br in (0,3,6) for bc in (0,3,6)]
PEERS=[set(j for u in UNITS if i in u for j in u if j!=i) for i in range(81)]

def need(ok,why):
    if not ok: raise ValueError(why)

def read_zip(path,name):
    with zipfile.ZipFile(path) as z: b=z.read(name)
    return json.loads(b),hashlib.sha256(b).hexdigest()

def solutions(q):
    board=list(q); n=0
    def visit():
        nonlocal n
        best=None; opts=None
        for i,ch in enumerate(board):
            if ch!='.': continue
            ds=DIGITS-{board[j] for j in PEERS[i]}
            if not ds: return
            if opts is None or len(ds)<len(opts): best=i; opts=ds
            if len(ds)==1: break
        if best is None: n+=1; return
        for d in sorted(opts):
            board[best]=d; visit(); board[best]='.'
            if n>=2: return
    visit(); return n

def audit(path,prior06,prior07):
    d,dsha=read_zip(path,'factorial_receipt.json')
    excluded=set()
    for p,name,expected in zip((prior06,prior07),('native_receipt.json','oracle_receipt.json'),PRIORS):
        prior,h=read_zip(p,name); need(h==expected,'prior hash')
        excluded.update(r[key] for r in prior['roster'].values() for key in ('question','corrupt'))
    need(d['checkpoint_sha256']==SHA and tuple(d['prior_sha256'])==PRIORS and d['seed']==2026120708,'receipt identity')
    rows=d['rows']; roster=d['roster']; need(len(rows)==len(roster)==24 and {r['root'] for r in rows}==set(roster),'roster count')
    values={b:[] for b in BITS}; exact={b:0 for b in BITS}; target={b:0 for b in BITS}; new=set()
    for r in rows:
        p=roster[r['root']]; q,cor,ans=p['question'],p['corrupt'],p['answer']; cell=r['cell']
        need(all(len(x)==81 for x in (q,cor,ans)) and all(set(ans[i] for i in u)==DIGITS for u in UNITS),'invalid solution')
        need(q.count('.')==49 and cor.count('.')==52 and q[cell]=='.','clue count/site')
        need(all(a=='.' or a==b for a,b in zip(q,ans)) and all(a=='.' or a==b for a,b in zip(cor,q)),'clue/answer relation')
        need(not ({q,cor}&(excluded|new)),'exact roster overlap'); new.update((q,cor))
        need(solutions(q)==solutions(cor)==1,'uniqueness')
        need(set(r['arms'])==set(BITS),'factorial completeness')
        for b in BITS:
            arm=r['arms'][b]; pred=arm['prediction']; need(len(pred)==81 and set(pred)<=DIGITS,'prediction shape')
            v=F(sum(p==a for p,a,ch in zip(pred,ans,q) if ch=='.'),49); w=int(pred==ans); t=int(pred[cell]==ans[cell])
            need(abs(float(v)-arm['blank_accuracy'])<1e-6 and w==arm['whole_exact'] and t==arm['target_correct'],'metric replay')
            values[b].append(v); exact[b]+=w; target[b]+=t
            for i,name in enumerate(NAMES):
                rec=arm['source_receipt'][name]; src='clean' if b[i]=='1' else 'corrupt'
                need(rec['source']==src and rec['exact_delivery'] and rec['selected_sha256']==rec['expected_sha256']==r['prefix_sha256'][src][i],'source delivery')
                need(rec['edit_l2']==(rec['full_clean_difference_l2'] if b[i]=='1' else 0.),'edit norm')
            if b in ('000','111'): need(arm['native_endpoint_max_error']==0.,'endpoint parity')
    means={b:sum(values[b],F(0))/24 for b in BITS}; effects={}
    for size in (1,2,3):
        for subset in itertools.combinations(range(3),size):
            key=''.join(NAMES[i] for i in subset)
            effects[key]=sum((means[b]*(-1)**sum(b[i]=='0' for i in subset) for b in BITS),F(0))/4
    for b in BITS:
        s=d['summary']['arms'][b]
        need(abs(float(means[b])-s['blank_accuracy'])<1e-6 and exact[b]==s['whole_exact'] and target[b]==s['target_correct'],'summary replay')
        need(abs(float(means[b]-means['000'])-s['gain_vs_000']['mean'])<1e-6,'gain replay')
    for k,v in effects.items(): need(abs(float(v)-d['summary']['factorial_effects'][k]['mean'])<1e-6,'factorial replay')
    eligible=[b for b in ('100','010','110') if means[b]-means['000']>=F(1,50)]
    fail=24-exact['000']; degrade=sum(a>b for a,b in zip(values['111'],values['000'])); gate=d['summary']['gate']
    need(gate['failures']==fail and gate['clean_better_roots']==degrade and gate['eligible_state_arms']==eligible,'gate replay')
    verdict='STATE_REPAIR_DEVELOPMENT_CANDIDATE' if fail>=6 and degrade>=3 and eligible else 'REDESIGN_OR_PILOT_ONLY'
    need(gate['verdict']==verdict,'verdict')
    return {'receipt_sha256':dsha,'roots':24,'arms':192,'endpoint_parity_checks':48,'tensor_selection_checks':576,'unique_puzzle_checks':48,'exact_overlap_checks':'pass','exact_mean_blank_accuracy':{b:str(v) for b,v in means.items()},'exact_factorial_effects':{k:str(v) for k,v in effects.items()},'whole_exact':exact,'target_correct':target,'gate':gate}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('archive',type=Path); p.add_argument('prior06',type=Path); p.add_argument('prior07',type=Path); a=p.parse_args(); print(json.dumps(audit(a.archive,a.prior06,a.prior07),indent=2,sort_keys=True))
