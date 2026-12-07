"""SW-ROTATE-06: CPU tied-recurrent vs untied feedforward student."""
import itertools as it
import random, math, json, hashlib, base64, zlib, sys
from pathlib import Path
import torch
from torch import nn

OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'results'); OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
P=list(it.permutations(range(4)))
roster=list(range(576)); random.Random(60601).shuffle(roster)
assert len(set(roster[:512]))==512

def family(i):
    r=random.Random(60602+i); a,b=P[i//24],P[i%24]; route=[b[a[c]] for c in range(4)]
    d=r.randint(1,3); cd=[0,r.randint(1,2)]; cq=[r.choice([10,13]),r.choice([13,16])]
    q=[]; debt=[]
    for _ in range(4):
        v=r.randint(11,14); q.extend([v,r.randint(max(v,13),15)]); debt.extend([0,r.randint(1,2)])
    elig=[z<d for z in debt]; ci=max((j for j in range(2) if cd[j]<d),key=lambda j:(cq[j],-j)); cqual=cq[ci]
    score=[[((cqual if route[y]==j//2 else (16-cqual)//3)*(q[j]-8)) if elig[j] else -1 for j in range(8)] for y in range(4)]
    labels=[max(range(8),key=lambda j:s[j]) for s in score]
    g=[max(q[j]-8 for j in range(2*k,2*k+2) if elig[j]) for k in range(4)]
    fixed=512+16*sum(sorted(g,reverse=True)[:2]); teacher=512+sum(max(s) for s in score)
    return dict(id=i,a=a,b=b,route=route,deadline=d,context_debt=cd,context_quality=cq,context_choice=ci,cqual=cqual,quality=q,debt=debt,eligible=elig,score=score,labels=labels,fixed=fixed,teacher=teacher,full=max(fixed,teacher))

def inputs(f,y):
    one=lambda x:[float(x==j) for j in range(4)]
    return [v for p in [f['a'],f['b']] for x in p for v in one(x)]+one(y)+[f['cqual']/16]+[x/16 for x in f['quality']]+[x/3 for x in f['debt']]+list(map(float,f['eligible']))+[f['deadline']/3]

def explicit(f,y,j):
    # Exact mass over context, four target bits, noisy context and bit reports;
    # unknown target tie averaged over both bit predictions. Return 1024-scaled
    # contribution to unconditional reward for this first-report branch.
    n=0
    for c,h in it.product(range(4),range(16)):
        a=f['cqual'] if c==y else (16-f['cqual'])//3
        for z in range(2):
            b=f['quality'][j] if z==((h>>(j//2))&1) else 16-f['quality'][j]
            correct2=2*int(z==((h>>f['route'][c])&1)) if j//2==f['route'][c] else 1
            n+=a*b*correct2
    assert n%32==0
    return n//32

families=[family(i) for i in roster[:512]]
checks=0
for f in families[:8]:
    for y,j in it.product(range(4),range(8)):
        if f['eligible'][j]:
            assert explicit(f,y,j)==128+f['score'][y][j]; checks+=1
    # Binary-symmetric observations, repeated-query MAP confidence averaged over labels.
    for j,k in it.product(range(8),repeat=2):
        if not(f['eligible'][j] and f['eligible'][k]):continue
        if j//2==k//2:
            gains=0
            for z,w in it.product(range(2),repeat=2):
                masses=[(f['quality'][j] if z==b else 16-f['quality'][j])*(f['quality'][k] if w==b else 16-f['quality'][k]) for b in range(2)]
                gains+=max(masses)
            assert gains==32*max(f['quality'][j],f['quality'][k])
            fixed=512+16*(max(f['quality'][j],f['quality'][k])-8)
        else:fixed=512+16*(f['quality'][j]+f['quality'][k]-16)
        assert fixed<=f['fixed'];checks+=1

splits={'train':families[:384],'dev':families[384:448],'calibration':families[448:512]}
for split,fs in splits.items():
    with (OUT/f'{split}_teacher.jsonl').open('w') as o:
        for f in fs:
            for y in range(4):o.write(json.dumps({'family':f,'report':y,'x':inputs(f,y),'label':f['labels'][y],'values':f['score'][y]},separators=(',',':'))+'\n')

def tensors(fs):
    return (torch.tensor([inputs(f,y) for f in fs for y in range(4)],dtype=torch.float32),torch.tensor([f['eligible'] for f in fs for _ in range(4)],dtype=torch.bool),torch.tensor([j for f in fs for j in f['labels']]))

X,M,Y=tensors(splits['train']); assert X.shape==(1536,62)

class Student(nn.Module):
    def __init__(self,tied):
        super().__init__();self.inp=nn.Linear(62,32);self.blocks=nn.ModuleList(nn.Linear(32,32) for _ in range(1 if tied else 3));self.head=nn.Linear(32,8)
    def forward(self,x,m):
        z=self.inp(x);h=z.tanh();out=[self.head(h).masked_fill(~m,-1e9)]
        for k in range(3):
            h=(z+self.blocks[k if len(self.blocks)>1 else 0](h)).tanh();out.append(self.head(h).masked_fill(~m,-1e9))
        return out

fit=[]; predictions={split:{} for split in ['dev','calibration']}
for seed in [6101,6102,6103]:
    gen=torch.Generator().manual_seed(seed+10000); batches=torch.randint(len(Y),(512,128),generator=gen)
    for name,tied in [('R',True),('FF',False)]:
        torch.manual_seed(seed);model=Student(tied);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
        for idx in batches:
            opt.zero_grad();logits=model(X[idx],M[idx]);loss=sum(nn.functional.cross_entropy(z,Y[idx]) for z in logits)/4;loss.backward();opt.step()
        with torch.no_grad():
            train=model(X,M);acc=[float((z.argmax(1)==Y).float().mean()) for z in train]; losses=[float(nn.functional.cross_entropy(z,Y)) for z in train]
            weight=hashlib.sha256();
            for n,v in model.state_dict().items():weight.update(n.encode());weight.update(v.detach().numpy().tobytes())
            fit.append(dict(seed=seed,model=name,parameters=sum(p.numel() for p in model.parameters()),train_acc=acc,train_loss=losses,weight_sha256=weight.hexdigest()))
            for split in predictions:
                x,m,y=tensors(splits[split]);zs=model(x,m);predictions[split][name+str(seed)]=[z.argmax(1).tolist() for z in zs]

def reward(f,js):
    assert all(f['eligible'][j] for j in js)
    return 512+sum(f['score'][y][j] for y,j in enumerate(js))

def rows(split):
    result=[]
    for i,f in enumerate(splits[split]):
        sel={k:[v[4*i:4*i+4] for v in vs] for k,vs in predictions[split].items()}
        rr={k:[reward(f,v) for v in vs] for k,vs in sel.items()}
        shuffled=reward(f,[f['labels'][(y+1)%4] for y in range(4)])
        entropy=reward(f,[max((j for j in range(8) if f['eligible'][j]),key=lambda j:f['quality'][j])]*4)
        random_eligible=512+sum(sum(v for v in s if v>=0)/sum(f['eligible']) for s in f['score'])
        result.append(dict(id=f['id'],actions=sel,rewards=rr,teacher=f['teacher'],full=f['full'],fixed=f['fixed'],shuffled=shuffled,entropy=entropy,random=random_eligible,labels=f['labels']))
    return result

dev,cal=rows('dev'),rows('calibration')
def v(r,m,d):return sum(r['rewards'][m+str(seed)][d-1] for seed in [6101,6102,6103])
def avg(x):return sum(x)/len(x)
contrasts={'R4-FF4':lambda r:v(r,'R',4)-v(r,'FF',4),'R4-R1':lambda r:v(r,'R',4)-v(r,'R',1),'R4-R2':lambda r:v(r,'R',4)-v(r,'R',2),'R4-R3':lambda r:v(r,'R',4)-v(r,'R',3),'FF4-FF1':lambda r:v(r,'FF',4)-v(r,'FF',1),'R4-fixed':lambda r:v(r,'R',4)-3*r['fixed'],'R4-shuffled':lambda r:v(r,'R',4)-3*r['shuffled'],'R4-entropy':lambda r:v(r,'R',4)-3*r['entropy']}
summary={m+str(d):{'reward':avg([v(r,m,d)/3072 for r in dev]),'accuracy':avg([sum(j==l for seed in [6101,6102,6103] for j,l in zip(r['actions'][m+str(seed)][d-1],r['labels']))/12 for r in dev])} for m in ['R','FF'] for d in range(1,5)}
for k in ['teacher','full','fixed','shuffled','entropy','random']:summary[k]={'reward':avg([r[k]/1024 for r in dev])}
effects={}
for k,fn in contrasts.items():
    ds=[fn(r) for r in dev];effects[k]=dict(mean=avg(ds)/3072,win=sum(x>0 for x in ds),tie=sum(x==0 for x in ds),loss=sum(x<0 for x in ds))
def shams(r):return [(r['rewards']['R6102'][3]-r['rewards']['R6101'][3])*3,(r['rewards']['R6103'][3]-r['rewards']['R6101'][3])*3]
external=max(abs(x) for r in cal for x in shams(r))
pilot=dict(schema_version=1,experiment_id='SW-ROTATE-06',independent_unit='held-out permutation-pair family; shared fitted models, independence unaudited',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='1/3072',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,external_sham_floor=f'{external}/3072',external_sham_source='64 disjoint calibration permutation pairs; worst absolute R4 fit-seed swap; independence unaudited',pilot=[dict(unit_id=str(r['id']),paired_effect=f'{contrasts["R4-FF4"](r)}/3072',sham_effects=[f'{s}/3072' for s in shams(r)]) for r in dev])
meta=dict(torch=torch.__version__,python=sys.version.split()[0],checks=checks,train_families=384,dev_families=64,cal_families=64,train_histories=len(Y),dev_context_first_global_opt=sum(f['teacher']>=f['fixed'] for f in splits['dev']),fit=fit,summary=summary,effects=effects,external_sham=external/3072,forward_macs=[62*32+32*8+(d-1)*(32*32+32*8) for d in range(1,5)])
# Compact lossless receipt; regenerate teacher histories with locked source.
for name,obj in [('summary',meta),('pilot',pilot),('rows',{'dev':dev,'calibration':cal})]:
    (OUT/f'{name}.json').write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
print(json.dumps(meta,indent=2,sort_keys=True))
