"""Content-split finite BLC and CTC-inspired native TRM tasks."""
import hashlib,json
import numpy as np
import torch
from tournament.trm_ci.tasks import TaskBatch
NEW=("blc_permutation","ctc_absorb","ctc_periodic")
BUCKET={"train":set(range(6)),"discovery":{6,7},"eval":{8,9}}
def digest(v): return hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
def orbit(table,s):
    path=[];seen={}
    while s not in seen:
        seen[s]=len(path);path.append(s);s=int(table[s])
    return path,path[seen[s]:]
def generate(task,seed,n,split):
    rng=np.random.default_rng(seed)
    inputs=[];gold=[];ids=[];groups=[];details=[];used=set()
    for _ in range(500000):
        if len(inputs)==n: break
        if task=="blc_permutation":
            depth=int(rng.choice([1,2])) if split=="train" else int(rng.choice([2,4]))
            rows=np.stack([rng.permutation(4) if j<depth else np.arange(4) for j in range(4)])
            inv=np.argsort(rows,axis=-1)[::-1];group=min(digest(rows.tolist()),digest(inv.tolist()))
            direction=int(rng.integers(2))
            if direction: rows=inv
            start=int(rng.integers(4));ans=start;path=[ans]
            for row in rows: ans=int(row[ans]);path.append(ans)
            tokens=[start+2]+(rows.ravel()+2).tolist()+[1]
            info={"task_depth":depth,"indexed_inverse":bool(direction),"path":path}
        else:
            size=8;perm=rng.permutation(size)
            if task=="ctc_absorb":
                table=np.arange(size)
                for j in range(size-2): table[perm[j]]=rng.choice(perm[j+1:])
                start=int(rng.choice(perm[:-2]));path,cyc=orbit(table,start)
                assert len(cyc)==1
                ans=cyc[0]
            elif task=="ctc_periodic":
                split_at=int(rng.integers(1,size));table=np.arange(size)
                for cycle in (perm[:split_at],perm[split_at:]): table[cycle]=np.roll(cycle,-1)
                start=int(rng.integers(size));path,cyc=orbit(table,start);ans=len(cyc)-1
            else: raise ValueError(task)
            group=digest(table.tolist());tokens=[start+2]+(table+2).tolist()+[1]
            info={"path":path,"cycle":cyc,"cycle_length":len(cyc)}
        if int(group,16)%10 not in BUCKET[split]: continue
        cid=digest(tokens)
        if cid in used: continue
        used.add(cid);inputs.append(tokens);gold.append([ans]);ids.append(cid);groups.append(group);details.append(info)
    if len(inputs)!=n: raise RuntimeError("insufficient distinct inputs")
    return TaskBatch(torch.tensor(inputs,dtype=torch.long),torch.tensor(gold,dtype=torch.long),
        (len(inputs[0])-1,),torch.ones((n,1),dtype=torch.bool),tuple(ids),tuple(groups),"",split,
        {"task":task,"case_details":details})
def train(task,seed,updates=256,batch_size=16):
    from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
    torch.manual_seed(seed);pool=generate(task,seed+1,128,"train")
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,
                    puzzle_emb_len=1,seq_len=pool.inputs.shape[1]);m.tournament_task=""
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.01);rng=np.random.default_rng(seed+2)
    losses=[]
    for _ in range(updates):
        b=pool.select(rng.choice(len(pool),size=batch_size,replace=False).tolist())
        x=m.encode_inputs(b.inputs);h,l=m.init_states(len(b));loss=0
        for t in range(1,5):
            h,l=m.act_step(h,l,x)
            if t in (2,4):
                loss=loss+torch.nn.functional.cross_entropy(m.lm_head(h[:,[-1],:]).reshape(-1,11),b.gold.reshape(-1)+2)/2
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    return m.eval(),{"training_case_ids":list(pool.case_ids),"training_group_ids":list(pool.group_ids),
        "updates":updates,"training_examples":updates*batch_size,"outer_example_steps":updates*batch_size*4,
        "parameter_count":sum(p.numel() for p in m.parameters()),"first_loss":losses[0],"last_loss":losses[-1],"backward_calls":updates}
