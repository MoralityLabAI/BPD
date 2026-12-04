"""Post-exposure structural capacity audit; no training or confirmation."""
import json
import math
import torch
from experiment import Student, ARMS, evaluate
from gym import N, sample, score, gold


def main():
    torch.set_num_threads(1)
    model=Student(torch.Generator().manual_seed(1))
    # V stores canonical node embeddings, Q scales matching, C reads node index.
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        for i in range(N):
            model.v[:,i,i]=1.; model.q[:,i,i]=16.; model.c[:,i,i]=1.
    # If correct state mass >= .99, gap >= 16*.98; softmax preserves .99.
    next_mass=1/(1+(N-1)*math.exp(-16*.98))
    assert next_mass>=.99
    results={}
    for split in ('dev','depth_dev'):
        cases=sample(202612050799,split,256)
        r=evaluate(model,cases)['endpoint']; exact=score(cases,{c['id']:gold(c) for c in cases})
        assert r==exact
        results[split]=r
    out=dict(evidence='analytic structural initialization, not learned',inductive_lower_bound=.99,next_mass=next_mass,results=results)
    print(json.dumps(out,indent=2))
    with open('structural.json','w') as f: json.dump(out,f,indent=2)

if __name__=='__main__': main()
