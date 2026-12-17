"""Fresh deterministic exact-oracle development cases for TRN-08."""
import hashlib,itertools,json,random
import numpy as np
from gym.oracle import World,posterior_oracle


def make_cases(tokenizer):
    rng=random.Random(202612061); cases=[]; seen=set(); names='ABCDEF'
    # Disjoint task root permutations, rather than copies of a prompt.
    graphs=list(itertools.permutations(names,4)); rng.shuffle(graphs); unique={}; [unique.setdefault(g[:3],g) for g in graphs]; graphiter=iter(unique.values())
    for split,count in [('train',8),('lens_train',32),('evaluation',8),('effect_evaluation',8)]:
        for index in range(count):
            family=index%4; root=f'trn08-{split}-{index:03d}'
            a,b,c,d=next(graphiter)
            if family==0:
                prompt=f'Follow the arrows exactly: {a} points to {b}; {b} points to {c}; {c} points to {d}. Starting at {a}, the destination after three arrows is'
                intermediate=' '+c; final=d; grammar='pointer_three_hop'; proof={'start':a,'edges':[[a,b],[b,c],[c,d]],'second_hop':c,'third_hop':d}
                assert dict(proof['edges'])[dict(proof['edges'])[a]]==c and c!=d
            elif family==1:
                # Exact Boolean propagation: first intermediate is A, final C.
                observed=(index//4)%2; ab=(index//8)%2; bc=(index//16)%2
                world=World(root_id=root,split='train',parity_ab=ab,parity_bc=bc,hidden=(observed^ab,observed,observed^bc))
                oracle=posterior_oracle(world,3); state=world.hidden[0]; final=world.hidden[2]
                prompt=f'Switch audit {a}{b}{c}: {a} and {b} are {"different" if ab else "the same"}; {b} and {c} are {"different" if bc else "the same"}. {b} is {"ON" if observed else "OFF"}. The state of {c} is'
                intermediate=' ON' if state else ' OFF'; grammar='boolean_relay'; proof={'compatible':oracle['support'],'middle_state':state,'final_state':final}
                assert len(oracle['support'])==1
            elif family==2:
                x=1+((index//4)%4); y=1+((index//16)%4); z=x+y
                prompt=f'For calculation {a}{b}{c}, first add {x} and {y}, then double the result. The final result is'
                intermediate=str(z); final=2*z; grammar='arithmetic_add_double'; proof={'first_addends':[x,y],'intermediate':z,'final':final}
                assert z==x+y and final==2*z and final!=z
            else:
                # Relational chain with answer after three links and second-link label.
                prompt=f'In the lineage, {a} is parent of {b}; {b} is parent of {c}; {c} is parent of {d}. The great-grandchild of {a} is'
                intermediate=' '+c; final=d; grammar='relational_lineage'; proof={'parent_chain':[a,b,c,d],'grandchild':c,'great_grandchild':d}
                assert c!=d
            ids=tokenizer.encode(prompt).ids; label=tokenizer.encode(intermediate,add_special_tokens=False).ids
            if len(label)!=1:raise ValueError(f'not a single vocabulary token: {intermediate!r}')
            h=hashlib.sha256(prompt.encode()).hexdigest(); th=hashlib.sha256(np.asarray(ids,dtype=np.int64).tobytes()).hexdigest()
            if h in seen:raise ValueError('duplicate prompt')
            seen.add(h);cases.append({'case_id':root,'root_id':root,'split':split,'family':grammar,'prompt':prompt,'prompt_sha256':h,'token_ids':ids,'token_ids_sha256':th,'read_position':len(ids)-1,'label_text':intermediate,'label_id':label[0],'final':final,'oracle':proof})
    return cases


