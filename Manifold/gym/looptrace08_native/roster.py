"""LT-08: lock a small independent-generator development roster before model execution."""
import argparse,hashlib,json,random
from pathlib import Path
from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution,delete_clues,count_solutions
from mechinterp.dark_fiber_gyms.loopscope04_trm import are_sudoku_isomorphic
from Manifold.gym.looptrace07_native.fit_sudoku import validate

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'looptrace07_native'
REG=ROOT/'REGISTRATION.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def qhash(q): return hashlib.sha256(q.encode()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists(): raise FileExistsError('retain existing roster; no regeneration')
    reg=json.loads(REG.read_text());old=[]
    for cohort,start in [('j',761101),('k',761201),('l',761301)]:
        folder=OLD/(f'lt07{cohort}_monitor' if cohort=='l' else f'lt07{cohort}_development')
        for seed in range(start,start+(16 if cohort=='l' else 8)):
            r=json.loads((folder/str(seed)/'receipt.json').read_text())
            assert qhash(r['question'])==r['root_sha256']
            old.append(r['question'])
    rows=[];accepted=[]
    for seed in reg['development_seeds']:
        rng=random.Random(seed);answer=generate_diverse_solution(rng)
        question=delete_clues(answer,reg['clues'],rng)
        r={'seed':seed,'status':'GENERATION_FAILED'}
        if question is not None:
            validate(question,answer)
            assert count_solutions(question)==1
            collision=any(are_sudoku_isomorphic(question,q) for q in old+accepted)
            r.update(question=question,answer=answer,root_sha256=qhash(question),
                     status='ISOMORPHIC_COLLISION' if collision else 'REGISTERED')
            if not collision: accepted.append(question)
        rows.append(r)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'scope':'development only; no model-based selection',
      'registration_sha256':sha(REG),'old_exposed_roots_checked':len(old),
      'limitations':'Only J/K/L exposed roots and new roster screened; checkpoint training data and protected split overlap unverified.',
      'rows':rows},indent=2)+'\n')
    print(json.dumps({'registered':len(accepted),'planned':len(rows),'roster_sha256':sha(a.out)}))
    if len(accepted)!=len(rows): raise SystemExit(2)
if __name__=='__main__':main()
