"""Fresh pilot: filter mixed gates out of train/dev/depth, assert grammar separation."""
import argparse, hashlib, json, sys
from pathlib import Path
import experiment as e


def mixed(w):
    ops=w['ops'][:w['g']]
    return min(ops)<2 and max(ops)>=2


def pick(start,n,split):
    chosen=[];rejected=[];r=start
    while len(chosen)<n:
        w=e.world(r,split)
        if mixed(w)==(split=='grammar'):chosen.append(r)
        else:rejected.append(r)
        r+=1
    return chosen,rejected


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=12);p.add_argument('--seeds',type=int,nargs='+',default=[71,72]);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ranges={'train':(21001,128),'dev':(22001,32),'depth':(23001,64),'grammar':(24001,64)}
    pick_data={s:pick(*v,s) for s,v in ranges.items()};e.SPLITS={s:v[0] for s,v in pick_data.items()}
    assert all(mixed(e.world(r,s))==(s=='grammar') for s,roots in e.SPLITS.items() for r in roots)
    ids=[r for roots in e.SPLITS.values() for r in roots];assert len(ids)==len(set(ids))
    (a.out/'split_audit.json').write_text(json.dumps({'chosen':e.SPLITS,'rejected':{s:v[1] for s,v in pick_data.items()},'strict':True,'wrapper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
    sys.argv=['experiment.py','--epochs',str(a.epochs),'--seeds',*map(str,a.seeds),'--out',str(a.out)];e.main()
    import planner
    sys.argv=['planner.py','--run',str(a.out)];planner.main()

if __name__=='__main__':main()
