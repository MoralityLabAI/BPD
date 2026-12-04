"""Export isolated model requests and join their predictions for the gym scorer."""
import argparse
import json
from pathlib import Path
from gym import score


def requests(cases):
    for c in cases:
        for arm,field in (('base','graph'),('causal','causal'),('nuisance','nuisance'),('patch','graph')):
            r={'id':c['id']+':'+arm,'graph':c[field],'start':c['start'],
               'instruction':'Follow each permutation in order. Return zero-indexed final node as answer and visited nodes after each layer as trace.'}
            if arm=='patch':
                r.update(boundary=c['boundary'],donor=c['donor'],instruction='Follow each permutation in order, replacing the node after the specified boundary (1-indexed) with donor. Return final node as answer.')
            yield r


def join(cases, rows):
    by_id={r['id']:r for r in rows}
    expected={r['id'] for r in requests(cases)}
    if len(by_id)!=len(rows) or set(by_id)!=expected: raise ValueError('request ids do not match')
    out={}
    for c in cases:
        p=[by_id[c['id']+':'+a] for a in ('base','causal','nuisance','patch')]
        out[c['id']]={'answer':p[0]['answer'],'trace':p[0]['trace'],'causal_answer':p[1]['answer'],
                      'nuisance_answer':p[2]['answer'],'patched_answer':p[3]['answer']}
    return out


def main():
    a=argparse.ArgumentParser(description=__doc__); a.add_argument('mode',choices=('export','score'))
    a.add_argument('--cases',type=Path,required=True); a.add_argument('--jsonl',type=Path,required=True)
    args=a.parse_args(); cases=json.loads(args.cases.read_text())
    if args.mode=='export':
        args.jsonl.write_text(''.join(json.dumps(r)+'\n' for r in requests(cases)))
    else:
        rows=[json.loads(s) for s in args.jsonl.read_text().splitlines()]
        print(json.dumps(score(cases,join(cases,rows)),indent=2))


if __name__=='__main__': main()
