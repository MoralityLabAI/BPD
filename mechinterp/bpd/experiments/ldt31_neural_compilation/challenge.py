"""Post-identification challenge tests for the deliberately invalid Hamming-ball contract."""
import json,time
from pathlib import Path
import numpy as np
from membership import candidates,pool,acquisition,snap_at,outputs
from experiment import exact_words,sha
HERE=Path(__file__).resolve().parent

def main():
    r=json.loads((HERE/'receipt.json').read_text());m=json.loads((HERE/'membership_receipt.json').read_text());rows=[];checks=0
    for a in [x for x in r['rows'] if x['arm']=='none']:
        seed=a['seed'];p=a['proposals'][1];T=candidates(p['T'],1);Y=np.asarray(p['Y']);start=p['start'];ws,yp=pool(T,Y,start)
        for z in [x for x in m['outside_family'] if x['seed']==seed]:
            truth=np.array(z['truth']);snap,rec=acquisition(T,Y,start,ws,yp,truth,'balanced',336900+z['case']);H=snap_at(snap,32);assert len(H)==z['remaining'] and len(H)>0
            rng=np.random.default_rng(339000+seed*100+z['case']);x=rng.integers(0,8,(128,40),dtype=np.int64);gold=exact_words(truth,Y,start,x);v=outputs(T[H],Y,start,x);ok=(v==gold[None,:]).any(0)
            # A challenge detects invalidity if no surviving candidate could have
            # generated the full challenge transcript; never issue new certificate
            # from a candidate rejected by that transcript.
            matching=np.logical_and.accumulate(v==gold[None,:],axis=1).any(0);reject=np.flatnonzero(~matching);first=None if not len(reject) else int(reject[0]+1);checks+=v.size
            rows.append(dict(seed=seed,case=z['case'],first_rejection=first,wrong_prior_panel=z['wrong'],remaining_before=len(H)))
    summary={str(n):dict(rejected=sum(x['first_rejection'] is not None and x['first_rejection']<=n for x in rows),surviving=sum(x['first_rejection'] is None or x['first_rejection']>n for x in rows)) for n in (8,32,128)}
    out=dict(schema='ldt31-challenge/v1',source_sha256=sha(__file__),base_sha256=sha(HERE/'membership_receipt.json'),cases=len(rows),checks=checks,summary=summary,rows=rows,limits='deliberate two-cell violations of radius-one contract. 128 fresh random length-40 membership queries per case; prefix transcript checks. No global equivalence or probability bound from passing a finite challenge.')
    (HERE/'challenge_receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(summary,checks)
if __name__=='__main__':main()
