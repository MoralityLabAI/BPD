"""Replay the frozen adapter plan and BF16 admission failures; no model call."""
import argparse, gzip, hashlib, json
from pathlib import Path
import torch
import adapter


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_text())


def audit(root):
    manifest=load(root/'manifest.json')['files']
    for name,entry in manifest.items():
        b=(root/name).read_bytes()
        if len(b)!=entry['bytes'] or hashlib.sha256(b).hexdigest()!=entry['sha256']:
            raise ValueError('manifest mismatch: '+name)
    d=root/'development';cap=load(d/'capture.json.gz');p=load(d/'plan.json.gz')
    if adapter.plan(cap,k=1,relative_dose=.02)!=p:raise ValueError('adapter plan replay mismatch')
    failures=load(d/'failures.json.gz');out=load(d/'outcomes.json.gz')
    if len(failures)!=48 or out['rows']:raise ValueError('unexpected failure or outcome count')
    byroot={x['flow']['writer_site']['root_id']:x for x in cap['cases']}
    lookup={(f['root'],f['request']['component'],f['request']['kind'],f['request']['sign']):f for f in failures}
    if len(lookup)!=48:raise ValueError('duplicate failure')
    ratios=[]
    for site in p['sites']:
        base=byroot[site['root']]['flow']['block3']
        b=torch.tensor(base,dtype=torch.bfloat16)
        for q in site['requests']:
            key=(site['root'],q['component'],q['kind'],q['sign']);f=lookup[key]
            delta=torch.tensor(q['delta'],dtype=torch.float64)
            delivered=(b.float().double()+delta).bfloat16().float()-b.float()
            err=torch.linalg.vector_norm(delivered.double()-delta).item();norm=torch.linalg.vector_norm(delta).item()
            if delivered.tolist()!=f['delivered_delta'] or abs(err-f['error_l2'])>1e-12 or err<=.01*norm:
                raise ValueError('cast failure replay mismatch')
            ratios.append(err/norm)
        zero=load(d/'zero'/(site['root']+'.json.gz'))
        if zero['max_abs']!=0 or len(zero['receipt']['readers'])!=24:
            raise ValueError('zero-hook receipt mismatch')
    try:adapter.evaluate(p,out)
    except ValueError as e:
        if str(e)!='incomplete or extra outcomes':raise
    else:raise ValueError('incomplete outcomes incorrectly admitted')
    return {'status':'PASS','manifest_files':len(manifest),'capture_cases':len(cap['cases']),
            'development_roots':len(p['sites']),'replayed_failed_requests':len(ratios),
            'minimum_relative_error':min(ratios),'maximum_relative_error':max(ratios),
            'zero_hook_roots':4,'incomplete_outcomes_rejected':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('evidence',type=Path)
    args=parser.parse_args();print(json.dumps(audit(args.evidence),indent=2))
