"""Reconstruct the stopped-capture geometry directly from raw Dory states."""
import argparse,gzip,hashlib,json,math,statistics
from pathlib import Path
import numpy as np
import torch

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    report=json.loads(a.report.read_text());raw=a.capture/'root-1261901-raw.jsonl.gz'
    if sha(raw)!=report['input_sha256'][raw.name]:raise ValueError('raw response hash mismatch')
    for name in ('baseline.json','projections.npz'):
        if sha(a.capture/name)!=report['input_sha256'][name]:raise ValueError('input hash mismatch')
    with np.load(a.capture/'projections.npz',allow_pickle=False) as z:
        projection=torch.tensor(z['output'],dtype=torch.float32)
    base=json.loads((a.capture/'baseline.json').read_text())
    baseline=(projection@torch.tensor(base['states']['l_out-95'],dtype=torch.float32)).to(torch.float64)
    reconstructed={}
    with gzip.open(raw,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);identifier=row['request']['id'];response=row['response']
            group,seed,index,kind=identifier.split('-');index=int(index)
            if group!='fit' or int(seed)!=1261901 or kind not in ('true','wrong') or response['id']!=identifier:
                raise ValueError('unexpected raw response')
            if index>=13:continue
            if (index,kind) in reconstructed:raise ValueError('duplicate raw response')
            reconstructed[index,kind]=(projection@torch.tensor(response['states']['l_out-95'],dtype=torch.float32)).to(torch.float64)
    if len(reconstructed)!=26:raise ValueError('incomplete raw pairs')
    deviations=[];differences=[];maximum=0.0;checked=0;replayed=[]
    for i,row in enumerate(report['pairs']):
        if row['index']!=i:raise ValueError('pair order mismatch')
        true=reconstructed[i,'true'];wrong=reconstructed[i,'wrong']
        t=true-baseline;w=wrong-baseline;d=true-wrong
        tn=float(torch.linalg.vector_norm(t));wn=float(torch.linalg.vector_norm(w));distance=float(torch.linalg.vector_norm(d))
        cos=float(torch.dot(t,w)/(tn*wn)) if tn and wn else None
        replayed.append(dict(distance=distance,true_baseline_distance=tn,wrong_baseline_distance=wn,cosine=cos))
        for key,value in [('distance',distance),('true_baseline_distance',tn),('wrong_baseline_distance',wn),('cosine',cos)]:
            prior=row[key]
            if (value is None)!=(prior is None):raise ValueError('null mismatch')
            if value is not None:maximum=max(maximum,abs(value-prior));checked+=1
        deviations.extend((t,w));differences.append(d)
    delta=torch.stack(differences);states=torch.stack(deviations)
    energy=float(torch.sum(delta*delta));drms=math.sqrt(energy/13)
    rrms=math.sqrt(float(torch.sum(states*states))/26)
    values={'mean_difference_norm':float(torch.linalg.vector_norm(delta.mean(dim=0))),
            'difference_total_energy':energy,'difference_rms':drms,'pooled_centered_response_rms':rrms,
            'difference_to_response_rms':drms/rrms if rrms else None}
    for key,value in values.items():
        prior=report['summary'][key]
        if (value is None)!=(prior is None):raise ValueError('summary null mismatch')
        if value is not None:maximum=max(maximum,abs(value-prior));checked+=1
    for key in ('distance','true_baseline_distance','wrong_baseline_distance','cosine'):
        data=[x[key] for x in replayed if x[key] is not None]
        if data:
            for stat,value in [('min',min(data)),('max',max(data)),('median',statistics.median(data))]:
                maximum=max(maximum,abs(value-report['summary']['pair_statistics'][key][stat]));checked+=1
    saved=a.capture/'root-1261901.npz'
    if sha(saved)!=report['input_sha256'][saved.name]:raise ValueError('saved feature hash mismatch')
    feature_error=0.0
    with np.load(saved,allow_pickle=False) as z:
        for i in range(13):
            for kind in ('true','wrong'):
                expected=torch.tensor(z[kind][i],dtype=torch.float64)
                feature_error=max(feature_error,float(torch.max(torch.abs(reconstructed[i,kind]-expected))))
    if maximum>1e-10 or feature_error>1e-6:raise ValueError('independent numerical replay failed')
    result={'status':'PASS','scope':'raw Dory response projection and descriptive metrics; no model rerun or behavioral inference',
            'pairs':13,'raw_responses_used':26,'scalar_checks':checked,'maximum_absolute_error':maximum,
            'maximum_feature_absolute_error':feature_error,
            'raw_sha256':sha(raw),'report_sha256':sha(a.report),'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
