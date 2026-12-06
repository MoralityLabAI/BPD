"""Replay exposed capture geometry, then export five-coordinate display charts."""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from lattice import (digest,independent_pair,symmetric_pair,best_symmetric_component,metrics,choose_sham,
                     pair_geometry,admitted,reader_effect)

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'gg_bpd08'))
import adapter


def build(case,basis,component=6,doses=(.02,.05,.10)):
    x=adapter.inspect(case);b=x['b'];u=x['unit'][component];spec=case['flow']['reader_spec'];a=case['flow']['block2']
    seed=int(hashlib.sha256((x['root']+':gg08c-sham').encode()).hexdigest()[:12],16)
    rows=[]
    for fraction in doses:
        dose=float(fraction*np.linalg.norm(b));target=dose*u
        ip,im=independent_pair(b,target);cp,cm,cmp,scale=best_symmetric_component(b,target,basis)
        s,sp,sm,pair,smp,smm,index=choose_sham(b,u,cp,cm,dose,basis,seed+int(fraction*100000))
        shm=[smp,smm]
        rows.append({'relative_dose':fraction,'dose':dose,'component':component,'sham_candidate_index':index,
          'independent':{'plus':ip.tolist(),'minus':im.tolist(),
              'metrics':[metrics(b,ip,target,basis),metrics(b,im,-target,basis)],
              'sign_asymmetry':float(np.linalg.norm(ip+im)/dose)},
          'symmetric':{'plus':cp.tolist(),'minus':cm.tolist(),'metrics':cmp,'geometry_scale':scale},
          'sham':{'direction':s.tolist(),'plus':sp.tolist(),'minus':sm.tolist(),'metrics':shm},
          'pair':pair,'admitted':admitted(cmp,shm,pair),
          'fp32_reader_control':{'component_plus':reader_effect(spec,a,b,target),
             'component_minus':reader_effect(spec,a,b,-target),
             'sham_plus':reader_effect(spec,a,b,dose*s),'sham_minus':reader_effect(spec,a,b,-dose*s)},
          'bf16_reader_local':{'component_plus':reader_effect(spec,a,b,cp),
             'component_minus':reader_effect(spec,a,b,cm),
             'sham_plus':reader_effect(spec,a,b,sp),'sham_minus':reader_effect(spec,a,b,sm)}})
    return {'root':x['root'],'site_id':x['id'],'rows':rows}


def charts(records):
    labels=[]; vectors=[]
    for rec in records:
        for r in rec['rows']:
            for kind in ('symmetric','sham'):
                v=np.asarray(r[kind]['plus'],np.float64);v/=np.linalg.norm(v)
                labels.append({'root':rec['root'],'relative_dose':r['relative_dose'],'kind':kind})
                vectors.append(v)
    x=np.asarray(vectors);_,s,v=np.linalg.svd(x,full_matrices=False)
    rank=int(np.sum(s>max(1e-12,s[0]*1e-8)));dim=min(5,rank);frame=v[:dim].T
    for j in range(dim):
        if frame[np.argmax(np.abs(frame[:,j])),j]<0:frame[:,j]*=-1
    coords=x@frame;recon=coords@frame.T
    return {'schema':'gg-bpd08c/accessibility-chart/v1','interpretation':'orthogonal descriptive display, not a manifold claim',
      'dimension':dim,'rank':rank,'labels':labels,'frame':frame.tolist(),'coordinates':coords.tolist(),
      'singular_values':s.tolist(),'energy_fraction':float(np.sum(s[:dim]**2)/np.sum(s**2)),
      'per_vector_relative_residual':np.linalg.norm(x-recon,axis=1).tolist()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--factors',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    data=json.loads(gzip.decompress(a.capture.read_bytes())); f=load_file(str(a.factors));basis=np.linalg.qr(f['U'].astype(np.float64).T)[0]
    chosen=[c for c in data['cases'] if c['flow']['writer_site']['root_id'].startswith('gg08b-development-')]
    records=[build(c,basis) for c in chosen]
    if len(records)!=4:raise ValueError('expected four exposed calibration roots')
    a.out.mkdir(parents=True,exist_ok=False)
    report={'schema':'gg-bpd08c/offline/v1','source_capture_sha256':hashlib.sha256(a.capture.read_bytes()).hexdigest(),
      'factor_sha256':hashlib.sha256(a.factors.read_bytes()).hexdigest(),'calibration_roots':records,
      'primary_gate':all(next(x for x in r['rows'] if x['relative_dose']==.05)['admitted'] for r in records)}
    (a.out/'offline.json.gz').write_bytes(gzip.compress((json.dumps(report,allow_nan=False,separators=(',',':'))+'\n').encode(),mtime=0))
    (a.out/'charts.json.gz').write_bytes(gzip.compress((json.dumps(charts(records),allow_nan=False,separators=(',',':'))+'\n').encode(),mtime=0))
    print(json.dumps({'roots':len(records),'primary_gate':report['primary_gate'],
      'admitted_by_dose':{str(d):sum(next(z for z in r['rows'] if z['relative_dose']==d)['admitted'] for r in records) for d in (.02,.05,.10)}}))


if __name__=='__main__':main()
