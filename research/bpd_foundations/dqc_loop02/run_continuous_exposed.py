"""Retrospective CPU-only continuous actuator pilot on the six saved DQC-01 roots."""
import argparse
import json
from pathlib import Path
import torch
from .continuous import bases_from_fit, edit, search, fit_policy, predict, unit
from .audit_discrete import PARENT, checked_sha
from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    build_dqc_root_splits, generate_benign_disturbance, project_observation,
)
from research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc import _load_model_from_sd
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard, RecurrentCircuitNetAdapter, configure_cpu_first_determinism,
)
from research.bpd_foundations.theta02_functional.gyms import exact_verifier


def verify(logits, y):
    return exact_verifier(logits, y, 'all_cells').reshape(-1).bool()


def run_root(cp, expected, guard):
    data = torch.load(cp, map_location='cpu', weights_only=True)
    rid, seed = data['root_id'], int(data['seed'])
    if rid != expected['root_id'] or seed != expected['seed']:
        raise ValueError('root custody mismatch')
    s = data['splits']
    ref = build_dqc_root_splits(rid, seed)
    for k in ('x_ifit','y_ifit','x_query','y_query','x_query_clean5','y_query_clean5'):
        if not torch.equal(s[k],ref[k]): raise ValueError('split mismatch '+k)
    if s['hashes'] != expected['split_hashes']: raise ValueError('split hash mismatch')
    ad = RecurrentCircuitNetAdapter(_load_model_from_sd(data['state_dict'], torch.device('cpu')))
    bases = data['bases']
    def roll(h,xe): return ad.rollout_from(h,xe,6)[1][-1]
    def prep(part, suffix, disturbed):
        with torch.no_grad():
            x,y = s['x_'+part],s['y_'+part]
            h0,xe = ad.prelude(x)
            st,lg = ad.rollout_from(h0,xe,2)
            h = st[2]
            if disturbed:
                h,_,_ = generate_benign_disturbance(h,ad,xe,y,subspace_seed=seed,
                    sample_seed=seed+suffix,disturbance_rel_norm=.04,basis_override=data['dist_basis'])
            now = ad.coda(h)
            z = {name:project_observation(name,d,h,now,lg[1],bases).double() for name,d in (
                ('coda_readout',8),('coda_history',8),('pca_carry',8),('bpd_carry',8),
                ('random_carry',8),('full_state_oracle',768))}
            z['hybrid'] = torch.cat([z['pca_carry'][:,:4],z['bpd_carry'][:,:4]],1)
            return h,xe,y,verify(roll(h,xe),y),z
    hf,xf,yf,bf,zf = prep('ifit',1001,True)
    hq,xq,yq,bq,zq = prep('query',2002,True)
    hc,xc,yc,bc,zc = prep('query_clean5',0,False)
    if abs(bq.double().mean().item()-expected['confinement']['disturbed_baseline_exact_acc'])>1e-6:
        raise ValueError('baseline parity failed')
    if abs(bc.double().mean().item()-expected['confinement']['base_clean_exact_acc'])>1e-6:
        raise ValueError('clean parity failed')
    def offline(h,xe,y,b,tag):
        rows=[]
        for i in range(0,len(h),8):
            guard.check(tag+str(i),check_gpu=False)
            rows.append(search(roll,h[i:i+8],xe[i:i+8],y[i:i+8],b,seed=seed+i+713,
                               verify=verify))
        return {k:torch.cat([r[k] for r in rows]) for k in ('coefficients','ok','loss')} | {
            'max_dose_error':max(r['max_dose_error'] for r in rows),
            'forwards_per_case':rows[0]['forwards_per_case'],'backwards_per_case':rows[0]['backwards_per_case']}
    def score(h,xe,y,b,c,tag):
        guard.check(tag,check_gpu=False)
        with torch.no_grad():
            he,err=edit(h,c,b)
            return verify(roll(he,xe),y),err
    def summarize(ok,base):
        return {'acc':ok.double().mean().item(),'gain':(ok.double()-base.double()).mean().item(),
            'recoveries':int((ok&~base).sum()),'corruptions':int((~ok&base).sum()),'bits':ok.int().tolist()}
    results={}
    for name,b in bases_from_fit(bases['V_bpd'],seed=seed+5).items():
        fo=offline(hf,xf,yf,b,rid+name+'_fit_')
        policies={}
        for iface in zf:
            p=fit_policy(zf[iface],fo['coefficients'])
            q,fbq=predict(p,zq[iface]); c,fbc=predict(p,zc[iface])
            qo,eq=score(hq,xq,yq,b,q,rid+name+iface+'_query')
            co,ec=score(hc,xc,yc,b,c,rid+name+iface+'_clean')
            policies[iface]={'query':summarize(qo,bq),'clean':summarize(co,bc),
                'fallbacks':fbq+fbc,'max_dose_error':max(eq,ec),'coefficients':b.shape[1]}
        # Query offline search is only diagnostic, after all deployed policies are frozen/scored.
        qo=offline(hq,xq,yq,b,rid+name+'_offline_query_')
        results[name]={'rank':b.shape[1],'fit_search':summarize(fo['ok'],bf),
            'query_search':summarize(qo['ok'],bq),'policies':policies,
            'forwards_per_search_case':qo['forwards_per_case'],'backwards_per_search_case':qo['backwards_per_case'],
            'max_search_dose_error':max(fo['max_dose_error'],qo['max_dose_error']),
            'query_optional_noop_acc':(qo['ok']|bq).double().mean().item()}
    return {'root_id':rid,'seed':seed,'checkpoint_sha256':checked_sha(cp),
        'query_baseline':bq.int().tolist(),'clean_baseline':bc.int().tolist(),'arms':results}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): raise ValueError('new output path required')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard=DQCResourceGuard(log_path=a.out.with_suffix('.telemetry.jsonl'))
    source=PARENT/'dqc_atlas_and_confinement_receipt.json'
    expected=json.loads(source.read_text(encoding='utf-8'))['dev_roots'][:6]
    out={'evidence':'retrospective_exposed_only','confirmation_authorized':False,
         'parent_sha256':checked_sha(source),'roots':[]}
    for i,row in enumerate(expected):
        cp=a.checkpoint_dir/f'dev_root_{i:02d}.pt'
        try: result=run_root(cp,row,guard)
        except Exception as exc:
            out['roots'].append({'root_id':row['root_id'],'error_type':type(exc).__name__,'status':'FAILED_OR_MISSING'})
            a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
            raise
        out['roots'].append(result)
        a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print('PASS: exposed diagnostic only')


if __name__=='__main__': main()
