"""GG-BPD-08: boundary reader capture adapter, no model forward calls.
Native task evidence must come from an independently audited continuation hook.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError('invalid numeric array')
    return a


def close(a,b,label,atol=1e-10,rtol=1e-8):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,atol=atol,rtol=rtol):
        raise ValueError(label+' closure failed')


def reader(spec,a,b):
    a,b=array(a,1),array(b,1); q=array(spec['queries'],2)*array(spec['rms_scale'],1)
    eps=float(spec['eps']); d=len(b)
    if not np.isfinite(eps) or eps<0 or q.shape[1]!=d or len(a)!=d:
        raise ValueError('reader dimensions/epsilon')
    r2=np.sqrt(a@a+d*eps);r3=np.sqrt(b@b+d*eps)
    if min(r2,r3)<=0: raise ValueError('undefined RMS')
    s3=q@b/r3; gap=s3-q@a/r2
    # stable sigmoid
    beta=np.exp(-np.logaddexp(0,-gap)); J=q/r3-s3[:,None]*b/r3**2
    return gap,beta,J,beta[:,None]*(1-beta[:,None])*J


def inspect(case,atol=1e-5,rtol=1e-5):
    f=case['flow']; w=f['writer_site']; r=f['reader_site']; spec=f['reader_spec']
    if f['schema']!='bpd/ink-bpd06-component-reader-flow/v1' or spec['site']!=r:
        raise ValueError('unexpected flow schema/site')
    for k in ('root_id','checkpoint_id','example_id','step_kind'):
        if not w[k] or w[k]!=r[k]: raise ValueError('context mismatch: '+k)
    if r['loop_index']!=w['loop_index']+1 or w['step_kind'] not in ('depth','sequence_time'):
        raise ValueError('not adjacent recurrence')
    if (w['step_kind']=='depth' and r['token_index']!=w['token_index']) or (w['step_kind']=='sequence_time' and r['token_index']<=w['token_index']):
        raise ValueError('token order')
    for site in (w,r):
        if any(type(site[k]) is not int or site[k]<(1 if k=='physical_layer' else 0) for k in ('physical_layer','loop_index','token_index')) or not site['module_name']:
            raise ValueError('invalid site')
    if f['reader_ids']!=spec['reader_ids'] or len(set(f['reader_ids']))!=len(f['reader_ids']):raise ValueError('reader IDs')
    W=array(f['physical_writes'],2); b=array(f['block3'],1); a=array(f['block2'],1); n=len(W)-3
    if n<1 or f['term_labels']!=[f'component:{i}' for i in range(n)]+['weight_residual','bias','other_block_writes']:
        raise ValueError('term labels')
    close(W[:-1].sum(0),array(case['observed_output'],1),'writer output',atol,rtol)
    close(W.sum(0),b,'block',atol,rtol)
    gap,beta,J,Jb=reader(spec,a,b)
    if len(gap)!=len(f['reader_ids']):raise ValueError('reader count')
    close(gap,f['reader']['gap'],'gap');close(beta,f['reader']['beta3'],'beta')
    close(J,f['reader']['gap_gradient_block3'],'gap gradient');close(Jb,f['reader']['beta3_gradient_block3'],'beta gradient')
    close(J@W.T,f['gap_derivative_per_write'],'gap derivative');close(Jb@W.T,f['beta3_derivative_per_write'],'beta derivative')
    if 'patch' in case:
        p=case['patch'];g,z,*_=reader(spec,a,b+array(p['applied_displacement'],1))
        close(g-gap,p['actual_gap_change'],'patch gap');close(z-beta,p['actual_beta3_change'],'patch beta')
    norm=np.linalg.norm(W[:n],axis=1); eligible=norm>1e-12
    unit=np.divide(W[:n],norm[:,None],out=np.zeros_like(W[:n]),where=eligible[:,None])
    signed=J@unit.T; signed_beta=Jb@unit.T
    scores={'write_norm':norm**2,'removal':np.sum((J@W[:n].T)**2,axis=0),'matched':np.sum(signed**2,axis=0),'beta_matched':np.sum(signed_beta**2,axis=0)}
    return dict(id=digest([w,r]),group=digest([w['checkpoint_id'],w['physical_layer'],w['module_name'],r['physical_layer'],r['module_name'],f['reader_ids'],w['step_kind'],n]),root=w['root_id'],unit=unit,b=b,eligible=eligible,scores=scores,signed=signed)


def atlas(x,ids):
    # Display-only orthogonal slices of a weighted response frame; no manifold claim.
    ids=np.asarray(ids,dtype=int);u=x['unit'][ids];weight=np.sqrt(x['scores']['matched'][ids])
    _,s,V=np.linalg.svd(u*weight[:,None],full_matrices=False)
    rank=int(np.sum(s>max(1e-12,s[0]*1e-8))) if len(s) else 0
    charts=[]
    for j in range(0,rank,5):
        frame=V[j:min(j+5,rank)].T; coords=u@frame
        charts.append({'dimension':frame.shape[1],'coordinates':coords.tolist(),'energy':float(np.sum(s[j:j+5]**2)/np.sum(s**2))})
    return {'component_ids':ids.tolist(),'rank':rank,'charts':charts,'signed_gap_response':x['signed'][:,ids].tolist()}


def directions(x,c):
    """Unit component and sham with equal radial projection and equal norm.
    Sham tangent part perpendicular to component tangent; degenerate sites fail.
    """
    if not x['eligible'][c]:raise ValueError('zero write')
    u=x['unit'][c];b=x['b'];bn=np.linalg.norm(b)
    if bn<=1e-12:raise ValueError('zero boundary')
    e=b/bn; a=float(np.clip(u@e,-1,1));t=u-a*e;tn=np.linalg.norm(t)
    if tn<=1e-8 or len(b)<3:raise ValueError('no distinct radial-matched sham')
    t/=tn;seed=int(digest([x['id'],int(c),'sham'])[:16],16);z=np.random.default_rng(seed).normal(size=len(b));z-=e*(z@e);z-=t*(z@t);zn=np.linalg.norm(z)
    if zn<=1e-12:raise ValueError('degenerate sham')
    sham=a*e+tn*z/zn
    close(np.linalg.norm(sham),1.,'sham norm');close(sham@e,u@e,'sham radial')
    return u,sham


def top(s,eligible,k):
    ids=np.flatnonzero(eligible)
    if len(ids)<k:raise ValueError('insufficient eligible components')
    return ids[np.argsort(-s[ids],kind='stable')[:k]].tolist()


def plan(capture,k=5,relative_dose=.02):
    if capture['schema']!='gg-bpd08/native-capture/v1':raise ValueError('native capture envelope required')
    if capture['evidence_class']!='NATIVE_CAPTURE_DECLARED':raise ValueError('fixture cannot enter native plan')
    for key in ('checkpoint_sha256','decomposition_sha256','hook_sha256','split_sha256'):
        if not re.fullmatch('[0-9a-f]{64}',capture[key]):raise ValueError('missing provenance '+key)
    if not 0<relative_dose<=.1 or type(k) is not int or k<1:raise ValueError('invalid dose/budget')
    endpoint=capture['endpoint_spec']
    if not isinstance(endpoint,dict) or endpoint.get('type')!='frozen_logit_contrasts' or type(endpoint.get('dimension')) is not int or endpoint['dimension']<1 or not endpoint.get('definition'):raise ValueError('invalid endpoint spec')
    cases=capture['cases'];splits=capture['root_split'];close_split=set(splits.values())
    if close_split!={'dev','confirm'} or capture['split_sha256']!=digest(splits):raise ValueError('split mismatch')
    if set(splits)!=set(c['flow']['writer_site']['root_id'] for c in cases):raise ValueError('root coverage mismatch')
    xs=[inspect(c) for c in cases]
    if len(set(x['id'] for x in xs))!=len(xs):raise ValueError('duplicate capture site')
    if len({c['flow']['writer_site']['checkpoint_id'] for c in cases})!=1:raise ValueError('one checkpoint per capture')
    # Aggregate dev scores by root before averaging across roots.
    dev={}
    for x in xs:
        if splits[x['root']]=='dev':dev.setdefault(x['group'],{}).setdefault(x['root'],[]).append(x['scores']['matched'])
    fixed={g:np.mean([np.mean(v,axis=0) for v in roots.values()],axis=0) for g,roots in dev.items()}
    sites=[]
    for x in xs:
        if splits[x['root']]!='confirm':continue
        if x['group'] not in fixed:raise ValueError('no dev comparator for confirm group')
        elig=x['eligible'].copy()
        for c in np.flatnonzero(elig):
            try:directions(x,c)
            except ValueError:elig[c]=False
        rng=np.random.default_rng(int(x['id'][:16],16));sc=dict(x['scores'],fixed=fixed[x['group']],random=rng.random(len(elig)))
        sel={key:top(sc[key],elig,k) for key in ('matched','beta_matched','removal','write_norm','fixed','random')}
        ids=sorted(set(sum(sel.values(),[])));dose=relative_dose*np.linalg.norm(x['b'])
        requests=[]
        for c in ids:
            for kind,u in zip(('component','radial_sham'),directions(x,c)):
                for sign in (-1,1):
                    delta=(sign*dose*u).tolist(); requests.append({'component':c,'kind':kind,'sign':sign,'delta':delta,'delta_sha256':digest(delta)})
        sites.append({'site_id':x['id'],'root':x['root'],'dose_l2':float(dose),'selected':sel,'requests':requests,'atlas':atlas(x,sel['matched'])})
    result={'schema':'gg-bpd08/plan/v1','evidence_class':'NATIVE_PLAN_UNEXECUTED','capture_sha256':digest(capture),'k':k,'relative_dose':relative_dose,'endpoint_spec':endpoint,'endpoint_sha256':digest(endpoint),'delivery_relative_l2_tolerance':.01,'sites':sites}
    result['plan_sha256']=digest(result);return result


def evaluate(p,out):
    if p['schema']!='gg-bpd08/plan/v1' or p['plan_sha256']!=digest({k:v for k,v in p.items() if k!='plan_sha256'}):raise ValueError('invalid plan')
    if out['schema']!='gg-bpd08/native-outcomes/v1' or out['plan_sha256']!=p['plan_sha256']:raise ValueError('wrong outcome provenance')
    if out.get('endpoint_sha256')!=p['endpoint_sha256']:raise ValueError('wrong endpoint provenance')
    if set(out['clean_task_correct'])!={s['site_id'] for s in p['sites']} or any(type(v) is not bool for v in out['clean_task_correct'].values()):raise ValueError('missing clean task outcomes')
    observed={}
    for z in out['rows']:
        key=(z['site_id'],z['component'],z['kind'],z['sign'])
        if key in observed:raise ValueError('duplicate outcome')
        observed[key]=z
    expected={(s['site_id'],q['component'],q['kind'],q['sign']):q for s in p['sites'] for q in s['requests']}
    if set(expected)!=set(observed):raise ValueError('incomplete or extra outcomes')
    for key,q in expected.items():
        z=observed[key]
        if z['requested_delta_sha256']!=q['delta_sha256']:raise ValueError('requested delta mismatch')
        actual=array(z['delivered_delta'],1);requested=array(q['delta'],1)
        if actual.shape!=requested.shape or np.linalg.norm(actual-requested)>p['delivery_relative_l2_tolerance']*np.linalg.norm(requested):raise ValueError('delivered delta mismatch')
        if array(z['contrasts'],1).size!=p['endpoint_spec']['dimension']:raise ValueError('wrong endpoint dimension')
        if type(z['task_correct']) is not bool:raise ValueError('task correctness missing')
    rows=[]
    for s in p['sites']:
        def effect(c,kind):
            z=[observed[s['site_id'],c,kind,i] for i in (-1,1)];a,b=[array(v['contrasts'],1) for v in z]
            if a.shape!=b.shape:raise ValueError('endpoint dimension mismatch')
            return np.linalg.norm((b-a)/2),np.mean([v['task_correct'] for v in z])
        for method,ids in s['selected'].items():
            v=np.array([effect(c,'component') for c in ids]);w=np.array([effect(c,'radial_sham') for c in ids]);rows.append({'root':s['root'],'site_id':s['site_id'],'method':method,'central_effect':float(v[:,0].mean()),'sham_effect':float(w[:,0].mean()),'sham_adjusted_effect':float((v[:,0]-w[:,0]).mean()),'task_correct':float(v[:,1].mean()),'sham_task_correct':float(w[:,1].mean()),'clean_task_correct':float(out['clean_task_correct'][s['site_id']])})
    root_rows={}
    for row in rows:root_rows.setdefault((row['root'],row['method']),[]).append(row)
    metrics=('central_effect','sham_effect','sham_adjusted_effect','task_correct','sham_task_correct','clean_task_correct')
    roots=[dict(root=r,method=m,**{k:float(np.mean([v[k] for v in vs])) for k in metrics}) for (r,m),vs in sorted(root_rows.items())]
    return {'schema':'gg-bpd08/outcome-audit/v1','evidence_class':'DECLARED_NATIVE_OUTCOMES_AUDITED_NOT_ATTESTED','plan_sha256':p['plan_sha256'],'root_count':len(set(r['root'] for r in roots)),'root_rows':roots,'site_rows':rows}


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fixture','plan','evaluate']);p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--outcomes',type=Path);p.add_argument('--k',type=int,default=5);p.add_argument('--relative-dose',type=float,default=.02);args=p.parse_args();data=json.loads(args.input.read_text())
    if args.mode=='fixture':
        if data['schema']!='bpd/ink-bpd06-source-fixture/v1' or data['evidence_class']!='SOURCE_INSTRUMENT_ONLY':raise ValueError('source fixture required')
        xs=[inspect(c) for c in data['cases']];result={'evidence_class':'SOURCE_FIXTURE_REPLAY_ONLY','input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),'cases':[{'site_id':x['id'],'scores':{k:v.tolist() for k,v in x['scores'].items()},'atlas':atlas(x,np.flatnonzero(x['eligible']))} for x in xs],'native_runs':0,'task_outcomes':0}
    elif args.mode=='plan':result=plan(data,args.k,args.relative_dose)
    else:result=evaluate(data,json.loads(args.outcomes.read_text()))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
