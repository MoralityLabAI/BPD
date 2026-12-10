"""CPU-only, exposed-root DORY GPU04 comparison. No model or CUDA launch."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

PIN = '55dd5c24105d7bac3114025f3688521693b54efe'
SOURCE = '6e64358a0acc5d57344175646c6f7937872e332d648a9d1fdbc6fd6009968559'
ROOTS = tuple(range(1262401, 1262413)) + (1262499,)
FIXED = tuple('grid'+str(i) for i in range(5)) + ('constant',)
TRAIN = FIXED + ('adaptive',)
ARMS = TRAIN + ('shuffle', 'wrong_target', 'clean') + tuple('sham'+str(i) for i in range(4))
REV2 = (4, 5, 8, 9)
RESET2 = tuple(i for i in range(4, 20) if i not in REV2)
IDS = ('tokens', 'train_ids', 'held_ids', 'train_state', 'train_cf', 'state', 'gold', 'counterfactual', 'shuffle_index')
STAGES = [
    ('identity', IDS),
    ('cpu_teacher', ('teacher_loss_history', 'H', 'L')),
    ('direction_fit', ('direction_loss',)),
    ('allocator_fit', tuple(n+'_'+s for n in ('constant','adaptive') for s in ('loss','params'))),
    ('train_rollout', ('train_z',)+tuple(n+'_train_'+s for n in TRAIN for s in ('alpha','logits'))),
    ('held_rollout', ('held_z',)+tuple(n+'_'+s for n in ARMS for s in ('alpha','L0','L1','L1_edit','logits'))),
]
ENV_KEYS = ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_CBWR',
            'OMP_DYNAMIC','MKL_DYNAMIC','CUBLAS_WORKSPACE_CONFIG','PYTHONHASHSEED',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE','NVIDIA_TF32_OVERRIDE')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def fingerprint(torch_module=None, receipt_env=None):
    """Read CPU settings; GPU information only from caller-supplied receipt."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    out = dict(python=platform.python_version(), system=platform.system(), release=platform.release(),
               machine=platform.machine(), processor=platform.processor(), numpy=np.__version__, numpy_build_sha256=hashlib.sha256(buf.getvalue().encode()).hexdigest(),
               env={k:os.environ.get(k) for k in ENV_KEYS})
    if Path('/proc/cpuinfo').is_file():
        lines = Path('/proc/cpuinfo').read_text().splitlines()
        for key in ('model name','flags'):
            out[key] = next((s.split(':',1)[1].strip() for s in lines if s.split(':',1)[0].strip()==key),None)
    if torch_module is not None:
        t = torch_module
        out['torch'] = dict(version=str(t.__version__), cuda_build=t.version.cuda,
            config_sha256=hashlib.sha256(t.__config__.show().encode()).hexdigest(),
            threads=t.get_num_threads(), interop_threads=t.get_num_interop_threads(),
            deterministic=t.are_deterministic_algorithms_enabled(), warn_only=t.is_deterministic_algorithms_warn_only_enabled(),
            precision=t.get_float32_matmul_precision(), dtype=str(t.get_default_dtype()),
            mkldnn=t.backends.mkldnn.enabled, matmul_tf32=t.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=t.backends.cudnn.allow_tf32, cudnn_deterministic=t.backends.cudnn.deterministic,
            cudnn_benchmark=t.backends.cudnn.benchmark,
            sdp=[t.backends.cuda.flash_sdp_enabled(),t.backends.cuda.mem_efficient_sdp_enabled(),t.backends.cuda.math_sdp_enabled(),t.backends.cuda.cudnn_sdp_enabled()])
    # Do not copy arbitrary environment variables, usernames, paths or device UUIDs.
    out['recorded_device'] = {k:(receipt_env or {}).get(k) for k in ('device','gpu','driver','torch','cuda','python','numpy','compute_capability','cudnn_version')}
    return dict(settings=out, sha256=json_hash(out))


def tensor_hash(a):
    a = np.asarray(a)
    return hashlib.sha256((a.dtype.str+':'+str(a.shape)+':').encode()+np.ascontiguousarray(a).tobytes()).hexdigest()


def compare_tensor(a,b,atol=1e-6,rtol=1e-5,logits=False):
    a,b = np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return dict(status='schema_mismatch',left_shape=list(a.shape),right_shape=list(b.shape),left_dtype=str(a.dtype),right_dtype=str(b.dtype))
    if a.dtype.kind not in 'biuf' or a.size==0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return dict(status='invalid_tensor')
    ha,hb = tensor_hash(a),tensor_hash(b)
    exact = ha==hb
    result = dict(status='exact' if exact else 'different', left_sha256=ha,right_sha256=hb)
    if a.dtype.kind=='f':
        x,y = a.astype(np.float64),b.astype(np.float64)
        diff=np.abs(x-y); limit=atol+rtol*np.maximum(np.abs(x),np.abs(y))
        if not np.isfinite(diff).all(): return dict(status='invalid_tensor')
        result.update(max_abs=float(diff.max()), rms=float(np.linalg.norm(diff.ravel()/max(float(diff.max()),1e-300))/np.sqrt(diff.size)*float(diff.max())), max_abs_index=[int(i) for i in np.unravel_index(int(diff.argmax()),diff.shape)], outside_tolerance=int((diff>limit).sum()),
                      status='exact' if exact else ('within_tolerance' if (diff<=limit).all() else 'different'))
    else:
        result['unequal_elements']=int((a!=b).sum())
    if logits:
        if a.ndim!=3 or a.shape[-1]!=11 or a.dtype.kind!='f': return dict(status='schema_mismatch')
        pa,pb=a.argmax(-1),b.argmax(-1); flip=pa!=pb
        def margin(x):
            z=np.sort(x.astype(np.float64),axis=-1); return z[...,-1]-z[...,-2]
        ma,mb=margin(a),margin(b)
        result.update(argmax_flips=int(flip.sum()), first_flips=[dict(index=i.tolist(),left=int(pa[tuple(i)]),right=int(pb[tuple(i)]),left_gap=float(ma[tuple(i)]),right_gap=float(mb[tuple(i)])) for i in np.argwhere(flip)[:16]],
                      min_left_gap=float(ma.min()),min_right_gap=float(mb.min()))
    return result


def compare_stages(a,b,stages,atol=1e-6,rtol=1e-5):
    if not np.isfinite([atol,rtol]).all() or min(atol,rtol)<0: raise ValueError('invalid tolerance')
    rows=[]; first_exact=None; first_tol=None; first_flip=None; invalid=False
    for stage,keys in stages:
        for key in keys:
            if key not in a or key not in b:
                r=dict(status='missing',left_present=key in a,right_present=key in b)
            else:
                r=compare_tensor(a[key],b[key],atol,rtol,key.endswith('_logits'))
            bad=r['status'] in ('missing','schema_mismatch','invalid_tensor')
            invalid |= bad
            if first_exact is None and r['status']!='exact': first_exact=[stage,key]
            if first_tol is None and r['status'] not in ('exact','within_tolerance'): first_tol=[stage,key]
            if first_flip is None and r.get('argmax_flips',0): first_flip=[stage,key]
            rows.append(dict(stage=stage,key=key,**r))
    return dict(valid=not invalid,exact=first_exact is None,first_byte_difference=first_exact,first_outside_tolerance=first_tol,
                first_argmax_flip=first_flip,atol=atol,rtol=rtol,tensors=rows)


def expected(state,tokens):
    def step(s,i): return s if i==0 else 1-s if i==1 else np.full_like(s,i-2)
    return np.stack([tokens[step(state,i)] for i in range(4)]+[tokens[step(step(state,i),j)] for i in range(4) for j in range(4)],1)


def validate(a,seed):
    import itertools
    tr=np.array([(s,*w,*([-1]*(3-k))) for k in (1,2) for s in (0,1) for w in itertools.product(range(4),repeat=k)])
    dev=np.array([(s,*w) for s in (0,1) for w in itertools.product(range(4),repeat=3)])
    if any(a[k].dtype.kind not in 'iu' for k in IDS) or not np.array_equal(a['train_ids'],tr) or not np.array_equal(a['held_ids'],dev): raise ValueError('row identity mismatch')
    t=a['tokens']
    if t.shape!=(6,) or t.dtype.kind not in 'iu' or len(set(t.tolist()))!=6 or not ((t>=1)&(t<=10)).all(): raise ValueError('invalid tokens')
    import random
    if t.tolist()!=random.Random(seed).sample(range(1,11),6): raise ValueError('token seed mismatch')
    for ids,state in ((tr,a['train_state']),(dev,a['state'])):
        s=ids[:,0].copy()
        for i in range(1,4):
            op=ids[:,i]; s=np.where(op==1,1-s,np.where(op>=2,op-2,s))
        if state.dtype.kind not in 'iu' or not np.array_equal(state,s): raise ValueError('state identity mismatch')
    for k,s in (('train_cf',1-a['train_state']),('gold',a['state']),('counterfactual',1-a['state'])):
        if not np.array_equal(a[k],expected(s,t)): raise ValueError('label mismatch '+k)
    ix=np.arange(128)
    for bit in (0,1):
        rows=np.flatnonzero(a['state']==bit); ix[rows]=np.roll(rows,1)
    if not np.array_equal(a['shuffle_index'],ix): raise ValueError('shuffle mismatch')
    shapes={'teacher_loss_history':(8 if seed==1262499 else 128,), 'H':(128,2,32),'L':(128,2,32),
            'direction_loss':(5 if seed==1262499 else 96,2),'train_z':(40,4),'held_z':(128,4)}
    for n in ('constant','adaptive'):
        shapes[n+'_loss']=(5 if seed==1262499 else 96,); shapes[n+'_params']=(1 if n=='constant' else 6,)
    for n in TRAIN:
        shapes[n+'_train_logits']=(40,20,11); shapes[n+'_train_alpha']=(40,)
    for n in ARMS:
        shapes.update({n+'_logits':(128,20,11),n+'_alpha':(128,),n+'_L0':(128,2,32),n+'_L1':(512,2,32),n+'_L1_edit':(512,2,32)})
    for k,shape in shapes.items():
        if a[k].shape!=shape or a[k].dtype.kind!='f' or not np.isfinite(a[k]).all(): raise ValueError('bad tensor '+k)


def score(p,y):
    x=p.astype(np.float64); x-=x.max(-1,keepdims=True)
    ce=np.log(np.exp(x).sum(-1))-np.take_along_axis(x,y.astype(int)[...,None],-1)[...,0]
    hits=(p.argmax(-1)==y)[:,REV2].all(1)
    return hits,float(((ce[:,REV2].max(1)+ce[:,RESET2].mean(1))/2).mean())


def selection(a,r):
    train={}; held={}
    for n in TRAIN:
        hit,ce=score(a[n+'_train_logits'],a['train_cf']); train[n]=dict(joint=int(hit.sum()),ce=ce)
        recorded=r['train_selection'][n]
        if train[n]['joint']!=recorded['joint'] or abs(ce-recorded['ce'])>2e-5: raise ValueError('train receipt mismatch '+n)
    # Reconstruct registered choice using runner CE (float32), preserve float64 alternate ranking.
    def choose(v): return min(FIXED,key=lambda n:(-v[n]['joint'],v[n]['ce'],FIXED.index(n)))
    selected=choose(r['train_selection'])
    if selected!=r['selected_fixed']: raise ValueError('selection receipt mismatch')
    for n in ARMS:
        hit,_=score(a[n+'_logits'],a['counterfactual']); held[n]=int(hit.sum())
        if held[n]!=r['arms'][n]['rev2']: raise ValueError('held receipt mismatch '+n)
    effect=(held['adaptive']-held[selected])/128
    if effect!=r['primary']: raise ValueError('primary receipt mismatch')
    return dict(selected=selected,selected_float64=choose(train),train=train,held=held,effect_pp=effect*100)


def load_root(folder,seed):
    folder=Path(folder); p=folder/f'raw-{seed}.npz'; m=json.loads((folder/f'root-{seed}.json').read_text())
    if seed not in ROOTS or m['root']['seed']!=seed or m['source_sha256']!=SOURCE or sha(p)!=m['raw_sha256']: raise ValueError('root/source/archive hash mismatch')
    with np.load(p,allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    validate(a,seed)
    return a,m


def stable_receipt(value):
    if isinstance(value,dict): return {k:stable_receipt(v) for k,v in value.items() if k not in ('wall_seconds','cpu_seconds','device_seconds','lease_id','peak_allocated','peak_reserved')}
    if isinstance(value,list): return [stable_receipt(v) for v in value]
    return value


def compare_roots(left,right,seed,atol=1e-6,rtol=1e-5):
    a,ma=load_root(left,seed); b,mb=load_root(right,seed)
    out=compare_stages(a,b,STAGES,atol,rtol)
    if any(x['stage']=='identity' and x['status']!='exact' for x in out['tensors']): raise ValueError('cross-run row/label identity mismatch')
    x,y=selection(a,ma['root']),selection(b,mb['root'])
    dh=(y['held']['adaptive']-x['held']['adaptive'])*100/128
    ds=(y['held'][y['selected']]-x['held'][x['selected']])*100/128
    same= x['selected']
    out.update(root=seed,source_sha256=SOURCE,raw_file_hash_equal=ma['raw_sha256']==mb['raw_sha256'],
        left=x,right=y,adaptive_change_pp=dh,selected_static_change_pp=ds,effect_change_pp=dh-ds,
        fixed_left_choice_effect_change_pp=(y['held']['adaptive']-y['held'][same]-x['held']['adaptive']+x['held'][same])*100/128,
        model_hash_equal={k:ma['root'][k]==mb['root'][k] for k in ('teacher_sha256','initial_lens_sha256','frozen_lens_sha256')},
        fit_hash_equal={k:ma['root']['fits'][k]['weight_sha256']==mb['root']['fits'][k]['weight_sha256'] for k in ('constant','adaptive')},
        environment_differences={k:[ma['environment'].get(k),mb['environment'].get(k)] for k in sorted(ma['environment'].keys()|mb['environment'].keys()) if ma['environment'].get(k)!=mb['environment'].get(k)},
        scope='exposed numerical diagnostic',confirmation_authorized=False)
    out['same_host_exact']=out['valid'] and out['exact'] and out['raw_file_hash_equal'] and not out['environment_differences'] and all(out['model_hash_equal'].values()) and all(out['fit_hash_equal'].values()) and stable_receipt(ma['root'])==stable_receipt(mb['root'])
    return out


class Capture:
    """Opt-in snapshots for an externally supervised runner; never launches a run."""
    def __init__(self): self.arrays={}
    def add(self,stage,**values):
        for name,v in values.items():
            key=stage+'/'+name
            if key in self.arrays: raise ValueError('duplicate capture '+key)
            if hasattr(v,'detach'): v=v.detach().cpu().numpy()
            self.arrays[key]=np.array(v,copy=True)
    def model(self,stage,module,optimizer=None):
        self.add(stage,**{'weight.'+k:v for k,v in module.state_dict().items()})
        if optimizer is not None:
            for k,p in module.named_parameters():
                if p.grad is not None: self.add(stage,**{'grad.'+k:p.grad})
                for name,v in optimizer.state.get(p,{}).items():
                    if hasattr(v,'detach'): self.add(stage,**{'opt.'+k+'.'+name:v})
    def watch(self,stage,module,optimizer,steps):
        count=0; steps=set(steps)
        def after(opt,args,kwargs):
            nonlocal count
            count+=1
            if count in steps: self.model(stage+f'/{count:03d}',module,opt)
        return optimizer.register_step_post_hook(after)
    def save(self,path,seed,environment,source_sha256,required_stages):
        if environment.get('sha256')!=json_hash(environment.get('settings')): raise ValueError('invalid environment fingerprint')
        if source_sha256!=SOURCE or seed not in ROOTS or not self.arrays: raise ValueError('unregistered/empty capture')
        stages=sorted({k.rsplit('/',1)[0] for k in self.arrays})
        if stages!=sorted(set(required_stages)): raise ValueError('capture stage plan mismatch')
        p=Path(path); marker=p.with_suffix('.json')
        if p.exists() or marker.exists(): raise FileExistsError(p)
        with p.open('xb') as f: np.savez(f,**self.arrays)
        marker.write_text(json.dumps(dict(seed=seed,source=PIN,source_sha256=source_sha256,sha256=sha(p),environment=environment,keys=sorted(self.arrays),required_stages=stages),indent=2)+'\n')


def diff_settings(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return {k:v for key in sorted(a.keys()|b.keys()) for k,v in diff_settings(a.get(key),b.get(key),prefix+key+'.').items()}
    return {} if a==b else {prefix.rstrip('.'):[a,b]}


def compare_captures(left,right,atol=1e-6,rtol=1e-5):
    arrays=[]; metas=[]
    for path in (left,right):
        p=Path(path); m=json.loads(p.with_suffix('.json').read_text())
        if m['environment'].get('sha256')!=json_hash(m['environment'].get('settings')): raise ValueError('invalid environment fingerprint')
        if m['seed'] not in ROOTS or m['source']!=PIN or m['source_sha256']!=SOURCE or m['sha256']!=sha(p): raise ValueError('capture provenance mismatch')
        with np.load(p,allow_pickle=False) as z: a={k:z[k] for k in z.files}
        if sorted(a)!=m['keys'] or not a or sorted({k.rsplit('/',1)[0] for k in a})!=m['required_stages']: raise ValueError('capture roster mismatch')
        arrays.append(a); metas.append(m)
    if metas[0]['seed']!=metas[1]['seed'] or metas[0]['required_stages']!=metas[1]['required_stages']: raise ValueError('capture root mismatch')
    keys=sorted(arrays[0].keys()|arrays[1].keys())
    out=compare_stages(*arrays,[(k.rsplit('/',1)[0],[k]) for k in keys],atol,rtol)
    out.update(root=metas[0]['seed'],environment_equal=metas[0]['environment']==metas[1]['environment'],environment_differences=diff_settings(metas[0]['environment'],metas[1]['environment']),scope='exposed numerical diagnostic',confirmation_authorized=False)
    out['same_host_exact']=out['valid'] and out['exact'] and out['environment_equal']
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('archive','capture'):
        q=sub.add_parser(mode); q.add_argument('left'); q.add_argument('right'); q.add_argument('--atol',type=float,default=1e-6); q.add_argument('--rtol',type=float,default=1e-5); q.add_argument('--same-host',action='store_true'); q.add_argument('--out',type=Path)
        if mode=='archive': q.add_argument('--root',type=int,choices=ROOTS,default=1262410)
    q=sub.add_parser('fingerprint'); q.add_argument('--receipt-env',type=Path); q.add_argument('--torch',action='store_true'); q.add_argument('--out',type=Path)
    a=p.parse_args()
    try:
        if a.mode=='fingerprint':
            t=__import__('torch') if a.torch else None
            env=json.loads(a.receipt_env.read_text()) if a.receipt_env else None
            result=fingerprint(t,env); code=0
        else:
            result=compare_roots(a.left,a.right,a.root,a.atol,a.rtol) if a.mode=='archive' else compare_captures(a.left,a.right,a.atol,a.rtol)
            code=1 if not result['valid'] else 2 if a.same_host and not result['same_host_exact'] else 0
        output=json.dumps(result,indent=2,allow_nan=False)+'\n'
    except (ValueError,KeyError,TypeError,OSError) as e:
        output=json.dumps(dict(error=str(e),scope='diagnostic failed',confirmation_authorized=False),indent=2)+'\n'; code=1
    if a.out:
        with a.out.open('x') as f: f.write(output)
    else: print(output,end='')
    return code


if __name__=='__main__': raise SystemExit(main())
