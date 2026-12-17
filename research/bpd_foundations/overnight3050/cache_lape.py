"""Build source-bound FP32 LAPE dictionaries and matched conditioning controls."""
import argparse,json,math,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import torch
from research.bpd_foundations.overnight3050.collect_pairs import parse,calibration_keys,keys_hash,validate_parity_receipt
from research.bpd_foundations.overnight3050.lape_bridge import unit,analyze
from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
from research.bpd_foundations.theta01.probe import sha_stream

ARMS=('direct','translated','shuffled_correspondence','mean','shuffled_key')

def build_vectors(small, coef, bias, shuffled_coef, shuffled_bias, mean, family):
    """Transform only custom metadata embeddings; no development labels enter."""
    x=unit(small);n=len(x);family=np.asarray(family)
    if x.shape!=(n,512) or family.shape!=(n,) or family.dtype.kind!='U' or any(not f.strip() for f in family):
        raise ValueError('invalid custom vectors or family metadata')
    coef,bias,shuffled_coef,shuffled_bias,mean=map(np.asarray,(coef,bias,shuffled_coef,shuffled_bias,mean))
    if (coef.shape!=(512,512) or shuffled_coef.shape!=(512,512) or
        bias.shape!=(512,) or shuffled_bias.shape!=(512,) or mean.shape!=(512,) or
        not all(np.isfinite(a).all() for a in (coef,bias,shuffled_coef,shuffled_bias,mean))):
        raise ValueError('invalid bridge arrays')
    direct=x;translated=unit(x@coef+bias);shuffled=unit(x@shuffled_coef+shuffled_bias)
    average=np.repeat(unit(mean[None]),n,axis=0)
    shuffled_key=np.zeros_like(translated);mapping={};available={}
    rng=np.random.default_rng(305002)
    for name in sorted(set(family.tolist())):
        ix=np.flatnonzero(family==name)
        if len(ix)<2:
            available[name]=False
            continue
        cycle=ix[rng.permutation(len(ix))]
        source=np.roll(cycle,1)
        shuffled_key[cycle]=translated[source]
        mapping.update({int(k):int(v) for k,v in zip(cycle,source)})
        available[name]=True
    arrays=dict(direct=direct,translated=translated,shuffled_correspondence=shuffled,mean=average,shuffled_key=shuffled_key)
    return {k:v.astype(np.float32) for k,v in arrays.items()},mapping,available

def check_lineage(metadata, collector, pairs, custom, bridge_dir, qwen_manifest, store_manifest, parity_receipt, family_provenance):
    rows=json.loads(metadata.read_text(encoding='utf8'))
    keys,family,split=parse(rows)
    rec=json.loads(collector.read_text(encoding='utf8'))
    bridge_report=json.loads((bridge_dir/'report.json').read_text(encoding='utf8'))
    expected={'manifest_sha256':metadata,'qwen_manifest_sha256':qwen_manifest,
              'store_manifest_sha256':store_manifest,'parity_receipt_sha256':parity_receipt,
              'family_provenance_sha256':family_provenance}
    for name,path in expected.items():
        if rec.get(name)!=sha_stream(path):raise ValueError('collector lineage mismatch: '+name)
    if rec.get('source_sha256')!=sha_stream(Path(__file__).with_name('collect_pairs.py')):
        raise ValueError('collector source mismatch')
    if rec.get('architecture_provenance_source_sha256')!=sha_stream(Path(__file__).with_name('architecture_provenance.py')):
        raise ValueError('architecture provenance source mismatch')
    if rec.get('architecture_provenance')!=verify_family_provenance(metadata,family_provenance):
        raise ValueError('collector architecture provenance mismatch')
    device=rec.get('device')
    if device not in ('cpu','cuda'):raise ValueError('invalid collector device')
    validate_parity_receipt(json.loads(parity_receipt.read_text(encoding='utf8')),sha_stream(metadata),
                            sha_stream(qwen_manifest),keys_hash(calibration_keys(keys,split)),
                            sha_stream(Path(__file__).with_name('qwen_parity.py')),
                            sha_stream(Path(__file__).with_name('collect_pairs.py')),device)
    if rec.get('outputs',{}).get('pairs.npz')!=sha_stream(pairs) or rec.get('outputs',{}).get('custom.npz')!=sha_stream(custom):
        raise ValueError('collector output hash mismatch')
    if bridge_report.get('source_sha256')!=sha_stream(Path(__file__).with_name('lape_bridge.py')):
        raise ValueError('bridge source mismatch')
    if bridge_report.get('input_sha256')!=sha_stream(pairs) or bridge_report.get('bridge_sha256')!=sha_stream(bridge_dir/'bridge.npz'):
        raise ValueError('bridge input or output hash mismatch')
    scores=bridge_report.get('scores',{})
    if not all(isinstance(scores.get(k),(int,float)) and math.isfinite(scores[k]) for k in ('ridge','raw','mean','shuffled')):
        raise ValueError('invalid bridge scores')
    gate=scores['ridge']-max(scores[k] for k in ('raw','mean','shuffled'))>=.05
    if bridge_report.get('geometry_gate') is not gate:
        raise ValueError('bridge gate mismatch')
    is_custom=split=='custom';paired=~is_custom
    with np.load(pairs,allow_pickle=False) as z:
        if (not np.array_equal(z['keys'],keys[paired]) or not np.array_equal(z['family'],family[paired]) or
            not np.array_equal(z['split'],split[paired]) or z['small'].shape!=(int(paired.sum()),512) or
            z['target'].shape!=(int(paired.sum()),512)):
            raise ValueError('paired metadata mismatch')
        _,_,replayed,models=analyze(z['small'],z['target'],z['keys'],z['family'],z['split'],return_models=True)
    for name in ('fit_pairs','dev_pairs','fit_families','dev_families'):
        if bridge_report.get(name)!=replayed[name]:raise ValueError('bridge cohort mismatch: '+name)
    for name in ('ridge','raw','mean','shuffled'):
        if not math.isclose(scores[name],replayed['scores'][name],rel_tol=1e-6,abs_tol=1e-8):
            raise ValueError('bridge score replay mismatch: '+name)
    with np.load(bridge_dir/'bridge.npz',allow_pickle=False) as z:
        for name,value in models.items():
            if name not in z or z[name].shape!=value.shape or not np.allclose(z[name],value,rtol=1e-6,atol=1e-8):
                raise ValueError('bridge parameter replay mismatch: '+name)
    custom_rows=[r for r in rows if r['split']=='custom']
    with np.load(custom,allow_pickle=False) as z:
        if (not np.array_equal(z['keys'],keys[is_custom]) or not np.array_equal(z['family'],family[is_custom]) or
            not np.array_equal(z['tensor_keys'],np.array([r['key'] for r in custom_rows]))):
            raise ValueError('custom metadata mismatch')
        small=z['small'].copy();families=z['family'].copy();tensor_keys=z['tensor_keys'].copy()
    if not len(custom_rows):raise ValueError('no custom tensors')
    if (bridge_report.get('fit_pairs',0)<256 or bridge_report.get('dev_pairs',0)<128 or
        bridge_report.get('fit_families',0)<8 or bridge_report.get('dev_families',0)<4):
        raise ValueError('registered cohort minimum unmet')
    return custom_rows,small,families,tensor_keys,gate

def validate_states(rows, state_paths):
    families=sorted({r['family'] for r in rows})
    if set(state_paths)!=set(families):raise ValueError('one native state dictionary required for each custom family')
    state_hashes={}
    for family in families:
        path,expected_hash=state_paths[family]
        if len(expected_hash)!=64 or any(c not in '0123456789abcdef' for c in expected_hash) or sha_stream(path)!=expected_hash:
            raise ValueError('native state hash mismatch: '+family)
        state=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(state,dict):raise ValueError('expected a raw state dictionary')
        expected={r['key']:tuple(r['shape']) for r in rows if r['family']==family}
        if len(expected)!=sum(r['family']==family for r in rows):raise ValueError('duplicate tensor key within family')
        actual={k:tuple(v.shape) for k,v in state.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel()}
        if expected!=actual:raise ValueError('native state schema mismatch: '+family)
        state_hashes[family]=sha_stream(path)
    return state_hashes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('metadata','collector-receipt','pairs','custom','bridge-dir','qwen-manifest','store-manifest','parity-receipt','family-provenance','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--state',nargs=3,action='append',required=True,metavar=('FAMILY','STATE_PT','SHA256'))
    a=p.parse_args()
    state_paths={}
    for family,path,expected_hash in a.state:
        if family in state_paths:raise ValueError('duplicate state family')
        state_paths[family]=(Path(path),expected_hash)
    rows,small,family,tensor_keys,gate=check_lineage(a.metadata,a.collector_receipt,a.pairs,a.custom,a.bridge_dir,
                                                     a.qwen_manifest,a.store_manifest,a.parity_receipt,a.family_provenance)
    state_hashes=validate_states(rows,state_paths)
    with np.load(a.bridge_dir/'bridge.npz',allow_pickle=False) as z:
        arrays,mapping,available=build_vectors(small,z['coef'],z['bias'],z['coef_shuffled'],z['bias_shuffled'],z['mean'],family)
    a.out.mkdir(parents=True,exist_ok=False)
    outputs={}
    for number,name in enumerate(sorted(set(family.tolist()))):
        idx=np.flatnonzero(family==name);directory=a.out/('family-%03d'%number);directory.mkdir()
        files={}
        for arm in ARMS:
            if arm=='shuffled_key' and not available[name]:
                files[arm]=None
                continue
            values={str(tensor_keys[i]):torch.from_numpy(arrays[arm][i].copy()) for i in idx}
            path=directory/(arm+'.pt');torch.save(values,path)
            files[arm]={'path':path.relative_to(a.out).as_posix(),'sha256':sha_stream(path)}
        outputs[name]={'state_sha256':state_hashes[name],'n_tensors':len(idx),'files':files,
                       'shuffled_key_sources':{str(tensor_keys[i]):str(tensor_keys[mapping[int(i)]]) for i in idx} if available[name] else None}
    receipt={'evidence':'conditioning vectors only; no behavioral or Theta result',
             'dtype':'float32','dimension':512,'alignment_gate_passed':gate,
             'translated_arm_scope':'alignment gate met; independently audit architecture provenance and Theta gates' if gate else 'diagnostic only',
             'metadata_sha256':sha_stream(a.metadata),'collector_receipt_sha256':sha_stream(a.collector_receipt),
             'pairs_sha256':sha_stream(a.pairs),'custom_sha256':sha_stream(a.custom),
             'bridge_report_sha256':sha_stream(a.bridge_dir/'report.json'),
             'bridge_sha256':sha_stream(a.bridge_dir/'bridge.npz'),'qwen_manifest_sha256':sha_stream(a.qwen_manifest),
             'store_manifest_sha256':sha_stream(a.store_manifest),'parity_receipt_sha256':sha_stream(a.parity_receipt),
             'family_provenance_sha256':sha_stream(a.family_provenance),
             'source_sha256':sha_stream(Path(__file__)),'families':outputs}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps({'families':len(outputs),'alignment_gate_passed':gate}))
if __name__=='__main__':main()
