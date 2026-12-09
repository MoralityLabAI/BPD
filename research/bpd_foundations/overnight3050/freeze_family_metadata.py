"""Freeze metadata-only family selection and existing native state schemas."""
import hashlib,json,shutil,subprocess
from pathlib import Path

REV='6f7cd8abdf2657ec2d6f881a4db2fce307ccad6b'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8')
def main():
    import argparse,torch
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--export',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    from research.bpd_foundations.rlt_gpu01.gym import teacher,digest
    from research.bpd_foundations.overnight3050.collect_pairs import parse
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    inspected=json.loads((a.base/'family-schema/schema-receipt.json').read_text(encoding='utf8'))
    fetched=json.loads((a.base/'family-evidence/download-receipt.json').read_text(encoding='utf8'))
    source_audit=json.loads((a.base/'family-sources/source-audit.json').read_text(encoding='utf8'))
    selected=inspected['eligible_order'][:12]
    if len(selected)!=12 or not all(z['identical'] for z in source_audit) or {z['model'] for z in source_audit}!=set(selected):raise ValueError('family/source prerequisites')
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'evidence').mkdir();(a.out/'states').mkdir()
    rows=[];entries=[]
    for i,model in enumerate(selected):
        info=next(x for x in fetched if x['model']==model)
        inspect=next(x for x in inspected['candidate_results'] if x['model']==model)
        number=info['order'];family=f"family-{number:02d}";split='fit' if i<8 else 'dev'
        picked=json.loads((a.base/f'family-schema/{number:02d}-eligible.json').read_text(encoding='utf8'))[:32]
        if len(picked)!=32:raise ValueError('too few selected tensors')
        config=a.out/f'evidence/{family}-config.json';shutil.copyfile(a.base/f'family-evidence/{number:02d}/config.json',config)
        if sha(config)!=info['sha256']:raise ValueError('publisher config hash mismatch')
        shutil.copyfile(a.base/f'family-sources/{number:02d}-modeling.py',a.out/f'evidence/{family}-modeling.py')
        arch=inspect['architecture'];schema=a.out/f'evidence/{family}-tensors.json'
        dump(schema,{'schema_version':1,'architecture_id':arch,'tensors':picked})
        rows.extend(dict(**x,family=family,split=split) for x in picked)
        entries.append(dict(family=family,split=split,architecture_id=arch,auditor='source-and-meta-schema-audit',
            source_url=f"https://huggingface.co/{model}/resolve/{info['revision']}/config.json",source_revision=info['revision'],
            source_file=config.relative_to(a.out).as_posix(),source_sha256=sha(config),
            tensor_manifest=schema.relative_to(a.out).as_posix(),tensor_manifest_sha256=sha(schema)))
    export=json.loads((a.export/'export.json').read_text(encoding='utf8'))
    if sha(a.export/'base.pt')!=export['base_sha256']:raise ValueError('lens export hash mismatch')
    m,*_=teacher(1261801,128)
    expected=next(x['teacher_sha256'] for x in export['roots'] if x['seed']==1261801 and x['group']=='fit')
    if digest(m)!=expected:raise ValueError('reconstructed TRM differs from registered root')
    native=[('native-rlt-lens',a.export/'base.pt','research/bpd_foundations/rlt01/lens.py'),
            ('native-trm',a.out/'states/trm.pt','mechinterp/loopscope02/scripts/trm_sudoku.py')]
    torch.save({k:v.detach().cpu().clone() for k,v in m.state_dict().items()},native[1][1]);del m
    for family,state_path,source_path in native:
        state=torch.load(state_path,weights_only=True,map_location='cpu')
        tensors=[{'key':k,'shape':list(v.shape)} for k,v in sorted(state.items()) if torch.is_tensor(v) and v.is_floating_point() and v.numel()]
        source=a.out/f'evidence/{family}-source.py'
        source.write_bytes(subprocess.check_output(['git','show',f'{REV}:{source_path}']))
        schema=a.out/f'evidence/{family}-tensors.json';dump(schema,{'schema_version':1,'architecture_id':family,'tensors':tensors})
        rows.extend(dict(**x,family=family,split='custom') for x in tensors)
        entries.append(dict(family=family,split='custom',architecture_id=family,auditor='native-state-source-audit',
            source_url=f'https://github.com/MoralityLabAI/BPD/blob/{REV}/{source_path}',source_revision=REV,
            source_file=source.relative_to(a.out).as_posix(),source_sha256=sha(source),
            tensor_manifest=schema.relative_to(a.out).as_posix(),tensor_manifest_sha256=sha(schema)))
    metadata=a.out/'layers.json';dump(metadata,rows);parse(rows)
    provenance=a.out/'family-provenance.json';dump(provenance,{'schema_version':1,'metadata_sha256':sha(metadata),'families':entries})
    verified=verify_family_provenance(metadata,provenance)
    dump(a.out/'freeze-receipt.json',{'selected_models':selected,'n_rows':len(rows),'metadata_sha256':sha(metadata),
         'provenance_sha256':sha(provenance),'native_states':{n:{'path':str(s),'sha256':sha(s)} for n,s,_ in native},
         'trm_root':1261801,'trm_teacher_digest':expected,'verification':verified})
    print(json.dumps({'selected_models':selected,'n_rows':len(rows),'verified':True}),flush=True)
if __name__=='__main__':main()
