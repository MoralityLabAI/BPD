"""Freeze two preregistered metadata-only families; fetch source, not weights."""
import hashlib,json,os,urllib.request
from pathlib import Path
REV='753d61104116eefc8ffc977327b441ee0c8d599f'
EXPECTED={14:('facebook/wav2vec2-base','Wav2Vec2ForPreTraining'),15:('openai/clip-vit-base-patch32','CLIPModel')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def main():
    import argparse,torch,transformers
    from transformers import AutoConfig,AutoTokenizer
    from research.bpd_foundations.overnight3050.collect_pairs import PROMPT,parse,validate_qwen_tokenizer
    from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';torch.set_num_threads(2)
    inspected=json.loads((a.base/'family-schema/schema-receipt.json').read_text(encoding='utf8'))
    fetched=json.loads((a.base/'family-evidence/download-receipt.json').read_text(encoding='utf8'))
    index_path=a.base/'inputs/theta/preprocessing/lape_index.json'
    if sha(index_path)!=inspected['index_sha256']:raise ValueError('index differs from original screening')
    index=set(json.loads(index_path.read_text(encoding='utf8')))
    old=json.loads((a.base/'family-frozen/layers.json').read_text(encoding='utf8'));oldkeys=set(parse(old)[0].tolist())
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'evidence').mkdir();rows=[];entries=[];audits=[]
    for number,(model,arch) in EXPECTED.items():
        info=fetched[number];rec=inspected['candidate_results'][number]
        if info['model']!=model or rec['model']!=model or rec['architecture']!=arch or rec['status']!='ok':raise ValueError('candidate evidence mismatch')
        config=a.base/f'family-evidence/{number:02d}/config.json';raw=config.read_bytes()
        blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if blob!=info['publisher_git_blob'] or sha(config)!=info['sha256']:raise ValueError('publisher config mismatch')
        conf=AutoConfig.from_pretrained(str(config.parent.resolve()),local_files_only=True,trust_remote_code=False)
        cls=getattr(transformers,arch)
        if conf.architectures[0]!=arch or cls.__module__!=rec['module']:raise ValueError('architecture mismatch')
        local_source=Path(__import__(cls.__module__,fromlist=['__file__']).__file__)
        source_url=f"https://raw.githubusercontent.com/huggingface/transformers/{REV}/src/{cls.__module__.replace('.','/')}.py"
        req=urllib.request.Request(source_url,headers={'User-Agent':'BPD-family-schema-audit/1.0'})
        with urllib.request.urlopen(req,timeout=45) as response:official=response.read()
        if hashlib.sha256(official).hexdigest()!=rec['source_sha256'] or sha(local_source)!=rec['source_sha256']:raise ValueError('implementation source mismatch')
        with torch.device('meta'):model_obj=cls(conf)
        tensors={k:tuple(v.shape) for k,v in model_obj.state_dict().items() if v.is_floating_point() and v.numel()}
        selected=json.loads((a.base/f'family-schema/{number:02d}-eligible.json').read_text(encoding='utf8'))[:32]
        if len(selected)!=32:raise ValueError('short eligible list')
        canonical=[f"name: {x['key']}, shape: {tuple(x['shape'])}" for x in selected]
        if canonical!=sorted(canonical) or set(canonical)&oldkeys or any(k not in index for k in canonical):raise ValueError('selection is not disjoint store metadata')
        if any(tensors.get(x['key'])!=tuple(x['shape']) for x in selected):raise ValueError('selected schema mismatch')
        family=f'family-{number:02d}';source=a.out/f'evidence/{family}-config.json';source.write_bytes(raw)
        impl=a.out/f'evidence/{family}-modeling.py';impl.write_bytes(official)
        schema=a.out/f'evidence/{family}-tensors.json';dump(schema,{'schema_version':1,'architecture_id':arch,'tensors':selected})
        rows.extend(dict(**x,family=family,split='dev') for x in selected)
        entries.append(dict(family=family,split='dev',architecture_id=arch,auditor='publisher-blob-and-meta-schema-replay',
            source_url=f"https://huggingface.co/{model}/resolve/{info['revision']}/config.json",source_revision=info['revision'],
            source_file=source.relative_to(a.out).as_posix(),source_sha256=sha(source),
            tensor_manifest=schema.relative_to(a.out).as_posix(),tensor_manifest_sha256=sha(schema)))
        audits.append({'family':family,'publisher_model':model,'publisher_revision':info['revision'],'publisher_git_blob':blob,
                       'implementation_url':source_url,'implementation_sha256':sha(impl),'selected':32})
        del model_obj
    metadata=a.out/'layers.json';dump(metadata,rows);keys,_,_=parse(rows)
    prov=a.out/'family-provenance.json';dump(prov,{'schema_version':1,'metadata_sha256':sha(metadata),'families':entries})
    verified=verify_family_provenance(metadata,prov)
    tok=AutoTokenizer.from_pretrained(str((a.base/'inputs/qwen').resolve()),local_files_only=True,padding_side='left',trust_remote_code=False)
    validate_qwen_tokenizer(tok);lengths=[len(tok(PROMPT+k,truncation=False)['input_ids']) for k in keys]
    if max(lengths)>256:raise ValueError('metadata prompt exceeds limit')
    dump(a.out/'freeze-receipt.json',{'families':audits,'verified_provenance':verified,'metadata_sha256':sha(metadata),
        'family_provenance_sha256':sha(prov),'original_metadata_sha256':sha(a.base/'family-frozen/layers.json'),
        'index_sha256':sha(index_path),'min_tokens':min(lengths),'max_tokens':max(lengths),'source_sha256':sha(Path(__file__))})
    print(json.dumps({'families':len(entries),'rows':len(rows),'min_tokens':min(lengths),'max_tokens':max(lengths)}),flush=True)
if __name__=='__main__':main()
