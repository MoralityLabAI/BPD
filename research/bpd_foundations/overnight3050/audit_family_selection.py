"""Independently recheck frozen family schemas, source bytes and prompts."""
import hashlib,importlib,json,os,subprocess
from collections import Counter
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import argparse,torch,transformers
    from transformers import AutoConfig,AutoTokenizer
    from research.bpd_foundations.overnight3050.collect_pairs import PROMPT,parse,validate_qwen_tokenizer
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--qwen',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';torch.set_num_threads(2)
    frozen=a.base/'family-frozen';rows=json.loads((frozen/'layers.json').read_text(encoding='utf8'))
    schema=json.loads((a.base/'family-schema/schema-receipt.json').read_text(encoding='utf8'))
    downloads=json.loads((a.base/'family-evidence/download-receipt.json').read_text(encoding='utf8'))
    provenance=json.loads((frozen/'family-provenance.json').read_text(encoding='utf8'))
    source_audit=json.loads((a.base/'family-sources/source-audit.json').read_text(encoding='utf8'))
    index=set(json.loads((a.base/'inputs/theta/preprocessing/lape_index.json').read_text(encoding='utf8')))
    hitsets=[]
    for info,rec in zip(downloads,schema['candidate_results']):
        if rec['status']!='ok':hitsets.append(set());continue
        configfile=a.base/f"family-evidence/{info['order']:02d}/config.json";raw=configfile.read_bytes()
        blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        assert sha(configfile)==info['sha256'] and blob==info['publisher_git_blob']
        config=AutoConfig.from_pretrained(str(configfile.parent.resolve()),local_files_only=True,trust_remote_code=False)
        cls=getattr(transformers,config.architectures[0])
        with torch.device('meta'): model=cls(config)
        current={f'name: {k}, shape: {tuple(v.shape)}' for k,v in model.state_dict().items() if v.is_floating_point() and v.numel()>0}
        hitsets.append(current.intersection(index));del model
    frequency=Counter(x for hits in hitsets for x in hits)
    eligible=[downloads[i]['model'] for i,hits in enumerate(hitsets) if sum(frequency[x]==1 for x in hits)>=32]
    assert eligible==schema['eligible_order'] and len(eligible)>=12
    for i,model_name in enumerate(eligible[:12]):
        info=next(x for x in downloads if x['model']==model_name);order=info['order'];family=f'family-{order:02d}'
        selected=sorted(x for x in hitsets[order] if frequency[x]==1)[:32]
        actual=[f"name: {r['key']}, shape: {tuple(r['shape'])}" for r in rows if r['family']==family]
        assert actual==selected and all(r['split']==('fit' if i<8 else 'dev') for r in rows if r['family']==family)
        rec=next(x for x in source_audit if x['model']==model_name);module=importlib.import_module(rec['module'])
        saved=frozen/f'evidence/{family}-modeling.py'
        assert sha(saved)==rec['sha256']==sha(Path(module.__file__)) and rec['identical']
        entry=next(x for x in provenance['families'] if x['family']==family)
        assert sha(frozen/entry['source_file'])==info['sha256'] and entry['source_revision']==info['revision']
    for family,path in [('native-rlt-lens',a.base.parent/'theta-export/base.pt'),('native-trm',frozen/'states/trm.pt')]:
        state=torch.load(path,weights_only=True,map_location='cpu')
        actual={k:tuple(v.shape) for k,v in state.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel()}
        expected={r['key']:tuple(r['shape']) for r in rows if r['family']==family}
        assert actual==expected
        entry=next(x for x in provenance['families'] if x['family']==family)
        raw=subprocess.check_output(['git','show',entry['source_revision']+':'+entry['source_url'].split(entry['source_revision']+'/')[1]])
        assert hashlib.sha256(raw).hexdigest()==entry['source_sha256']==sha(frozen/entry['source_file'])
    keys,_,splits=parse(rows)
    tok=AutoTokenizer.from_pretrained(str(a.qwen.resolve()),local_files_only=True,padding_side='left',trust_remote_code=False)
    validate_qwen_tokenizer(tok);lengths=[len(tok(PROMPT+k,truncation=False)['input_ids']) for k in keys]
    assert max(lengths)<=256
    result={'passed':True,'method':'reconstructed all eligible state schemas on meta device; independently reselected first unique store-index hits; verified publisher Git blobs, implementation bytes, native states, and tokenizer lengths',
            'metadata_sha256':sha(frozen/'layers.json'),'provenance_sha256':sha(frozen/'family-provenance.json'),
            'fit_families':8,'dev_families':4,'fit_pairs':int(sum(s=='fit' for s in splits)),
            'dev_pairs':int(sum(s=='dev' for s in splits)),'custom':int(sum(s=='custom' for s in splits)),
            'prompt_min_tokens':min(lengths),'prompt_max_tokens':max(lengths),'eligible_order':eligible}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
