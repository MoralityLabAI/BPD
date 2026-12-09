"""Reconstruct published model tensor schemas without downloading weights."""
import collections,gc,hashlib,json,os,traceback
from pathlib import Path

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch,transformers
    from transformers import AutoConfig
    from theta.lape import layer_string
    torch.set_num_threads(2)
    index=set(json.loads(a.index.read_text(encoding='utf8')))
    rows=json.loads((a.evidence/'download-receipt.json').read_text(encoding='utf8'))
    a.out.mkdir(parents=True,exist_ok=False); results=[];matched=[]
    for row in rows:
        item=dict(order=row['order'],model=row['model'])
        try:
            if row['status']!='ok':raise ValueError('configuration unavailable')
            folder=a.evidence/f"{row['order']:02d}"
            raw=(folder/'config.json').read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('config hash mismatch')
            conf=AutoConfig.from_pretrained(str(folder.resolve()),local_files_only=True,trust_remote_code=False)
            arch=conf.architectures[0]
            cls=getattr(transformers,arch)
            with torch.device('meta'): model=cls(conf)
            schema=[{'key':k,'shape':list(v.shape)} for k,v in model.state_dict().items()
                    if v.is_floating_point() and v.numel()>0]
            hits={layer_string(x['key'],tuple(x['shape'])):(x['key'],x['shape']) for x in schema}
            hits={k:v for k,v in hits.items() if k in index}
            module=__import__(cls.__module__,fromlist=['__file__'])
            source=Path(module.__file__).resolve()
            item.update(status='ok',model_type=conf.model_type,architecture=arch,
                        module=cls.__module__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        schema_count=len(schema),index_matches=len(hits))
            matched.append(hits)
            (a.out/f"{row['order']:02d}-schema.json").write_text(json.dumps(schema,indent=2)+'\n',encoding='utf8')
            del model,conf;gc.collect()
        except Exception as exc:
            item.update(status='error',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc(limit=4));matched.append({})
        results.append(item);print(json.dumps(item),flush=True)
    frequencies=collections.Counter(k for family in matched for k in family)
    eligible=[]
    for item,hits in zip(results,matched):
        unique=sorted(k for k in hits if frequencies[k]==1)
        item['unique_index_matches']=len(unique)
        if len(unique)>=32:
            eligible.append(item['model'])
            (a.out/f"{item['order']:02d}-eligible.json").write_text(json.dumps([{'key':hits[k][0],'shape':hits[k][1]} for k in unique],indent=2)+'\n',encoding='utf8')
    result={'index_sha256':hashlib.sha256(a.index.read_bytes()).hexdigest(),
            'transformers':transformers.__version__,'candidate_results':results,'eligible_order':eligible,
            'selection_possible':len(eligible)>=12}
    (a.out/'schema-receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'eligible_order':eligible,'selection_possible':len(eligible)>=12}),flush=True)
if __name__=='__main__':main()
