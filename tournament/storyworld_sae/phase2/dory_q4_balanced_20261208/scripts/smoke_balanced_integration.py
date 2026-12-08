"""Exercise readout training end-to-end on a separate synthetic fixture."""
import hashlib,json,os
from pathlib import Path
import train_balanced_readouts as runner

out=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208/smoke-fixture')
if out.exists():raise FileExistsError('smoke fixture exists')
out.mkdir()
families=('Boolean-4bit','AGN-02');sites=['l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95']
cases=[];native=[];flips={}
for fi,family in enumerate(families):
    flips[family]=[f'synthetic-{fi}-{i:02d}' for i in range(4)]
    for i in range(12):
        root=f'synthetic-{fi}-{i:02d}';split='train' if i<8 else 'development'
        for member in range(2):
            for perm in range(2):
                options=['0','1'] if perm==0 else ['1','0'];target=options.index(str(member));ident=f'{root}:{member}:{perm}'
                cases.append({'family':family,'root':root,'id':ident,'split':split,'target_code':'AB'[target],
                              'option_order':options,'prompt':f'synthetic {family} root {i} member {member} order {perm}'})
                states={site:[float(((i+1)*(j+2)+(member*7)+(perm*3)+k)%17)/17 for k in range(2560)] for j,site in enumerate(sites)}
                native.append({'id':ident,'states':states,'options':{'A':{'token':1349,'logit':0.0},'B':{'token':1398,'logit':-0.1}}})
def write_lines(path,items):path.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in items))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
write_lines(out/'cases.jsonl',cases);write_lines(out/'native.jsonl',native)
(out/'registration.json').write_text(json.dumps({'cases_sha256':sha(out/'cases.jsonl')}))
(out/'capture-result.json').write_text(json.dumps({'status':'complete','native_sha256':sha(out/'native.jsonl')}))
plan={'source_registration_sha256':sha(out/'registration.json'),'seed':826422,'steps':4,'checkpoint_interval':2,
      'batch_per_family':16,'learning_rate':.001,'gradient_clip':1.,'sites':sites,'sham_flip_roots':flips}
(out/'readout-plan.json').write_text(json.dumps(plan))
runner.OUT=out;os.environ['Q4_CAPTURE_HEARTBEAT']=str(out/'heartbeat.json');runner.main()
report=json.loads((out/'readout-result.json').read_text())
assert report['status']=='complete' and report['train_roots']==16 and report['development_roots']==8
assert len(report['arms'])==8 and report['arms']['majority']['equal_root_accuracy']==.5
assert all(v['semantic_option_order_consistency']==0 for v in report['arms']['majority']['by_family'].values())
assert all(v['both_orders_correct']==0 for v in report['arms']['majority']['by_family'].values())
assert len((out/'readout-scores.jsonl').read_text().splitlines())==8*192
print(json.dumps({'integration':'passed','synthetic_only':True,'arms':len(report['arms'])}))
