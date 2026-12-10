"""Independently reconcile saved native writes, bridge fits and held-out replay."""
from pathlib import Path
import hashlib,itertools,json,sys
import numpy as np
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(root/'work/fdn07-checkout'));sys.path.insert(0,str(root/'work'))
import research.bpd_foundations.fdn07.consistency as gym
from trained_dory_bridge_model import ReturnBridge

out=Path('D:/Codex/fdn07-trained-dory-bridge-20261208');spec=json.loads((out/'registration.json').read_text());r=json.loads((out/'results.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert r['status']=='complete' and (out/'run.exit').read_text().strip()=='0'
for key,path in [('native_raw_sha256','dory-responses.jsonl'),('requests_sha256','dory-requests.jsonl'),
                 ('projections_sha256','projections.npz'),('training_features_sha256','train-features.npz'),('bridge_weights_sha256','bridges.pt')]:
    assert sha(out/path)==r[key]
requests=[json.loads(x) for x in (out/'dory-requests.jsonl').read_text().splitlines()]
answers={}
with (out/'dory-responses.jsonl').open(encoding='utf8') as f:
    for i,line in enumerate(f):
        row=json.loads(line);assert row['id']==requests[i]['id'] and row['loops']==2
        answers[row['id']]={'states':{k:np.asarray(row['states'][k],dtype=np.float32) for k in (spec['dory_site'],spec['dory_readout'])},
                            'fingerprint':row['full_head_fingerprint']}
assert len(requests)==len(answers)==283 and len({x['id'] for x in requests})==283
req={x['id']:x for x in requests}; max_dose=0.;max_downstream=0.;writes=0
for key,row in req.items():
    if 'writes' not in row:continue
    base=key.rsplit('-',1)[0]+'-base';assert base in req and row['rendered']==req[base]['rendered']
    expected=np.asarray(row['writes'][spec['dory_site']],dtype=np.float32)
    assert np.array_equal(expected,answers[key]['states'][spec['dory_site']])
    baseline=answers[base]['states'][spec['dory_site']];error=abs(float(np.linalg.norm(expected-baseline))-spec['dory_state_fraction']*float(np.linalg.norm(baseline)))
    assert error<1e-5;max_dose=max(max_dose,error)
    max_downstream=max(max_downstream,float(np.max(np.abs(answers[key]['states'][spec['dory_readout']]-answers[base]['states'][spec['dory_readout']]))));writes+=1
assert writes==202 and max_downstream>1e-7
log=(out/'native-runtime.log').read_text(errors='replace');assert 'offloaded 4/113 layers to GPU' in log
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
ckpath=Path('D:/Codex/fdn07-live-dory-20261208/native-model.pt');assert sha(ckpath)==spec['native_checkpoint_sha256']
ck=torch.load(ckpath,map_location='cpu',weights_only=False);m=gym.PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
m.load_state_dict(ck['state_dict']);m.eval();m.requires_grad_(False);tokens=torch.tensor(ck['tokens']);policy=torch.as_tensor(ck['maximin6_policy'])
_,sv,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False);basis=vh[sv>1e-8*sv[0]]
def null(x):return x-(x@basis.T)@basis
def native_state(initial,prefix):
    h,l,s=gym.roll(m,[(initial,tuple(prefix))],tokens)[-1];h,l=gym.edit(h.double(),l.double(),policy[1-s],null)
    return h.float(),l.float(),1-int(s.item())
def teacher(initial,prefix,word):
    h,l,bit=native_state(initial,prefix);rows=[]
    for op in word:
        rows.append((h.clone(),l.clone(),bit));h,l=m.act_step(h,l,m.encode_inputs(tokens[op+2].reshape(1,1)));bit=(bit,1-bit)[op]
    return rows
with np.load(out/'projections.npz',allow_pickle=False) as z:pin=torch.tensor(z['input']);pout=torch.tensor(z['output'])
assert float((pin@pin.T-torch.eye(128)).abs().max())<1e-5 and float((pout@pout.T-torch.eye(32)).abs().max())<1e-5
bridge_data=torch.load(out/'bridges.pt',map_location='cpu',weights_only=False);center=bridge_data['center'];scale=bridge_data['scale'];bridges={}
for name in ('initial','true','wrong'):
    b=ReturnBridge();b.load_state_dict(bridge_data[name]);b.eval();bridges[name]=b
max_write_reconstruction=0.;max_feature_error=0.;max_logit_error=0.
def check_write(tag,h,l):
    global max_write_reconstruction
    base=tag.rsplit('-',1)[0]+'-base';site=torch.tensor(answers[base]['states'][spec['dory_site']])
    actual=torch.tensor(req[tag]['writes'][spec['dory_site']]);hidden=torch.cat((h.reshape(-1),l.reshape(-1)))
    direction=hidden@pin;expected=site+direction/direction.norm()*(site.norm()*spec['dory_state_fraction'])
    err=float((expected-actual).abs().max());assert err<1e-6,(tag,err);max_write_reconstruction=max(max_write_reconstruction,err)
def feature(tag):return torch.tensor(answers[tag]['states'][spec['dory_readout']])@pout.T
words=[tuple(x) for x in spec['words']]
with np.load(out/'train-features.npz',allow_pickle=False) as z:
    H=torch.tensor(z['H']);L=torch.tensor(z['L']);op_tokens=torch.tensor(z['tokens']);targets=torch.tensor(z['targets']);ft=torch.tensor(z['raw_true']);fw=torch.tensor(z['raw_wrong'])
    assert torch.equal(center,torch.tensor(z['center'])) and torch.equal(scale,torch.tensor(z['scale']))
index={};n=0
with torch.no_grad():
    for pi,prefix in enumerate(spec['train_prefixes']):
        for initial in spec['starts']:
            ci=pi*2+initial
            for wi,word in enumerate(words):
                for j,_ in enumerate(word):index[(ci,wi,j)]=n;n+=1
    assert n==40 and len(H)==40
    for pi,prefix in enumerate(spec['train_prefixes']):
        for initial in spec['starts']:
            ci=pi*2+initial
            for wi,word in enumerate(words):
                tt=teacher(initial,prefix,word);ww=teacher(1-initial,prefix,word)
                for j,op in enumerate(word):
                    k=index[(ci,wi,j)];h,l,bit=tt[j];wh,wl,_=ww[j]
                    assert torch.equal(H[k],h[0]) and torch.equal(L[k],l[0])
                    assert int(op_tokens[k])==int(tokens[op+2]) and int(targets[k])==int(tokens[(bit,1-bit)[op]])
                    tag=f'train-{ci}-{wi}-{j}';check_write(tag+'-true',h,l);check_write(tag+'-wrong',wh,wl)
                    for name,saved in [('true',ft[k]),('wrong',fw[k])]:
                        e=float((feature(tag+'-'+name)-saved).abs().max());assert e<1e-6;max_feature_error=max(max_feature_error,e)
    encoded=m.encode_inputs(op_tokens);norm=encoded[:,-1].norm(dim=-1,keepdim=True)
    for name,raw in [('true',ft),('wrong',fw)]:
        delta=bridges[name]((raw-center)/scale,norm,spec['trm_input_fraction'])
        h,l=m.act_step(H,L,torch.cat((encoded[:,:-1],encoded[:,-1:]+delta[:,None,:]),dim=1));logits=gym.head(m,h)[:,-1]
        assert int((logits.argmax(-1)==targets).sum())==r['training'][name]['fit_correct']
    summary={name:{'correct':0,'total':0,'all_six':0,'contexts':4} for name in ('baseline','initial','true','wrong')};groups={k:{} for k in summary};n=0
    for pi,prefix in enumerate(spec['test_prefixes']):
        for initial in spec['starts']:
            ci=pi*2+initial
            for wi,word in enumerate(words):
                saved=r['records'][n];assert saved['context']==ci and saved['word']==list(word);n+=1
                h,l,bit=native_state(initial,prefix);states={name:(h.clone(),l.clone()) for name in summary};alternate=teacher(1-initial,prefix,word)
                for j,op in enumerate(word):
                    for name in ('initial','true','wrong'):
                        dh,dl=states[name] if name!='wrong' else alternate[j][:2];tag=f'test-{ci}-{wi}-{j}-{name}';check_write(tag,dh,dl)
                        h,l=states[name];encoded=m.encode_inputs(tokens[op+2].reshape(1,1));norm=encoded[:,-1].norm(dim=-1,keepdim=True)
                        delta=bridges[name](((feature(tag)-center)/scale).reshape(1,-1),norm,spec['trm_input_fraction'])
                        modified=encoded.clone();modified[:,-1]+=delta;states[name]=m.act_step(h,l,modified)
                    h,l=states['baseline'];states['baseline']=m.act_step(h,l,m.encode_inputs(tokens[op+2].reshape(1,1)));bit=(bit,1-bit)[op]
                target=int(tokens[bit])
                for name,(h,l) in states.items():
                    logits=gym.head(m,h)[0,-1];original=saved['arms'][name];err=float((logits-torch.tensor(original['logits'])).abs().max());assert err<1e-5
                    max_logit_error=max(max_logit_error,err);prediction=int(logits.argmax());assert prediction==original['prediction'] and target==original['target']
                    correct=int(prediction==target);assert correct==original['correct'];summary[name]['correct']+=correct;summary[name]['total']+=1;groups[name].setdefault(ci,[]).append(correct)
    for name in summary:summary[name]['all_six']=sum(all(x) for x in groups[name].values())
    assert summary==r['summary']
delta_true=sum(float((bridges['true'].state_dict()[k]-bridges['initial'].state_dict()[k]).square().sum()) for k in bridges['true'].state_dict())**.5
delta_wrong=sum(float((bridges['wrong'].state_dict()[k]-bridges['initial'].state_dict()[k]).square().sum()) for k in bridges['wrong'].state_dict())**.5
assert delta_true>0 and delta_wrong>0
result={'status':'passed','live_dory_forwards':len(requests),'native_state_writes':writes,'training_examples':40,'heldout_endpoints_per_arm':24,
        'max_dory_dose_error':max_dose,'max_dory_write_reconstruction_error':max_write_reconstruction,
        'max_feature_error':max_feature_error,'max_heldout_logit_error':max_logit_error,
        'true_bridge_weight_delta_l2':delta_true,'wrong_bridge_weight_delta_l2':delta_wrong,
        'max_downstream_dory_change':max_downstream,'summary':summary,'receipt_sha256':sha(out/'results.json'),
        'scope':'Reconstructed TRM states, Dory writes, bridge predictions and held-out logits from saved Dory outputs; did not rerun native Dory.'}
dest=out/'audit.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
