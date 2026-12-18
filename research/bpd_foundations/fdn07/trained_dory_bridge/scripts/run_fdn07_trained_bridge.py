"""Train a return bridge after writing live TRM H/L into Dory's state."""
from pathlib import Path
import copy,hashlib,json,math,sys,time
import numpy as np
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent.parent;checkout=root/'work/fdn07-checkout'
sys.path.insert(0,str(checkout));sys.path.insert(0,str(root/'work'))
import research.bpd_foundations.fdn07.consistency as gym
from trained_dory_bridge_model import ReturnBridge,orthonormal_projection,state_write
from dory_trained_bridge_runtime import StreamingDory

out=Path('D:/Codex/fdn07-trained-dory-bridge-20261208');spec=json.loads((out/'registration.json').read_text())
src=Path('D:/Codex/fdn07-live-dory-20261208/native-model.pt')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(src)==spec['native_checkpoint_sha256'] and (out/'unit.exit').read_text().strip()=='0' and (out/'integration.exit').read_text().strip()=='0'
assert not (out/'results.json').exists() and not (out/'failure.json').exists()
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
ck=torch.load(src,map_location='cpu',weights_only=False)
m=gym.PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
m.load_state_dict(ck['state_dict']);m.eval();m.requires_grad_(False)
digest=hashlib.sha256()
for k,v in sorted(m.state_dict().items()):digest.update(k.encode());digest.update(v.contiguous().numpy().tobytes())
assert digest.hexdigest()==ck['weight_sha256']
tokens=torch.tensor(ck['tokens']);policy=torch.as_tensor(ck['maximin6_policy'])
_,singular,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False);basis=vh[singular>1e-8*singular[0]]
def null(x):return x-(x@basis.T)@basis
pin=orthonormal_projection(128,2560,spec['input_projection_seed'])
pout=orthonormal_projection(32,2560,spec['output_projection_seed'])
np.savez(out/'projections.npz',input=pin.numpy(),output=pout.numpy())
names=('I','X'); words=[tuple(x) for x in spec['words']]
def native_state(initial,prefix):
    h,l,s=gym.roll(m,[(initial,tuple(prefix))],tokens)[-1]
    h,l=gym.edit(h.double(),l.double(),policy[1-s],null)
    return h.float(),l.float(),1-int(s.item())
def teacher_states(initial,prefix,word):
    h,l,bit=native_state(initial,prefix);outrows=[]
    for op in word:
        outrows.append((h.clone(),l.clone(),bit))
        h,l=m.act_step(h,l,m.encode_inputs(tokens[op+2].reshape(1,1)))
        bit=(bit,1-bit)[op]
    return outrows
def task_request(initial,prefix,word_so_far,identifier,writes=None):
    prior=', '.join(names[i] for i in prefix);after=', '.join(names[i] for i in word_so_far)
    text=(f'One bit begins as {initial}. I keeps it unchanged and X flips it. Apply the history {prior} in order, '
          f'then invert the bit once. From that intervened state apply {after} in order. Which bit results? '
          'A = 0; B = 1. Reply ANSWER: followed by A or B.')
    rendered=f'<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think></think>\nANSWER:'
    row={'id':identifier,'rendered':rendered,'options':['A','B']}
    if writes is not None:row['writes']={spec['dory_site']:writes.tolist()}
    return row
def flatten(h,l):return torch.cat((h.reshape(-1),l.reshape(-1)))

runtime=None;records=[];train_records=[];write_errors=[];downstream_changes=[];start=time.monotonic()
try:
    runtime=StreamingDory(out)
    def base_response(initial,prefix,partial,tag):return runtime.infer(task_request(initial,prefix,partial,tag+'-base'))
    def patched_response(initial,prefix,partial,tag,base,h,l):
        site=torch.tensor(base['states'][spec['dory_site']],dtype=torch.float32)
        patch,cert=state_write(site,flatten(h,l),pin,spec['dory_state_fraction'])
        row=runtime.infer(task_request(initial,prefix,partial,tag,writes=patch))
        captured=torch.tensor(row['states'][spec['dory_site']],dtype=torch.float32)
        if not torch.equal(captured,patch):raise ValueError('Dory state write-back mismatch')
        after=torch.tensor(row['states'][spec['dory_readout']],dtype=torch.float32)
        baseline=torch.tensor(base['states'][spec['dory_readout']],dtype=torch.float32)
        change=float((after-baseline).abs().max());downstream_changes.append(change)
        write_errors.append(abs(cert['actual_norm']-cert['requested_norm']))
        return row,cert,change
    with torch.no_grad():
        prefix=spec['train_prefixes'][0];initial=spec['starts'][0];word=words[0]
        h,l,_=teacher_states(initial,prefix,word)[0];wh,wl,_=teacher_states(1-initial,prefix,word)[0]
        base=base_response(initial,prefix,word,'smoke');true,tc,tchange=patched_response(initial,prefix,word,'smoke-true',base,h,l)
        wrong,wc,wchange=patched_response(initial,prefix,word,'smoke-wrong',base,wh,wl)
        smoke={'status':'passed' if tchange>1e-7 and wchange>1e-7 else 'failed',
               'true_downstream_max_change':tchange,'wrong_downstream_max_change':wchange,
               'true_write':tc,'wrong_write':wc,'head_changed':true['full_head_fingerprint']!=base['full_head_fingerprint']}
        (out/'smoke.json').write_text(json.dumps(smoke,indent=2)+'\n')
        if smoke['status']!='passed':raise ValueError('Dory state write did not affect downstream readout; no training started')
        print(json.dumps({'phase':'smoke',**smoke}),flush=True)

        H=[];L=[];ops=[];targets=[];FT=[];FW=[]
        for pi,prefix in enumerate(spec['train_prefixes']):
            for initial in spec['starts']:
                ci=pi*2+initial
                for wi,word in enumerate(words):
                    true_states=teacher_states(initial,prefix,word);wrong_states=teacher_states(1-initial,prefix,word)
                    for j,op in enumerate(word):
                        h,l,bit=true_states[j];wh,wl,_=wrong_states[j];tag=f'train-{ci}-{wi}-{j}'
                        base=base_response(initial,prefix,word[:j+1],tag)
                        a,_,_=patched_response(initial,prefix,word[:j+1],tag+'-true',base,h,l)
                        b,_,_=patched_response(initial,prefix,word[:j+1],tag+'-wrong',base,wh,wl)
                        H.append(h[0]);L.append(l[0]);ops.append(int(tokens[op+2]));targets.append(int(tokens[(bit,1-bit)[op]]))
                        FT.append((torch.tensor(a['states'][spec['dory_readout']])@pout.T));FW.append((torch.tensor(b['states'][spec['dory_readout']])@pout.T))
                        train_records.append({'context':ci,'word':list(word),'step':j,'target':targets[-1]})
                    print(json.dumps({'phase':'capture-train','examples':len(H),'of':40,'dory_calls':runtime.calls}),flush=True)
        assert len(H)==len(FT)==len(FW)==40
        H=torch.stack(H);L=torch.stack(L);op_tokens=torch.tensor(ops).reshape(-1,1);target=torch.tensor(targets)
        raw_true=torch.stack(FT);raw_wrong=torch.stack(FW)
        pool=torch.cat((raw_true,raw_wrong));center=pool.mean(0);scale=pool.std(0,unbiased=False).clamp_min(1e-6)
        features={'true':(raw_true-center)/scale,'wrong':(raw_wrong-center)/scale}
        np.savez(out/'train-features.npz',H=H.numpy(),L=L.numpy(),tokens=op_tokens.numpy(),targets=target.numpy(),
                 raw_true=raw_true.numpy(),raw_wrong=raw_wrong.numpy(),center=center.numpy(),scale=scale.numpy())
        np.savez(out/'projections.npz',input=pin.numpy(),output=pout.numpy())
        encoded=m.encode_inputs(op_tokens);input_norm=encoded[:,-1].norm(dim=-1,keepdim=True)

    torch.manual_seed(spec['bridge_seed']);initial_bridge=ReturnBridge();bridges={x:copy.deepcopy(initial_bridge) for x in ('true','wrong')}
    histories={}
    for name in ('true','wrong'):
        bridge=bridges[name];optimizer=torch.optim.Adam(bridge.parameters(),lr=spec['learning_rate']);losses=[]
        for step in range(spec['bridge_steps']):
            delta=bridge(features[name],input_norm,spec['trm_input_fraction'])
            modified=torch.cat((encoded[:,:-1],encoded[:,-1:]+delta[:,None,:]),dim=1)
            hh,ll=m.act_step(H,L,modified);logits=gym.head(m,hh)[:,-1]
            loss=F.cross_entropy(logits,target);assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(bridge.parameters(),2.,error_if_nonfinite=True);optimizer.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            delta=bridge(features[name],input_norm,spec['trm_input_fraction']);modified=torch.cat((encoded[:,:-1],encoded[:,-1:]+delta[:,None,:]),dim=1)
            hh,ll=m.act_step(H,L,modified);logits=gym.head(m,hh)[:,-1]
            histories[name]={'losses':losses,'fit_correct':int((logits.argmax(-1)==target).sum()),'fit_total':40}
        print(json.dumps({'phase':'fit','arm':name,'initial_loss':losses[0],'final_loss':losses[-1],'fit_correct':histories[name]['fit_correct']}),flush=True)
    save={'initial':initial_bridge.state_dict(),'true':bridges['true'].state_dict(),'wrong':bridges['wrong'].state_dict(),
          'center':center,'scale':scale,'input_projection_seed':spec['input_projection_seed'],'output_projection_seed':spec['output_projection_seed']}
    torch.save(save,out/'bridges.pt')

    rngs={'initial':initial_bridge,'true':bridges['true'],'wrong':bridges['wrong']}
    with torch.no_grad():
        for pi,prefix in enumerate(spec['test_prefixes']):
            for initial in spec['starts']:
                ci=pi*2+initial
                for wi,word in enumerate(words):
                    h0,l0,bit=native_state(initial,prefix)
                    states={name:(h0.clone(),l0.clone()) for name in ('baseline','initial','true','wrong')}
                    alternate=teacher_states(1-initial,prefix,word);step_certs={name:[] for name in states}
                    for j,op in enumerate(word):
                        tag=f'test-{ci}-{wi}-{j}';base=base_response(initial,prefix,word[:j+1],tag)
                        source_states={'initial':states['initial'],'true':states['true'],'wrong':alternate[j][:2]}
                        for name in ('initial','true','wrong'):
                            dh,dl=source_states[name]
                            row,cert,change=patched_response(initial,prefix,word[:j+1],tag+'-'+name,base,dh,dl)
                            raw=torch.tensor(row['states'][spec['dory_readout']])@pout.T;feature=(raw-center)/scale
                            h,l=states[name];encoded=m.encode_inputs(tokens[op+2].reshape(1,1));norm=encoded[:,-1].norm(dim=-1,keepdim=True)
                            delta=rngs[name](feature.reshape(1,-1),norm,spec['trm_input_fraction'])
                            modified=encoded.clone();modified[:,-1]+=delta
                            actual=float((modified[:,-1]-encoded[:,-1]).norm());requested=float(norm*spec['trm_input_fraction'])
                            if abs(actual-requested)>1e-5:raise ValueError('TRM bridge dose mismatch')
                            states[name]=m.act_step(h,l,modified)
                            step_certs[name].append({'dory':cert,'dory_downstream_max_change':change,'trm_requested':requested,'trm_actual':actual})
                        h,l=states['baseline'];states['baseline']=m.act_step(h,l,m.encode_inputs(tokens[op+2].reshape(1,1)))
                        bit=(bit,1-bit)[op]
                    target_token=int(tokens[bit]);result={}
                    for name,(h,l) in states.items():
                        logits=gym.head(m,h)[0,-1];pred=int(logits.argmax())
                        result[name]={'prediction':pred,'correct':int(pred==target_token),'target':target_token,'logits':logits.tolist(),
                                      'h_diff_from_baseline':float((h-states['baseline'][0]).abs().max()),
                                      'l_diff_from_baseline':float((l-states['baseline'][1]).abs().max()),'steps':step_certs[name]}
                    records.append({'context':ci,'initial':initial,'prefix':prefix,'word':list(word),'arms':result})
                    print(json.dumps({'phase':'test','words':len(records),'of':24,'dory_calls':runtime.calls}),flush=True)
    assert len(records)==24 and runtime.calls==283
    runtime.close();runtime=None
    native_log=(out/'native-runtime.log').read_text(errors='replace')
    assert 'offloaded 4/113 layers to GPU' in native_log and 'CUDA0' in native_log
    summary={}
    for arm in ('baseline','initial','true','wrong'):
        summary[arm]={'correct':sum(x['arms'][arm]['correct'] for x in records),'total':24,
                      'all_six':sum(all(x['arms'][arm]['correct'] for x in records if x['context']==i) for i in range(4)),'contexts':4}
    result={'status':'complete','scope':spec['scope'],'summary':summary,'records':records,'training':histories,'training_examples':len(train_records),
            'dory_calls':283,'dory_write_max_error':max(write_errors),'dory_downstream_min_change':min(downstream_changes),
            'dory_model_sha256':spec['dory_model_sha256'],'native_checkpoint_sha256':spec['native_checkpoint_sha256'],
            'native_raw_sha256':sha(out/'dory-responses.jsonl'),'requests_sha256':sha(out/'dory-requests.jsonl'),
            'projections_sha256':sha(out/'projections.npz'),'training_features_sha256':sha(out/'train-features.npz'),
            'bridge_weights_sha256':sha(out/'bridges.pt'),'runner_sha256':sha(Path(__file__)),
            'wall_seconds':time.monotonic()-start}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'complete','summary':summary,'calls':283,'wall_seconds':result['wall_seconds']}),flush=True)
except Exception as exc:
    if runtime is not None:
        try:runtime.close()
        except Exception as stop:print('runtime cleanup error:',repr(stop),file=sys.stderr)
    (out/'failure.json').write_text(json.dumps({'error':repr(exc),'completed_test_words':len(records),'records':records,'training_examples':len(train_records)},indent=2)+'\n')
    raise
