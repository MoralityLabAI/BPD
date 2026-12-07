"""Read fixed-roster logits on completed cross-fit folds without GPU or training.

Only 18 frozen output-head rows are dequantized, keeping memory and output small.
Results are exploratory and partial; no per-example choice masking is used.
"""
import collections,hashlib,json,math,sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
CROSS=OUTPUTS/'q4-more-gym-crossfit'
SRC=OUTPUTS/'q4-more-lens-pilot'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
import gguf
from gguf.quants import dequantize

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    torch.set_num_threads(2)
    reg=json.loads((CROSS/'registration.json').read_text()); source=json.loads((SRC/'registration.json').read_text())
    checks=((MODEL,reg['model_sha256']),(SRC/'fit-captures.jsonl',reg['fit_data_sha256']),
            (SRC/'registration.json',reg['source_registration_sha256']),(CROSS/'folds.json',reg['folds_sha256']))
    for p,h in checks:
        if sha(p)!=h: raise ValueError('source hash mismatch: '+str(p))
    sites=source['sites']; roster=source['global_semantic_token_roster']
    if len(roster)!=18 or len(set(roster))!=18: raise ValueError('fixed roster invalid')
    reader=gguf.GGUFReader(MODEL)
    tensors={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    q=tensors['output.weight']; selected=np.asarray(q.data[roster]).copy()
    W=torch.from_numpy(dequantize(selected,q.tensor_type)).float()
    scale=torch.as_tensor(np.asarray(tensors['output_scale.weight'].data,dtype=np.float32)[roster].copy())/float(reader.fields['dory.init_std'].contents())
    def head(h):
        block=h.reshape(-1,80,32); d=block.abs().amax(dim=-1,keepdim=True)/127.
        ratio=torch.where(d>0,block/torch.clamp_min(d,1e-30),torch.zeros_like(block))
        quant=(torch.sign(ratio)*torch.floor(ratio.abs()+.5)*d.to(torch.float16).float()).reshape_as(h)
        return F.linear(quant,W)*scale
    native=json.loads((OUTPUTS/'q4-head-gradient/initial-native.jsonl').read_text().splitlines()[0])
    with torch.no_grad(): actual=head(torch.tensor(native['states']['result_norm'],dtype=torch.float32)[None,:])[0].numpy()
    expected=np.asarray(native['full_logits'],dtype=np.float32)[roster]; delta=actual.astype(np.float64)-expected.astype(np.float64)
    max_abs=float(np.abs(delta).max()); rms=float(np.sqrt(np.mean(delta*delta)))
    if max_abs>.0001 or rms>.00001: raise ValueError(f'CPU selected-head parity failed: {max_abs} {rms}')
    class Lens(nn.Module):
        def __init__(self):
            super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
            self.register_buffer('center',torch.zeros(6,2560)); self.register_buffer('scale',torch.ones(6))
        def forward(self,x,site):
            z=(x-self.center[site])/self.scale[site,None]; o=F.one_hot(site,num_classes=6).float()
            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((z,o),dim=-1)))))
    folds=json.loads((CROSS/'folds.json').read_text())['folds']
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    finished=sorted(int(p.name.split('-')[1]) for p in CROSS.glob('fold-*-result.json'))
    if not finished or finished!=list(range(len(finished))) or len(finished)>=len(folds): raise ValueError('expected incomplete fold prefix')
    groups={a:collections.defaultdict(list) for a in ('raw','forward','swap_consistency')}
    receipt=[]
    for fold in finished:
        test={tuple(x) for x in folds[fold]}; lenses={}
        result=json.loads((CROSS/f'fold-{fold}-result.json').read_text())
        original={a:{(r['family'],r['root'],r['site'],r['target_token']):r for r in result['rows'][a]} for a in groups}
        for arm in ('forward','swap_consistency'):
            p=CROSS/f'fold-{fold}-{arm}-checkpoint.pt'
            record=json.loads((CROSS/f'fold-{fold}-{arm}-scores.json').read_text())
            if sha(p)!=record['checkpoint_sha256']: raise ValueError('checkpoint checksum mismatch')
            state=torch.load(p,map_location='cpu',weights_only=False)
            if state['fold']!=fold or state['arm']!=arm or state['step']!=reg['steps_per_arm']: raise ValueError('checkpoint identity mismatch')
            model=Lens(); model.load_state_dict(state['model']); model.eval(); lenses[arm]=model
        selected_rows=[r for r in rows if (r['family'],r['root']) in test]
        if any(len(original[a])!=len(selected_rows) for a in groups): raise ValueError('score roster mismatch')
        with torch.no_grad():
            for row in selected_rows:
                x=torch.tensor(row['state'],dtype=torch.float32)[None,:]
                site=torch.tensor([sites.index(row['site'])],dtype=torch.long)
                key=(row['family'],row['root'],row['site'],row['target_token'])
                for arm in groups:
                    scores=head(x if arm=='raw' else lenses[arm](x,site))[0]
                    correct=int(roster[int(scores.argmax())]==row['target_token'])
                    if original[arm][key]['top1'] and not correct: raise ValueError('native full-top1 inconsistent with roster top1')
                    groups[arm][(row['family'],row['root'])].append(correct)
        receipt.append({'fold':fold,'roots':len(test),'rows':len(selected_rows)})
    keys=sorted(groups['raw'])
    if any(set(groups[a])!=set(keys) for a in groups): raise ValueError('root roster mismatch')
    families={}
    for family in sorted({k[0] for k in keys}):
        subset=[k for k in keys if k[0]==family]
        families[family]={'roots':len(subset),'equal_root_accuracy':{a:mean(mean(groups[a][k]) for k in subset) for a in groups}}
    result={'scope':'Partial post-hoc exploratory readout, 18 fixed global answer tokens, no per-example target masking; the roster contains choices irrelevant to some families. The remaining folds are absent. Previously exposed roots; not a sealed final test.',
            'folds':finished,'completed_roots':len(keys),'total_roots':45,'selected_head_replay':{'max_abs':max_abs,'rms':rms},
            'equal_root_accuracy':{a:mean(mean(groups[a][k]) for k in keys) for a in groups},'by_family':families,'fold_receipts':receipt}
    out=CROSS/'PARTIAL_CONDITIONAL.json'
    if out.exists(): raise FileExistsError('refusing to overwrite readout')
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    lines=['# Partial fixed-roster cross-fit readout','',result['scope'],'',
           f"Completed folds: {len(finished)}/5; roots: {len(keys)}/45. CPU selected-head replay: max absolute error {max_abs:.3g}.", '',
           '| Family | Roots | Raw | Forward | Paired consistency |','| --- | ---: | ---: | ---: | ---: |']
    for family,v in families.items():
        a=v['equal_root_accuracy']; lines.append(f"| {family} | {v['roots']} | {a['raw']:.1%} | {a['forward']:.1%} | {a['swap_consistency']:.1%} |")
    a=result['equal_root_accuracy']; lines+=['',f"Equal-root average for the completed subset: raw {a['raw']:.1%}, forward {a['forward']:.1%}, paired consistency {a['swap_consistency']:.1%}.",
       '', 'Family counts are small, some selected actions have ties, and six repeated sites are not independent examples. This fixed-roster score is not a free-generation or causal measure.']
    (CROSS/'PARTIAL_CONDITIONAL.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({'folds':finished,'roots':len(keys),'equal_root_accuracy':result['equal_root_accuracy'],'max_abs':max_abs}))

if __name__=='__main__': main()
