"""Independently reconcile FDN-06 development logits, labels, scores and replay."""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np

base = Path(sys.argv[1])
main = json.loads((base / 'fdn06/receipt.json').read_text())
replay = json.loads((base / 'fdn06-replay/receipt.json').read_text())
words = tuple((i,) for i in range(4)) + tuple(itertools.product(range(4), repeat=2))
rev = [i for i,w in enumerate(words) if max(w)<2]
reset = [i for i in range(20) if i not in rev]
table = np.array([[0,1],[1,0],[0,0],[1,1]])
assert len(rev)==6 and len(reset)==14
assert [x['seed'] for x in main['roots']]==list(range(1261101,1261113))
assert main['scope']==replay['scope']=='fresh development only'
assert main['source_sha256']==replay['source_sha256']
assert main['roots']==replay['roots']
assert main['raw_sha256']==replay['raw_sha256']
assert len(main['raw_sha256'])==12
arms = ['clean','donor_L','scalar_L','learned_L','samebit_L','donor_full','donor45_L','sham45_L',
        'common_L','common_L_sham','common_H','common_H_sham','sham0','sham1','sham2','sham3']
totals={a:{k:0 for k in ['ix','both','rev_all','reset','reset_all','full','gain','loss','reset_recovered','reset_corrupted']} for a in arms}
max_cert=0.; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for r in main['roots']:
    fn='raw-%s.npz'%r['seed']; p=base/'fdn06'/fn; q=base/'fdn06-replay'/fn
    assert sha(p)==sha(q)==main['raw_sha256'][fn]
    with np.load(p,allow_pickle=False) as z:
        s=z['state']; tokens=z['tokens']; gold=z['gold']; cf=z['counterfactual']
        assert s.shape==(128,) and tokens.shape==(6,) and gold.shape==cf.shape==(128,20)
        assert len(set(tokens.tolist()))==6
        for j,w in enumerate(words):
            x=s.copy(); y=1-s
            for op in w: x,y=table[op,x],table[op,y]
            assert np.array_equal(gold[:,j],tokens[x]) and np.array_equal(cf[:,j],tokens[y])
        assert np.array_equal(gold[:,reset],cf[:,reset])
        assert len(z['opposite_donor'])==len(z['same_donor'])==128
        assert set(r['arms'])==set(arms)
        clean_pred=z['clean_logits'].argmax(-1); clean_hit=clean_pred==cf; clean_correct=clean_pred==gold
        hits={}
        for arm in arms:
            logits=z[arm+'_logits']; assert logits.shape==(128,20,11) and np.isfinite(logits).all()
            pred=logits.argmax(-1); hit=pred==cf; correct=pred==gold; hits[arm]=hit[:,:2]
            observed={'ix':int(hit[:,:2].sum()),'ix_by':hit[:,:2].sum(0).tolist(),
                'both':int(hit[:,:2].all(1).sum()),'rev_all':int(hit[:,rev].all(1).sum()),
                'reset':int(correct[:,reset].sum()),'reset_all':int(correct[:,reset].all(1).sum()),
                'full':int(hit.all(1).sum()),'gain':int((hit[:,:2]&~clean_hit[:,:2]).sum()),
                'loss':int((~hit[:,:2]&clean_hit[:,:2]).sum()),
                'reset_recovered':int((correct[:,reset]&~clean_correct[:,reset]).sum()),
                'reset_corrupted':int((~correct[:,reset]&clean_correct[:,reset]).sum())}
            for k,v in observed.items():
                assert r['arms'][arm][k]==v,(r['seed'],arm,k)
                if k in totals[arm]: totals[arm][k]+=v
            if arm!='donor_full':
                err=max(r['arms'][arm]['certificate'].values()); assert err<=1e-4
                max_cert=max(max_cert,err)
        gain=int((hits['donor_L']&~hits['scalar_L']).sum())
        loss=int((~hits['donor_L']&hits['scalar_L']).sum())
        assert (gain,loss)==(r['paired_gain'],r['paired_loss'])
        assert r['primary']==(r['arms']['donor_L']['ix']-r['arms']['scalar_L']['ix'])/256
        shams=[(r['arms'][f'sham{j}']['ix']-r['arms']['clean']['ix'])/256 for j in range(4)]
        shams += [(r['arms']['sham0']['ix']-r['arms']['sham1']['ix'])/256,
                  (r['arms']['sham2']['ix']-r['arms']['sham3']['ix'])/256]
        assert shams==r['shams']
result={'status':'passed','independent_roots':12,'arms':16,'prefixes_per_root':128,'continuations':20,
        'endpoints':12*16*128*20,'raw_and_weight_replay':'exact same host',
        'max_constrained_certificate_error':max_cert,'arm_totals':totals,
        'receipt_sha256':sha(base/'fdn06/receipt.json'),'replay_receipt_sha256':sha(base/'fdn06-replay/receipt.json'),
        'scope':'Raw predictions, independent finite oracle labels, scores, recorded certificates, and same-host hash replay; does not independently recompute model states or native certificates.'}
dest=base/'audit.json'; assert not dest.exists(); dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
