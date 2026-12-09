"""Synthetic end-to-end checks for the LAPE cache and its provenance guards."""
import hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import torch
from research.bpd_foundations.overnight3050.collect_pairs import parse,calibration_keys,keys_hash
from research.bpd_foundations.overnight3050.architecture_provenance import verify_family_provenance

ROOT=Path(__file__).resolve().parents[3]
MODULE='research.bpd_foundations.overnight3050.'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

class LapeCacheIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir=os.environ.get('BPD_TEST_SCRATCH',str(Path.cwd())))
        cls.root=Path(cls.tmp.name)
        rows=[]
        for split,nfamilies in (('fit',8),('dev',4)):
            for family in range(nfamilies):
                for n in range(32):
                    rows.append(dict(key=f'{split}_{family}_{n}.weight',shape=[4,4],
                                     family=f'{split}_{family}',split=split))
        custom=[('rlt','E.weight',[4,64]),('rlt','R.weight',[4,5]),('rlt','D.weight',[64,4]),
                ('trm','block.a',[3,4]),('trm','block.b',[4,3]),('singleton','only',[2])]
        rows += [dict(family=f,key=k,shape=s,split='custom') for f,k,s in custom]
        cls.metadata=cls.root/'LAYERS.json';cls.metadata.write_text(json.dumps(rows),encoding='utf8')
        evidence=cls.root/'evidence';evidence.mkdir()
        source=evidence/'source.txt';source.write_text('synthetic architecture source')
        entries=[]
        for fam in sorted({r['family'] for r in rows}):
            selected=[r for r in rows if r['family']==fam];arch='synthetic_'+fam
            schema=evidence/(fam+'.json')
            schema.write_text(json.dumps({'schema_version':1,'architecture_id':arch,
                'tensors':[{'key':r['key'],'shape':r['shape']} for r in selected]}))
            rev='a'*40
            entries.append(dict(family=fam,split=selected[0]['split'],architecture_id=arch,
                auditor='synthetic-test',source_url='https://github.com/example/model/blob/'+rev+'/source.txt',
                source_revision=rev,source_file='evidence/source.txt',source_sha256=sha(source),
                tensor_manifest='evidence/'+schema.name,tensor_manifest_sha256=sha(schema)))
        cls.provenance=cls.root/'family-provenance.json'
        cls.provenance.write_text(json.dumps({'schema_version':1,'metadata_sha256':sha(cls.metadata),'families':entries}))
        architecture=verify_family_provenance(cls.metadata,cls.provenance)
        keys,family,split=parse(rows);paired=split!='custom';n=int(paired.sum())
        rng=np.random.default_rng(171)
        x=rng.normal(size=(n,512)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
        y=np.roll(x,17,axis=1)
        cls.pairs=cls.root/'pairs.npz'
        np.savez(cls.pairs,small=x,target=y,keys=keys[paired],family=family[paired],split=split[paired])
        cx=rng.normal(size=(len(custom),512)).astype(np.float32);cx/=np.linalg.norm(cx,axis=1,keepdims=True)
        cls.custom=cls.root/'custom.npz'
        np.savez(cls.custom,small=cx,keys=keys[~paired],family=family[~paired],
                 tensor_keys=np.array([k for _,k,_ in custom]))
        cls.states={}
        for f in sorted(set(f for f,_,_ in custom)):
            state={k:torch.zeros(s) for name,k,s in custom if name==f}
            cls.states[f]=cls.root/(f+'.pt');torch.save(state,cls.states[f])
        cls.qwen=cls.root/'qwen.json';cls.store=cls.root/'store.json';cls.parity=cls.root/'parity.json'
        for p in (cls.qwen,cls.store):p.write_text(json.dumps({'scope':'synthetic test'}))
        collector=ROOT/'research/bpd_foundations/overnight3050/collect_pairs.py'
        parity_source=collector.with_name('qwen_parity.py')
        cls.parity.write_text(json.dumps(dict(scope='synthetic test',metadata_sha256=sha(cls.metadata),
            qwen_manifest_sha256=sha(cls.qwen),calibration_keys_sha256=keys_hash(calibration_keys(keys,split)),
            source_sha256=sha(parity_source),collector_source_sha256=sha(collector),eos_token_id=151645,
            terminal_token_id=151643,n_prompts=16,cpu_finite=True)))
        cls.collector=cls.root/'collector.json'
        cls.collector.write_text(json.dumps(dict(manifest_sha256=sha(cls.metadata),family_provenance_sha256=sha(cls.provenance),
            architecture_provenance=architecture,qwen_manifest_sha256=sha(cls.qwen),
            store_manifest_sha256=sha(cls.store),parity_receipt_sha256=sha(cls.parity),source_sha256=sha(collector),
            architecture_provenance_source_sha256=sha(collector.with_name('architecture_provenance.py')),device='cpu',
            outputs={'pairs.npz':sha(cls.pairs),'custom.npz':sha(cls.custom)})))
        cls.bridge=cls.root/'bridge'
        cls.invoke([sys.executable,'-m',MODULE+'lape_bridge','--input',str(cls.pairs),'--out',str(cls.bridge)])
        cls.out=cls.root/'cache';cls.invoke(cls.command(cls.out))

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    @classmethod
    def invoke(cls,cmd,success=True):
        env={**os.environ,'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','PYTHONUTF8':'1'}
        result=subprocess.run(cmd,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if success and result.returncode:raise AssertionError(result.stdout)
        if not success and not result.returncode:raise AssertionError('invalid input was accepted')
        return result

    @classmethod
    def command(cls,out,state_override=None):
        cmd=[sys.executable,'-m',MODULE+'cache_lape','--metadata',str(cls.metadata),'--collector-receipt',str(cls.collector),
             '--pairs',str(cls.pairs),'--custom',str(cls.custom),'--bridge-dir',str(cls.bridge),
             '--qwen-manifest',str(cls.qwen),'--store-manifest',str(cls.store),'--parity-receipt',str(cls.parity),
             '--family-provenance',str(cls.provenance),'--out',str(out)]
        for family,path in cls.states.items():
            actual=state_override if state_override and family=='rlt' else path
            cmd+=['--state',family,str(actual),sha(actual)]
        return cmd

    def test_fp32_control_dictionaries_and_derangement(self):
        receipt=json.loads((self.out/'receipt.json').read_text())
        self.assertTrue(receipt['alignment_gate_passed'])
        self.assertEqual(set(receipt['families']),{'rlt','trm','singleton'})
        for name,entry in receipt['families'].items():
            for arm,file in entry['files'].items():
                if arm=='shuffled_key' and name=='singleton':
                    self.assertIsNone(file);continue
                path=self.out/file['path'];self.assertEqual(sha(path),file['sha256'])
                values=torch.load(path,map_location='cpu',weights_only=True)
                self.assertEqual(len(values),entry['n_tensors'])
                for value in values.values():
                    self.assertEqual(value.dtype,torch.float32);self.assertEqual(tuple(value.shape),(512,))
                    self.assertAlmostEqual(float(value.norm()),1.,places=5)
            if name!='singleton':
                self.assertTrue(all(k!=v for k,v in entry['shuffled_key_sources'].items()))

    def test_corrupted_collector_output_fails_closed(self):
        original=self.custom.read_bytes()
        try:
            self.custom.write_bytes(original+b'corrupt')
            out=self.root/'bad_hash';result=self.invoke(self.command(out),success=False)
            self.assertIn('collector output hash mismatch',result.stdout);self.assertFalse(out.exists())
        finally:self.custom.write_bytes(original)

    def test_wrong_native_schema_fails_closed(self):
        bad=self.root/'bad-state.pt';torch.save({'E.weight':torch.zeros(1)},bad)
        out=self.root/'bad_schema';result=self.invoke(self.command(out,bad),success=False)
        self.assertIn('native state schema mismatch',result.stdout);self.assertFalse(out.exists())

    def test_wrong_native_hash_fails_closed(self):
        out=self.root/'bad_state_hash';cmd=self.command(out);i=cmd.index('--state')
        cmd[i+3]='0'*64
        result=self.invoke(cmd,success=False)
        self.assertIn('native state hash mismatch',result.stdout);self.assertFalse(out.exists())

    def test_failed_alignment_is_diagnostic_only(self):
        with np.load(self.pairs,allow_pickle=False) as z: values={k:z[k].copy() for k in z.files}
        values['target']=values['small'].copy()
        pairs=self.root/'identity-pairs.npz';np.savez(pairs,**values)
        bridge=self.root/'identity-bridge'
        self.invoke([sys.executable,'-m',MODULE+'lape_bridge','--input',str(pairs),'--out',str(bridge)])
        collector=json.loads(self.collector.read_text());collector['outputs']['pairs.npz']=sha(pairs)
        receipt=self.root/'identity-collector.json';receipt.write_text(json.dumps(collector))
        out=self.root/'diagnostic-cache';cmd=self.command(out)
        for flag,value in (('--pairs',pairs),('--collector-receipt',receipt),('--bridge-dir',bridge)):
            cmd[cmd.index(flag)+1]=str(value)
        self.invoke(cmd)
        data=json.loads((out/'receipt.json').read_text())
        self.assertFalse(data['alignment_gate_passed']);self.assertEqual(data['translated_arm_scope'],'diagnostic only')

    def test_duplicate_architecture_identity_is_rejected(self):
        spec=json.loads(self.provenance.read_text());spec['families'][1]['architecture_id']=spec['families'][0]['architecture_id']
        altered=self.root/'bad-family-provenance.json';altered.write_text(json.dumps(spec))
        with self.assertRaises(ValueError):verify_family_provenance(self.metadata,altered)

    def test_unpinned_or_changed_evidence_is_rejected(self):
        spec=json.loads(self.provenance.read_text());spec['families'][0]['source_url']='https://github.com/example/model/blob/main/source.txt'
        altered=self.root/'unpinned-provenance.json';altered.write_text(json.dumps(spec))
        with self.assertRaises(ValueError):verify_family_provenance(self.metadata,altered)
        source=self.root/'evidence/source.txt';original=source.read_bytes()
        try:
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_family_provenance(self.metadata,self.provenance)
        finally:source.write_bytes(original)

if __name__=='__main__':unittest.main()
