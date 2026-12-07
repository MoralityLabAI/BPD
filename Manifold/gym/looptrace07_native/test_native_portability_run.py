"""Checkpoint-free tests for the LT-07W local execution harness."""
import json
import tempfile
import unittest
from pathlib import Path
from . import native_portability_run as w

class HarnessTests(unittest.TestCase):
    def test_cache_only_hash_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);repo,name=w.CHECKPOINTS['gaoxin492']
            p=root/('models--'+repo.replace('/','--'))/'snapshots'/'abc'/name
            p.parent.mkdir(parents=True);p.write_bytes(b'fixture only')
            expected=w.sha(p)
            r=w.resolve('gaoxin492',expected,None,[root])
            self.assertEqual(r['status'],'VERIFIED')
            self.assertEqual(Path(r['path']),p)
            r=w.resolve('gaoxin492','0'*64,None,[root])
            self.assertIsNone(r['path'])
            self.assertEqual(r['status'],'BLOCKED_MISSING_OR_HASH_MISMATCH')
            self.assertIsNone(w.resolve('gaoxin492',expected,root/'missing',[root])['path'])

    def test_fixed_plan(self):
        s=w.read(w.S);v=w.read(w.V)
        t=w.tasks(Path('/tmp/lt07w'),s,v,['monitor','precision'])
        self.assertEqual(len(t),40)
        self.assertEqual(sum(r['stage']=='monitor' for r in t),32)
        self.assertEqual(sum(r['stage']=='precision' for r in t),8)
        self.assertEqual(len({r['resource'] for r in t}),40)
        self.assertTrue(all('--checkpoint' in w.command(r,'cached') for r in t))
        self.assertEqual(w.child_env()['HF_HUB_OFFLINE'],'1')
        self.assertEqual(w.child_env()['PYTHONOPTIMIZE'],'')

    def test_supervisor_exit_and_immutable_failure(self):
        with tempfile.TemporaryDirectory() as d:
            t=w.tasks(Path(d),w.read(w.S),w.read(w.V),['monitor'])[0]
            self.assertEqual(w.status(t,'x')[0],'PENDING')
            t['resource'].parent.mkdir(parents=True)
            t['resource'].write_text(json.dumps({'exit_code':2,'limit_exceeded':None,
                'elapsed_seconds':3,'sampled_peak_rss_bytes':1024}))
            self.assertEqual(w.status(t,'x')[0],'PRESERVED_FAILURE')
            self.assertFalse(w.resource_ok(w.read(t['resource'])))
            self.assertFalse(w.resource_ok({'exit_code':0,'limit_exceeded':'timeout','elapsed_seconds':26,'sampled_peak_rss_bytes':100}))

    def test_complete_receipt_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            t=w.tasks(Path(d),w.read(w.S),w.read(w.V),['monitor'])[0]
            t['folder'].mkdir(parents=True)
            a=t['folder']/t['archive'];a.write_bytes(b'fixture')
            r={'status':'ALL_ADMITTED','seed':t['seed'],'identity':{'model':t['model'],
                'checkpoint_sha256':'x','registration_sha256':w.sha(w.S)},t['archive_hash']:w.sha(a)}
            w.write_new(t['folder']/'receipt.json',r)
            w.write_new(t['resource'],{'exit_code':0,'limit_exceeded':None,'elapsed_seconds':3,'sampled_peak_rss_bytes':1024})
            self.assertEqual(w.status(t,'x')[0],'RECEIPT_PRESENT')
            a.write_bytes(b'changed')
            self.assertEqual(w.status(t,'x')[0],'PRESERVED_FAILURE')
            with self.assertRaises(FileExistsError):w.write_new(t['folder']/'receipt.json',r)

if __name__=='__main__':unittest.main()
