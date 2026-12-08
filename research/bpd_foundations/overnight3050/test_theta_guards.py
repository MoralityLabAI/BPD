import hashlib,json,tempfile,unittest
from pathlib import Path
import torch
from research.bpd_foundations.theta01.probe import admitted_lease,parity_metrics,verify_checkpoint

class ThetaGuardsTest(unittest.TestCase):
    def test_lease_must_be_admitted_and_large_enough(self):
        ledger={'leases':[{'id':'a','state':'admitted','vram_mib':3072},
                          {'id':'b','state':'waiting','vram_mib':4096},
                          {'id':'c','state':'admitted','vram_mib':2048}]}
        self.assertTrue(admitted_lease('a',ledger))
        for value in ('b','c','missing',None): self.assertFalse(admitted_lease(value,ledger))
    def test_exact_inventory_and_content(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp)/'model';root.mkdir();data=root/'weights';data.write_bytes(b'locked')
            manifest=Path(tmp)/'manifest.json'
            manifest.write_text(json.dumps({'files':[{'path':'weights','sha256':hashlib.sha256(b'locked').hexdigest()}]}))
            verify_checkpoint(root,manifest)
            data.write_bytes(b'changed')
            with self.assertRaises(ValueError): verify_checkpoint(root,manifest)
            data.write_bytes(b'locked');(root/'extra').write_bytes(b'x')
            with self.assertRaises(ValueError): verify_checkpoint(root,manifest)
    def test_parity_rejects_changed_values(self):
        x=torch.tensor([1.,2.])
        self.assertTrue(parity_metrics([x],[x.clone()])['passed'])
        self.assertFalse(parity_metrics([x],[x+.1])['passed'])
if __name__=='__main__': unittest.main()
