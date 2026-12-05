"""Explicit fixtures; no pretrained weights or protected data."""
import hashlib,json,tempfile,unittest,importlib.util
from pathlib import Path
import numpy as np
from gym.atlas import factor_bank,component_write,check_geometry,fit,evaluate,load_capture
from gym.atlas_native import save_capture,capture_once,panel
from gym.sae import TopKSAE

def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def fixture_bank():
    w=np.eye(3,dtype=np.float32)
    return factor_bank(w,w,w,np.zeros(3,dtype=np.float32))[0]
def ident():
    return {"model_id":"explicit-fixture","checkpoint_sha256":sha("fixture"),"factor_source_sha256":sha("factors"),
            "adapter_source_sha256":sha("adapter"),"tokenizer_sha256":sha("tokens"),"module_path":"fixture.proj",
            "physical_layer":3,"hook":"linear_output","visits":[0,1,2],"evidence_class":"fixture"}
class AtlasTests(unittest.TestCase):
    def test_geometry_and_write(self):
        b=fixture_bank();x=np.arange(18,dtype=np.float32).reshape(2,3,3)
        np.testing.assert_array_equal(component_write(x,b,1),x*np.array([0,1,0]))
        self.assertEqual(check_geometry(x,x,b)["residual_write_energy_fraction"],0)
        with self.assertRaisesRegex(ValueError,"affine output"):check_geometry(x,x+10,b)
    def test_full_frozen_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);rng=np.random.default_rng(7)
            def make(name,splits):
                rows=[];traces=[];labels=[]
                for i,s in enumerate(splits):
                    r=f"{name}-{i}";x=rng.normal(size=(3,3)).astype(np.float32)
                    rows.append({"case_id":r,"root_id":r,"split":s,"prompt_sha256":sha(r),"token_ids_sha256":sha(r+"t")})
                    traces.append({"inputs":x,"outputs":x.copy(),"visits":[0,1,2],"edit_count":0})
                    labels.append([float(x[1,0]>0)])
                save_capture(d/name,ident(),rows,traces,fixture_bank())
                np.savez_compressed(d/(name+".npz"),case_ids=np.array([r["case_id"] for r in rows]),target_names=np.array(["p_A_xor_C"]),targets=labels)
                return d/name/"manifest.json",d/(name+".npz")
            train,yt=make("fit",["train"]*12+["calibration"]*4)
            f=fit(train,yt,d/"frozen",components=[0,1],visit=1,n_features=6,k=2,steps=15)
            ev,ye=make("eval",["evaluation"]*6)
            r=evaluate(ev,ye,d/"frozen",d/"atlas")
            self.assertEqual(r["native_causal_edges"],0)
            self.assertEqual(r["n_roots"],6)
            with np.load(d/"atlas/atlas.npz") as a:self.assertEqual(a["absolute_feature_delta"].shape,(3,2,6))
            m=json.loads(ev.read_text());m["rows"][0]["prompt_sha256"]=f["exposed_prompts"][0]
            ev.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"exposed prompt"):evaluate(ev,ye,d/"frozen",d/"leak")
    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,"optional PyTorch fixture; required in atlas CI")
    def test_native_repeated_hook_fixture(self):
        import torch
        module=torch.nn.Linear(3,3,bias=False).eval()
        with torch.no_grad():module.weight.copy_(torch.eye(3))
        def forward():
            x=torch.tensor([[[2.,1.,.5]]])
            for _ in range(3):x=module(x)
            return x[0,0]
        sae=TopKSAE(np.zeros(3),1.,np.eye(3),np.zeros(3),np.eye(3),3)
        b=fixture_bank()
        report,tr=panel(module,forward,0,[0,1,2],b,sae,edit_visit=1,component=0,feature=0,dose=.25)
        self.assertTrue(report["eligible"])
        self.assertEqual(report["native_calls"],5)
        np.testing.assert_allclose(tr["bpd"]["feature_delta"],[[0,0,0],[-.25,0,0],[-.25,0,0]])
        np.testing.assert_allclose(tr["bpd"]["probability_delta"],tr["sae"]["probability_delta"])
        np.testing.assert_array_equal(tr["sham"]["probability_delta"],0)
        self.assertEqual(len(module._forward_hooks),0)
        def bad():raise RuntimeError("injected failure")
        with self.assertRaises(RuntimeError):capture_once(module,bad,0,[0])
        self.assertEqual(len(module._forward_hooks),0)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None,"optional PyTorch fixture")
    def test_actual_v1_factors(self):
        import torch
        from mechinterp.bpd.components import TiedComponentLinear
        from gym.atlas_native import snapshot_bpd
        linear=torch.nn.Linear(3,3,bias=True)
        with torch.no_grad():linear.weight.copy_(torch.eye(3));linear.bias.zero_()
        module=TiedComponentLinear(linear,3).eval()
        bank,_=snapshot_bpd(module)
        x=torch.tensor([[[2.,1.,.5]]])
        def forward():
            module.reset_pass_state()
            h=x
            for _ in range(3):h=module(h)
            return h[0,0]
        tr=capture_once(module,forward,0,[0,1,2])
        self.assertLess(check_geometry(tr["inputs"][None],tr["outputs"][None],bank)["max_abs"],1e-6)
        np.testing.assert_allclose(bank["weight"],np.eye(3))
        self.assertLess(check_geometry(tr["inputs"][None],tr["outputs"][None],bank)["residual_write_energy_fraction"],1e-10)
        self.assertEqual(len(module._forward_hooks),0)

if __name__=="__main__":unittest.main()

