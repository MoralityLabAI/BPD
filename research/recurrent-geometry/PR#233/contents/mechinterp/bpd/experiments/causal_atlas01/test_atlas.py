"""Constructed native BPD executions, not a benchmark or trained-model result."""
import argparse
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
from mechinterp.bpd.components import BPDModel
from mechinterp.bpd.experiments.causal_atlas01.atlas import analyze,physical_gram,write_receipt,sha256
from mechinterp.bpd.experiments.causal_atlas01.native import collect


class Recurrent(nn.Module):
    def __init__(self,sign):
        super().__init__()
        self.lin=nn.Linear(2,2,bias=False)
        self.sign=sign
        with torch.no_grad():
            self.lin.weight.copy_(sign*torch.eye(2))
    def forward(self,x):
        h=self.lin(x)+(1-self.sign)*x
        return {"early":h,"final":self.lin(h)}


def fixture(sign):
    bpd=BPDModel(Recurrent(sign),{"lin":2})
    with torch.no_grad():
        w=bpd.wrappers["lin"]
        w.V.copy_(torch.eye(2))
        w.U.copy_(torch.eye(2))
    x=torch.tensor([[1.,2.]])
    identity={"root_id":f"constructed-{sign}","checkpoint_sha256":"0"*64,
        "factor_sha256":"0"*64,"example_id":"explicit-input","module_name":"lin",
        "visit_ids":["first","second"],"step_kind":"depth",
        "readout_definition":"two signed state coordinates per boundary",
        "capture_source":"constructed deterministic fixture; zero hashes denote no external checkpoint"}
    return collect(bpd,"lin",[0,1],2,lambda:bpd.target_model(x),identity=identity,dose=.01)


class TestAtlas(unittest.TestCase):
    def test_native_cancel_and_reinforce(self):
        for sign,ratio in ((-1,0.),(1,2.)):
            r=fixture(sign)
            a=r["atlases"]["final"]
            self.assertEqual(a["status"],"numerical_diagnostic_pass")
            self.assertEqual(r["forward_calls"],27)
            for c in a["components_detail"]:
                self.assertAlmostEqual(c["full_over_local"],ratio,places=5)
            for c in r["atlases"]["early"]["components_detail"]:
                self.assertAlmostEqual(c["full_over_local"],1.,places=5)
            self.assertTrue(all(x["write_l2"]==0 for run in r["raw_runs"]
                if run["label"]=="clean" for x in run["delivered_writes"]))

    def test_physical_gauge(self):
        v=np.array([[1.,1.],[0.,1.]])
        u=np.array([[1.,0.],[1.,1.]])
        n,g=physical_gram(v,u)
        m,h=physical_gram(v*np.array([2.,.25]),u/np.array([2.,.25])[:,None])
        np.testing.assert_allclose(n,m)
        np.testing.assert_allclose(g,h)
        self.assertAlmostEqual(g[0,1],.5)

    def test_redundancy_and_unresolved(self):
        j=np.array([[[1.,1.]],[[2.,2.]]])
        g=np.ones((2,2))
        a=analyze(j,j.sum(0),j,j.sum(0),g)
        self.assertEqual(a["physical_rank"],1)
        self.assertEqual(a["status"],"numerical_diagnostic_pass")
        self.assertAlmostEqual(a["physical_spectral_modes"]["full"]["eigenvalues"][0],9.)
        wrong=analyze(j,np.zeros((1,2)),j,np.zeros((1,2)),g)
        self.assertEqual(wrong["status"],"numerically_unresolved")

    def test_independent_dose_instability(self):
        j=np.ones((2,2,1))
        a=analyze(j,j.sum(0),2*j,2*j.sum(0),np.eye(1))
        self.assertEqual(a["status"],"numerically_unresolved")

    def test_visit_count_mismatch(self):
        bpd=BPDModel(Recurrent(1),{"lin":2})
        with self.assertRaisesRegex(RuntimeError,"call count"):
            collect(bpd,"lin",[0],1,lambda:bpd.target_model(torch.ones(1,2)),
                identity={"root_id":"fixture","checkpoint_sha256":"0"*64,"factor_sha256":"0"*64,
                    "example_id":"x","module_name":"lin","visit_ids":["first"],"step_kind":"depth",
                    "readout_definition":"explicit","capture_source":"fixture"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    receipts=[fixture(-1),fixture(1)]
    hashes={k:sha256(Path(__file__).parent/k) for k in ("atlas.py","native.py","test_atlas.py")}
    write_receipt(a.out,{"evidence_class":"constructed engineering fixtures","source_sha256":hashes,
        "torch_version":torch.__version__,"numpy_version":np.__version__,"receipts":receipts})
    for r in receipts:
        print(json.dumps({"root":r["identity"]["root_id"],"forwards":r["forward_calls"],
            "final_ratios":[c["full_over_local"] for c in r["atlases"]["final"]["components_detail"]],
            "final_status":r["atlases"]["final"]["status"],"tied_parity":r["atlases"]["final"]["tied_sum_parity"]}))


if __name__=="__main__":
    main()
