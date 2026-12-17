"""Small CPU contracts for custody, ranking, weighting and the affine comparator."""
import unittest

import torch

from .. import reference
from .readout import predict, ridge
from .registration import integer
from .run import legacy
from .worlds import COUNTS, FAMILIES, canonical_bytes, cohort, curriculum, hash_bytes


class ToyTokenizer:
    names=["a","1","1 ","2","b","3","c","4","d","5","6","7"]

    def get_vocab_size(self):
        return len(self.names)

    def decode_batch(self, items, skip_special_tokens=False):
        return [self.names[row[0]] for row in items]


class Tests(unittest.TestCase):
    def test_custody_verification_and_update_balance(self):
        by_stage={stage:cohort(stage) for stage in COUNTS}
        self.assertEqual(reference.check_splits({s:[r["world"] for r in rows] for s,rows in by_stage.items()}),288)
        self.assertEqual([len(v) for v in by_stage.values()],[128,64,96])
        self.assertEqual(hash_bytes(b"".join(canonical_bytes(r) for r in by_stage["pilot"])),
                         "32cce099a79a241a51715c4a96384a8e459cd5aaea1a4d91bf8658b7f015b990")
        updates=curriculum(by_stage["fit"])
        self.assertEqual(len(updates),32)
        for rows in by_stage.values():
            for r in rows:
                a,b=r["variants"]
                self.assertEqual(a["target"],b["target"])
                self.assertNotEqual(a["prompt"],b["prompt"])
                self.assertNotEqual(a["target"],a["final"])

    def test_native_tie_alias_nll_and_missing_target(self):
        model=torch.nn.Module()
        model.lm_head=torch.nn.Linear(2,12,bias=False)
        tok=ToyTokenizer()
        logits=torch.tensor([3.,3.,3.,3.,-1.,-1.,-1.,-1.,-1.,-1.,-1.,-1.])
        rows=[dict(world_id=str(i),family="arithmetic",id="0",target=y) for i,y in enumerate((1,2,0))]
        reg=dict(vocabulary_size=12,numerical_tokens={"0":[],"1":[1,2],"2":[3]})
        scored=predict(model,tok,{"prior":logits},{},rows,reg,"frequency",17,1,None)
        self.assertEqual(scored[0]["token_ids"],list(range(10)))
        self.assertEqual([r["rank"] for r in scored],[2,4,None])
        self.assertTrue(all(r["correct"] is False for r in scored))
        self.assertAlmostEqual(scored[0]["ce"],float(-torch.log(torch.softmax(logits,0)[1:3].sum())),places=6)
        self.assertIsNone(scored[2]["ce"])
        self.assertIsNone(integer("1.0"))

    def test_factored_target_equals_direct_full_affine(self):
        g=torch.Generator().manual_seed(2)
        x,y,prototypes=[torch.randn(shape,generator=g) for shape in ((18,24),(18,8),(8,24))]
        w,b=ridge(x,y,.01)
        direct,intercept=ridge(x,y@prototypes,.01)
        self.assertTrue(torch.allclose(w@prototypes,direct,atol=1e-5))
        self.assertTrue(torch.allclose(b@prototypes,intercept,atol=1e-5))

    def test_six_visit_metric_clusters_two_variants_per_world(self):
        rows=[dict(family=f,world_id=f,variant=str(v),rank=(1 if (v==0 and i==0) else None))
              for f in FAMILIES for v in range(2) for i in range(6)]
        result=legacy(rows)
        self.assertEqual(result["any_top10"],.5)
        self.assertAlmostEqual(result["mean_rr"],1/12)


if __name__=="__main__":
    unittest.main()
