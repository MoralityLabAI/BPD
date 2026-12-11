import unittest, torch
import experiment as e

class Tests(unittest.TestCase):
    def test_split(self):
        for seed in (1,2,3):
            tr,dv=e.split(seed); self.assertEqual(len(tr),387);self.assertEqual(len(dv),96);self.assertFalse(set(map(tuple,tr.tolist()))&set(map(tuple,dv.tolist())))
            p=torch.randperm(e.N,generator=e.gen(seed));x,t,y=e.examples(e.gen(seed+4),p,3,96*23,16,dv,True);self.assertEqual(len(set((int(z),tuple(a.tolist())) for z,a in zip(x,t))),2208)
            self.assertFalse(set(map(tuple,t.tolist()))&set(map(tuple,e.examples(e.gen(seed+5),p,3,2000,4,tr)[1].tolist())))
            for i in range(16):x=t[torch.arange(len(x)),x];self.assertTrue(torch.equal(x,y[:,i]))
    def test_donor_exclusion(self):
        p=torch.arange(e.N)
        for f in (0,1):self.assertFalse(e.affine(e.examples(e.gen(f),p,f,1024,4)[1]).any())
        t=e.examples(e.gen(2),p,2,512,4)[1];self.assertTrue(((t[:,1]-t[:,0])%e.N==1).all())
    def test_lattice(self):
        g=e.gen(21);p={k:torch.randn((e.N,e.D) if k in ('E','O') else (e.D,e.D),generator=g) for k in e.NAMES};p['Q'][0]=1.
        scales,codes,base=e.lattice(p);rows=e.options(scales,codes);self.assertEqual(len(rows[0]),0)
        results=[]
        for j in range(6):
            v={k:torch.randn((e.D,e.D),generator=g) for k in e.CORE};a=e.snap(v,rows);out,d=e.deliver(a,scales,codes,base);self.assertEqual(d['moves'],[7,8,8]);self.assertTrue(torch.equal(base['E'],out['E']));self.assertTrue(torch.equal(base['O'],out['O']));results.append(d['global_norm'])
        self.assertLess(max(results)-min(results),2e-6)
    def test_optimizer(self):
        g=e.gen(2);p={k:torch.randn((e.N,e.D) if k in ('E','O') else (e.D,e.D),generator=g) for k in e.NAMES};sc,c,b=e.lattice(p);rows=e.options(sc,c);v={k:torch.randn(e.D,e.D,generator=g) for k in e.CORE};a=e.snap(v,rows);J=torch.randn(e.NS,e.NS,generator=g,dtype=torch.double);G=J.T@J;target=e.flatten(v).double();q,before,after=e.optimize_lattice(a,rows,target,G);self.assertLessEqual(after,before+1e-8);e.deliver(q,sc,c,b)
    def test_smoke(self):
        r=e.root(902101,2);self.assertEqual(len(r['arms']),14);self.assertLess(r['jvp_error'],2e-5);self.assertLessEqual(r['rank_objective'][1],r['rank_objective'][0]);self.assertLess(r['dose_spread'],2e-6)
        for arm in r['arms'].values():
            for i in range(5):self.assertEqual(arm['correct'][i]-r['arms']['ptq']['correct'][i],arm['recovery'][i]-arm['corruption'][i])
if __name__=='__main__':unittest.main()
