import unittest, torch
import experiment as e

class Tests(unittest.TestCase):
    def test_partitions(self):
        for seed in (1,2,3):
            parts=e.splits(seed);self.assertEqual([len(x) for x in parts],[291,48,48,96]);self.assertEqual(len(set(tuple(x) for t in parts for x in t.tolist())),483)
            p=torch.randperm(e.N,generator=e.gen(seed));x,t=e.inputs(p,parts[2],seed+1,2);self.assertEqual(len(set((int(z),tuple(a.tolist())) for z,a in zip(x,t))),96)
    def test_metric(self):
        g=e.gen(3);p={k:torch.randn((e.N,e.D) if k in ('E','O') else (e.D,e.D),generator=g) for k in e.NAMES};sc,c,b=e.lattice(p);x,t=e.inputs(torch.arange(e.N),e.splits(3)[1][:2],2,1);G,h,s,err=e.metric(p,b,(x,t),5);self.assertEqual(G.shape,(e.NS,e.NS));self.assertLess(err,2e-5);self.assertTrue(torch.isfinite(h).all());self.assertGreaterEqual(float(torch.linalg.eigvalsh(G).min()),-1e-8)
    def test_delivery(self):
        g=e.gen(21);p={k:torch.randn((e.N,e.D) if k in ('E','O') else (e.D,e.D),generator=g) for k in e.NAMES};p['Q'][0]=1.;sc,c,b=e.lattice(p);rows=e.options(sc,c);G=torch.eye(e.NS,dtype=torch.double);h=torch.randn(e.NS,generator=g,dtype=torch.double);order=e.schedule(rows,G,h)[:4];self.assertNotIn(0,order)
        doses=[]
        for v in (None,h,-h):
            a=e.fit(rows,order,G,h,v,0 if v is None else e.LAM);q,d=e.deliver(a,sc,c,b,order);doses.append(d['norm']);self.assertEqual(sum(d['moves']),4);self.assertTrue(torch.equal(q['E'],b['E']));self.assertTrue(torch.equal(q['O'],b['O']))
        self.assertLess(max(doses)-min(doses),2e-6);a=e.fit(rows,[],G,h);q,d=e.deliver(a,sc,c,b,[]);self.assertEqual(d['norm'],0)
    def test_fit_objective(self):
        g=e.gen(12);p={k:torch.randn((e.N,e.D) if k in ('E','O') else (e.D,e.D),generator=g) for k in e.NAMES};sc,c,b=e.lattice(p);rows=e.options(sc,c);G=torch.eye(e.NS,dtype=torch.double);h=torch.randn(e.NS,generator=g,dtype=torch.double);a=e.fit(rows,[2],G,h);j,v,_=e.choose(torch.zeros_like(a),rows[2],G,h);self.assertAlmostEqual(float(a[j]),v);self.assertEqual(int(a.count_nonzero()),1)
    def test_smoke(self):
        r=e.root(777111,2);self.assertEqual(len(r['arms']),13);self.assertLess(r['dose_spread'],2e-6);self.assertEqual(r['budget'],len(r['rows']));self.assertLessEqual(r['selection'][r['budget']],r['selection'][0]);self.assertLessEqual(r['cal_fit']['nonlinear'],r['cal_fit']['residual']+1e-6)
        for arm in r['arms'].values():
            for i in range(5):self.assertEqual(arm['correct'][i]-r['arms']['ptq']['correct'][i],arm['recovery'][i]-arm['corruption'][i])
if __name__=='__main__':unittest.main()
