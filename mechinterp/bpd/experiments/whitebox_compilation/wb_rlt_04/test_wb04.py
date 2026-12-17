import unittest
from wb04 import *
class Test(unittest.TestCase):
 def test_canonical(self):
  self.assertEqual(len(R),38);p,_=witnesses(np.random.default_rng(4))
  for r in RULES:
   if r not in R:self.assertTrue(np.array_equal(proposal(p,r),proposal(p,(r[0],r[1],0))))
 def test_witness(self):
  p,m=witnesses(np.random.default_rng(5));self.assertEqual(p.shape,(24,81,9))
  for s,a in zip(p,m):
   t=np.array(a['completion'])-1;self.assertTrue(s[np.arange(81),t].all());self.assertTrue((np.sort(t[U],axis=-1)==np.arange(9)).all())
 def test_weight(self):
  p=np.zeros((3,2,81,9),bool);p[0,0,0,0]=1;p[2,1,0,0]=1;w=np.array([[0,0,1],[0,0,1],[1,1,0]],float);h=np.arange(3)
  self.assertAlmostEqual(*acquisition_scores(p,h,w,'entropy'));self.assertGreater(acquisition_scores(p,h,w,'weighted')[1],acquisition_scores(p,h,w,'weighted')[0])
 def test_medoid(self):
  w=np.array([[0,1,1],[1,0,.1],[1,.1,0]]);self.assertEqual(medoid(np.arange(3),w),1)
 def test_null(self):
  p=np.zeros((3,2,81,9),bool);w=np.ones((3,3));h=np.arange(3)
  for method in ['weighted','entropy','bitvar']:self.assertTrue(np.all(acquisition_scores(p,h,w,method)==0))
 def test_calibration(self):
  c=json.loads(Path('run/calibration.json').read_text());a=np.array(c['cost']);self.assertTrue(np.array_equal(a,a.T));self.assertTrue(np.all(np.diag(a)==0));self.assertTrue(np.all((a>=0)&(a<=1)))
if __name__=='__main__':unittest.main()
