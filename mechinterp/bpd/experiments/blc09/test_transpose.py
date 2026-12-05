import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import transpose as t
class Tests(unittest.TestCase):
    def test_registry_and_exact_inverse(self):
        seen=set();checks=0
        for c in t.registry(64,t.DEPTHS):
            for h in (c['graph_hash'],c['inverse_hash']):
                self.assertNotIn(h,seen);seen.add(h);self.assertGreaterEqual(int(h,16)%10,8)
            self.assertEqual(t.invert(t.invert(c['graph'])),c['graph'])
            for x in range(8):
                y=t.solve(dict(direction='forward',rows=c['graph'],node=x))
                self.assertEqual(t.solve(dict(direction='forward',rows=t.invert(c['graph']),node=y)),x);checks+=1
            for a in t.ARMS:
                task,y=t.task_for(c,a);self.assertEqual(t.solve(task),y)
            self.assertEqual(t.task_for(c,'inverse_indexed'),t.task_for(c,'indexed_repeat'))
        self.assertEqual(checks,1024);self.assertEqual(len(seen),256)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            args=['transpose.py','--roots','1','--out',d]
            with patch('sys.argv',args):self.assertEqual(t.main(),0)
            b=(Path(d)/'calls.jsonl').read_bytes()
            with patch('sys.argv',args):self.assertEqual(t.main(),0)
            self.assertEqual(b,(Path(d)/'calls.jsonl').read_bytes())
    def test_interruption(self):
        with tempfile.TemporaryDirectory() as d:
            args=['transpose.py','--roots','1','--out',d]
            with patch('sys.argv',args),patch.object(t,'reference',side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):t.main()
            with patch('sys.argv',args):self.assertEqual(t.main(),0)
            rs=t.read_rows(Path(d)/'scores.jsonl');self.assertEqual(sum(r['exact'] for r in rs),3)
            self.assertEqual(sum(r['response'].get('error')=='unknown_interrupted_attempt' for r in rs),1)
    def test_failure_cost_and_preflight(self):
        rs=[]
        for a in t.ARMS:
            rs.append(dict(root=t.SEED,depth=4,cap=512,arm=a,exact=a!='inverse_search',response={'usage':dict(prompt_tokens=10,completion_tokens=512,total_tokens=522),'finish':'stop' if a!='inverse_search' else 'length'}))
        p=t.behavioral_pilot(rs,1);self.assertEqual(p['pilot'][0]['paired_effect'],'1');self.assertEqual(p['pilot'][0]['sham_effects'],['0'])
        g=next(g for g in t.report(rs,4,'mock')['groups'] if g['arm']=='inverse_search');self.assertIsNone(g['tokens_per_exact']);self.assertEqual(g['usage']['total_tokens'],522)
        self.assertIsNone(t.behavioral_pilot(rs[:-1],1))
if __name__=='__main__':unittest.main()
