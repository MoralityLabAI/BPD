import copy, json, unittest
from pathlib import Path
import numpy as np
from adapter import *

# Exact retained fields from INK-BPD-06. The repository run uses the original
# fixture; the standalone bundle contains the transcribed, reviewed extract.
def source_fixture():
    here=Path(__file__).resolve().parent
    source=here.parent.parent / 'inkling_component_flow/evidence/source_fixture.json'
    if not source.exists():source=here / 'source_fixture_extract.json'
    return json.loads(source.read_text())


def mock_capture():
    # Fake metadata only for exercising plumbing; never reported as native evidence.
    cs=copy.deepcopy(source_fixture()['cases']);sp={}
    for i,c in enumerate(cs):
        r='fixture-dev' if i==0 else 'fixture-confirm';sp[r]='dev' if i==0 else 'confirm'
        for site in (c['flow']['writer_site'],c['flow']['reader_site'],c['flow']['reader_spec']['site']):site['root_id']=r
    return dict(schema='gg-bpd08/native-capture/v1',evidence_class='NATIVE_CAPTURE_DECLARED',checkpoint_sha256='1'*64,decomposition_sha256='2'*64,hook_sha256='3'*64,split_sha256=digest(sp),root_split=sp,cases=cs,endpoint_spec=dict(type='frozen_logit_contrasts',dimension=1,definition='mock scalar for plumbing only'))

class Tests(unittest.TestCase):
    def test_original_reader_replay(self):
        for c in source_fixture()['cases']:inspect(c)
    def test_finite_difference(self):
        for c in source_fixture()['cases']:
            f=c['flow'];sp=f['reader_spec'];a=f['block2'];b=np.array(f['block3']);_,_,J,Jb=reader(sp,a,b)
            for u in np.eye(4):
                gp,bp,*_=reader(sp,a,b+1e-5*u);gm,bm,*_=reader(sp,a,b-1e-5*u)
                close((gp-gm)/2e-5,J@u,'FD gap',1e-9);close((bp-bm)/2e-5,Jb@u,'FD beta',1e-9)
    def test_radial_match(self):
        for c in source_fixture()['cases']:
            x=inspect(c)
            for i in range(2):
                u,v=directions(x,i);self.assertGreater(np.linalg.norm(u-v),1e-6)
                for s in [-.125,.125]:close(np.linalg.norm(x['b']+s*u),np.linalg.norm(x['b']+s*v),'radius')
    def test_reciprocal_gauge(self):
        V=np.eye(2);U=np.array([[1.,0,0,0],[0,.25,0,.25]]);x=np.array([1.,.5]);scale=np.array([-3.,7.]);close((x@V)[:,None]*U,(x@(V*scale))[:,None]*(U/scale[:,None]),'gauge')
    def test_corrupt_receipt(self):
        for key in ['gap','gap_gradient_block3']:
            c=copy.deepcopy(source_fixture()['cases'][0]);c['flow']['reader'][key]=np.zeros_like(c['flow']['reader'][key]).tolist()
            with self.assertRaises(ValueError):inspect(c)
        c=copy.deepcopy(source_fixture()['cases'][0]);c['flow']['physical_writes'][0][0]+=.1
        with self.assertRaises(ValueError):inspect(c)
    def test_plan_deterministic_and_disjoint(self):
        c=mock_capture();p=plan(c,1);self.assertEqual(p,plan(c,1));self.assertEqual(len(p['sites']),1)
        with self.assertRaises(ValueError):plan(source_fixture(),1)
        c['root_split']['fixture-dev']='confirm'
        with self.assertRaises(ValueError):plan(c,1)
    def test_plan_outcomes_fail_closed(self):
        p=plan(mock_capture(),1);rows=[]
        for s in p['sites']:
            for q in s['requests']:
                rows.append(dict(site_id=s['site_id'],component=q['component'],kind=q['kind'],sign=q['sign'],requested_delta_sha256=q['delta_sha256'],delivered_delta=q['delta'],task_correct=True,contrasts=[q['sign']*.1]))
        o=dict(schema='gg-bpd08/native-outcomes/v1',plan_sha256=p['plan_sha256'],endpoint_sha256=p['endpoint_sha256'],clean_task_correct={s['site_id']:True for s in p['sites']},rows=rows);result=evaluate(p,o);self.assertEqual(result['root_count'],1)
        for bad in [rows[:-1],rows+rows[:1]]:
            with self.assertRaises(ValueError):evaluate(p,dict(o,rows=bad))
        bad=copy.deepcopy(rows);bad[0]['delivered_delta']=[0]*4
        with self.assertRaises(ValueError):evaluate(p,dict(o,rows=bad))
    def test_atlas(self):
        for c in source_fixture()['cases']:
            x=inspect(c);a=atlas(x,[0,1]);self.assertEqual(a['rank'],2);self.assertEqual(a['charts'][0]['dimension'],2);close(sum(z['energy'] for z in a['charts']),1.,'energy')

if __name__=='__main__':unittest.main()
