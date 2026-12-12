import sys
import unittest
from mechinterp.bpd.experiments.probabilistic_recurrence.parity_supervisor import run

@unittest.skipUnless(sys.platform == 'win32', 'Windows job objects required')
class ResourceSupervisorTest(unittest.TestCase):
    def test_ready_deadline(self):
        script="import time; print('READY test',flush=True); time.sleep(3)"
        result=run([sys.executable,'-c',script],timeout=0.2,ready=True,setup_timeout=30)
        self.assertEqual(result['status'],'timeout')
        self.assertIn('READY test',result['stdout'])
        self.assertEqual(result['hard_working_set_limit_bytes'],6*1024**3)
        self.assertEqual(result['job_commit_limit_bytes'],6*1024**3)
        self.assertTrue(result['working_set_flags'] & 0x4)
        self.assertLess(result['arm_wall_seconds'],2)
    def test_success(self):
        result=run([sys.executable,'-c',"print('READY test',flush=True); print('done',flush=True)"],timeout=10,ready=True,setup_timeout=30)
        self.assertEqual(result['status'],'completed')
        self.assertIn('done',result['stdout'])

if __name__=='__main__': unittest.main()
