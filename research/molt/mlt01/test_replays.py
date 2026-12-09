"""Distinguish cached-forward parity from reproduction on another host."""
import unittest

if __package__:
    from .audit_replays import parity_gate
else:
    from audit_replays import parity_gate


class ReplayGateTests(unittest.TestCase):
    def test_parity_status_is_independent_of_combined_replay_failure(self):
        original = dict(saved_cache_hashes_unchanged=True, donor_argmax_disagreements=0,
                        recipient_argmax_disagreements=0, donor_max_abs_logit_error=2.5510787963867188e-5,
                        recipient_max_abs_logit_error=1.9788742065429688e-5,
                        identity_max_abs_logit_error=0., full_donor_max_abs_logit_error=0.)
        hosted = dict(original, donor_max_abs_logit_error=8.106231689453125e-6,
                      recipient_max_abs_logit_error=1.5974044799804688e-5)
        self.assertFalse(parity_gate(original))
        self.assertTrue(parity_gate(hosted))
        # Both runs can have replay['passed']=False for different numeric gates.
        self.assertNotEqual(parity_gate(original), parity_gate(hosted))


if __name__ == "__main__":
    unittest.main()
