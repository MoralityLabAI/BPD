import json
import unittest

from merge_recovery import deduplicate
from recover_remote import pair_fingerprint


class RecoveryMergeTests(unittest.TestCase):
    command = "python -m unittest experiments.fixture.tests.test_contracts -v"
    gpu = "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"

    def local(self, command, output, campaign="fixture"):
        call = "text(await tools.exec_command({cmd:" + json.dumps(command) + "}))"
        result = str([{"text": json.dumps({"exit_code": 0, "output": output})}])
        return {
            "id": "local", "campaigns": [campaign], "events": [{
                "kind": "tool_pair",
                "call": {"line": 11, "text": call},
                "result": {"line": 12, "text": result},
            }],
        }

    def remote(self, command, observation, campaign="fixture"):
        return {
            "id": "op", "command": command, "observation": observation, "campaign": campaign,
            "evidence": {"session_id": "remote", "call_line": 21, "result_line": 22, "pair_sha256": "a" * 64},
        }

    def test_cross_session_exact_pair_and_normalized_fixture_duplicates(self):
        local = self.local(self.command, "Ran 3 tests in 1.0s\r\nOK\r\n")
        remote = self.remote(self.command, {"exit_code": 0, "tests_passed": 3})
        event = local["events"][0]
        fingerprint = pair_fingerprint(event["call"]["text"], event["result"]["text"])
        kept, dropped, stats = deduplicate([local], [remote], {"op": fingerprint})
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["reason"], "local_observable_pair_fingerprint")
        self.assertEqual(stats["local_tool_pairs_checked"], 1)
        kept, dropped, _ = deduplicate([local], [remote], {})
        self.assertEqual(kept, [])
        self.assertEqual(dropped[0]["reason"], "local_projected_operation")

    def test_gpu_observation_is_not_collapsed_across_campaigns(self):
        local = self.local(self.gpu, "NVIDIA GeForce RTX 3050 Laptop GPU, 610.62, 4096 MiB\n",
                           "other-campaign")
        remote = self.remote(self.gpu, {"exit_code": 0, "device_family": "RTX 3050", "total_mib": 4096})
        kept, dropped, stats = deduplicate([local], [remote], {})
        self.assertEqual(kept, [remote])
        self.assertEqual(dropped, [])
        self.assertEqual(stats["remote_operations_with_comparable_local_projections"], 1)


if __name__ == "__main__":
    unittest.main()
