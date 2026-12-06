import gzip
import json
from pathlib import Path
import tempfile
import unittest

from collate import file_sha
from recover_remote import APPROVAL, project, recover


class RecoveryProjectionTests(unittest.TestCase):
    def wrapper(self, script):
        return "text(await tools.exec_command({cmd:" + json.dumps(script) + "}))"

    def result(self, stdout, exit_code=0):
        return {"text": json.dumps({"output": stdout, "exit_code": exit_code})}

    def test_unit_test_projection_contains_only_count_and_status(self):
        command = "python -m unittest experiments.fixture.tests.test_contracts -v"
        script = ("raise SystemExit(subprocess.call([sys.executable,'-X','utf8','-B','-m',"
                  "'unittest','experiments.fixture.tests.test_contracts','-v']))")
        payload = "test_fixture ... ok\r\nRan 3 tests in 0.100s\r\nOK\r\n"
        self.assertEqual(project(self.wrapper(script), [self.result(payload)], command),
                         {"tests_passed": 3, "exit_code": 0})

    def test_gpu_projection_handles_crlf_in_plain_and_structured_output(self):
        command = "nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader"
        sample = "NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, 1082 MiB, 2881 MiB\r\n"
        expected = {"device_family": "RTX 3050", "total_mib": 4096, "used_mib": 1082, "free_mib": 2881}
        self.assertEqual(project(self.wrapper(command), [{"text": sample}], command), expected)
        self.assertEqual(project(self.wrapper(command), [self.result(sample)], command),
                         {**expected, "exit_code": 0})

    def test_rejects_sealed_sibling_and_ambiguous_results(self):
        command = "python -m unittest discover -s experiments/fixture/tests -v"
        result = self.result("Ran 3 tests in 0.100s\r\nOK\r\n")
        with self.assertRaisesRegex(ValueError, "custody"):
            project(self.wrapper(command), [result, self.result("sealed evaluation")], command)
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            project(self.wrapper(command), [result, result], command)
        with self.assertRaisesRegex(ValueError, "sibling"):
            project(self.wrapper(command + "; " + command.replace("fixture", "other")), [result], command)

    def test_nonzero_exit_does_not_verify_passing_fixture(self):
        command = "python -m unittest discover -s experiments/fixture/tests -v"
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            project(self.wrapper(command), [self.result("Ran 3 tests in 0.100s\r\nOK\r\n", 1)], command)

    def test_recovery_rejects_approval_quotes_and_duplicate_results(self):
        command = "python -m unittest discover -s experiments/fixture/tests -v"
        call = {"type": "custom_tool_call", "call_id": "a", "name": "exec", "input": self.wrapper(command)}
        result = {
            "type": "custom_tool_call_output", "call_id": "a",
            "output": [self.result("Ran 3 tests in 0.100s\nOK\n")],
        }
        review = {
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": APPROVAL}],
        }
        plan = [{
            "id": "fixture", "session_id": "session", "call_line": 1, "result_line": 2,
            "family": "BPD", "campaign": "fixture", "command": command,
            "observation": {"tests_passed": 3, "exit_code": 0},
        }]
        with tempfile.TemporaryDirectory() as root:
            archive = Path(root) / "events.jsonl.gz"
            for extra, expected_error in ((review, "approval transcripts"), (result, "unique direct result")):
                with gzip.open(archive, "wt", encoding="utf-8") as stream:
                    for line, event in enumerate((call, result, extra), 1):
                        stream.write(json.dumps({
                            "session_id": "session", "source_line": line,
                            "event_type": event["type"], "payload": event,
                        }) + "\n")
                with self.assertRaisesRegex(ValueError, expected_error):
                    recover(archive, file_sha(archive), "1" * 40, plan)



if __name__ == "__main__":
    unittest.main()
