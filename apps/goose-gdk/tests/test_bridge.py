import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "bridge", Path(__file__).resolve().parents[1] / "bridge.py")
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class PacketTests(unittest.TestCase):
    def test_no_sealed_profile(self):
        with self.assertRaises(ValueError):
            bridge.profile_sources("arg03-test")
        for profile in bridge.PROFILES:
            self.assertTrue(all("arg03" not in str(p).lower()
                                for p in bridge.profile_sources(profile)))

    def test_exclusive_write_and_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            bridge.write_packet({"profile": "schedule"}, path)
            self.assertEqual(json.loads(path.read_bytes()), {"profile": "schedule"})
            with self.assertRaises(FileExistsError):
                bridge.write_packet({}, path)
            with self.assertRaises(ValueError):
                bridge.write_packet({"x": "a" * bridge.MAX_PACKET}, Path(tmp) / "large")
            self.assertFalse((Path(tmp) / "large").exists())

    def test_reject_wrong_ink_scope(self):
        with self.assertRaises(ValueError):
            bridge.summarize("ink-source", {"schema": "bpd/ink-bpd06-source-fixture/v1",
                "evidence_class": "TRAINED_MODEL"})

    def test_reject_wrong_exact_domain(self):
        with self.assertRaises(ValueError):
            bridge.summarize("collatz", {
                "schema": "BPD-COL-01/exact-finite-observability/v1",
                "aggregate": {"roots": 1, "states": 1}})


if __name__ == "__main__":
    unittest.main()
