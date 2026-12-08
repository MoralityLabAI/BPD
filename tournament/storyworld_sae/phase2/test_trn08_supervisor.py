import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import trn08_supervisor as supervisor


class SupervisorTest(unittest.TestCase):
    def test_optional_vram_reserve_stops_the_supervised_worker(self):
        worker = Mock(pid=7)
        worker.poll.return_value = None
        worker.wait.return_value = 15
        process = Mock()
        process.children.return_value = []
        process.memory_info.return_value = SimpleNamespace(rss=4096)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "supervisor.jsonl"
            heartbeat = Path(tmp) / "heartbeat.json"
            args = ["supervisor", "--out", str(receipt), "--heartbeat", str(heartbeat),
                    "--reserve-vram-mib", "768", "--", "worker"]
            with (
                patch.object(supervisor.sys, "argv", args),
                patch.object(supervisor.subprocess, "Popen", return_value=worker),
                patch.object(supervisor, "gpu_memory_sample", return_value=("15216, 700", 0, None)),
                patch.object(supervisor.psutil, "Process", return_value=process),
                patch.object(supervisor.psutil, "virtual_memory", return_value=SimpleNamespace(available=10 * 2**30)),
            ):
                self.assertEqual(supervisor.main(), 1)
            last = json.loads(receipt.read_text().splitlines()[-1])
        self.assertEqual(last["reason"], "gpu_reserve")
        process.terminate.assert_called_once()

    def test_gpu_probe_timeouts_do_not_terminate_the_worker(self):
        worker = Mock(pid=7)
        worker.poll.side_effect = [None, 0]
        worker.wait.return_value = 0
        process = Mock()
        process.children.return_value = []
        process.memory_info.return_value = SimpleNamespace(rss=4096)
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "supervisor.jsonl"
            heartbeat = Path(tmp) / "heartbeat.json"
            args = ["supervisor", "--out", str(receipt), "--heartbeat", str(heartbeat), "--", "worker"]
            with (
                patch.object(supervisor.sys, "argv", args),
                patch.object(supervisor.subprocess, "Popen", return_value=worker),
                patch.object(supervisor.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 10)),
                patch.object(supervisor.psutil, "Process", return_value=process),
                patch.object(supervisor.psutil, "virtual_memory", return_value=SimpleNamespace(available=10 * 2**30)),
                patch.object(supervisor.time, "sleep"),
            ):
                self.assertEqual(supervisor.main(), 0)
            before, after = [json.loads(line) for line in receipt.read_text().splitlines()]
        self.assertEqual(before["gpu_query_error"], "TimeoutExpired")
        self.assertEqual(after["gpu_query_error"], "TimeoutExpired")
        self.assertIsNone(after["reason"])
        self.assertEqual(after["exit_code"], 0)
        process.terminate.assert_not_called()
