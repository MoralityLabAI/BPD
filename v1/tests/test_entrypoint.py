"""Check the dependency boundary and the public baseline entry point."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


class EntryPointTests(unittest.TestCase):
    def test_import_does_not_load_neural_dependencies(self):
        subprocess.run([
            sys.executable, "-S", "-c",
            "import sys, v1; assert 'torch' not in sys.modules; "
            "assert 'mechinterp.bpd' not in sys.modules; assert callable(v1.load_legacy)",
        ], cwd=ROOT, check=True)

    def test_unknown_private_attribute_stays_local(self):
        import v1
        with self.assertRaises(AttributeError):
            getattr(v1, "_missing_attribute")


if __name__ == "__main__":
    unittest.main()
