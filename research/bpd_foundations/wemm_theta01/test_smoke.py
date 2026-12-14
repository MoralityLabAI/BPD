import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from download_wemm import verify
from smoke_wemm_windows import DIMENSIONS, EMBEDDING_TOKEN, TEXTS, validate


class CheckpointVerification(unittest.TestCase):
    def test_rejects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "model.gguf"
            file.write_bytes(b"GGUF")
            verify(file, 4, hashlib.sha256(b"GGUF").hexdigest())
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify(file, 4, hashlib.sha256(b"XXXX").hexdigest())


class EmbeddingVerification(unittest.TestCase):
    def write_receipt(self, root, replace_case=None):
        rows = {
            name: {
                "token_ids": [35, EMBEDDING_TOKEN],
                "vectors": {"full": [1.0] + [0.0] * (DIMENSIONS - 1)},
            }
            for name in TEXTS
        }
        if replace_case:
            rows.update(replace_case)
        receipt = root / "response.json"
        receipt.write_text(json.dumps(rows), encoding="utf-8")
        return receipt

    def test_persists_only_valid_float32_vectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt = self.write_receipt(root)
            result = validate(receipt, root)
            vector = (root / "dog.f32").read_bytes()
            self.assertEqual(len(vector), 4 * DIMENSIONS)
            self.assertEqual(struct.unpack_from("<f", vector)[0], 1.0)
            self.assertTrue(result["repeat_bitwise_equal"])

    def test_rejects_wrong_terminal_token_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt = self.write_receipt(root, {"dog": {"token_ids": [35], "vectors": {"full": []}}})
            with self.assertRaisesRegex(ValueError, "Incorrect final token"):
                validate(receipt, root)
            self.assertFalse(list(root.glob("*.f32")))


if __name__ == "__main__":
    unittest.main()
