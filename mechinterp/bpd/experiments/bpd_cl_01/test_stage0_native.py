import unittest

import stage0_native as replay


class NativeReceiptTests(unittest.TestCase):
    def test_batch_order_and_measured_rows(self):
        lines = [
            "[weights] retained setup diagnostics\n",
            "[batch] row=0 prompt=5 gen=2 prefill=1.10ms decode=2.03ms\n",
            "TOKENS: 23,200006\n",
        ]
        self.assertEqual(
            list(replay.parse_lines(lines)), [(5, [23, 200006], 1.10, 2.03)]
        )
        with self.assertRaisesRegex(ValueError, "ordinal"):
            list(replay.parse_lines([lines[1].replace("row=0", "row=1"), lines[2]]))
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(replay.parse_lines(lines[:-1]))

    def test_retains_first_failed_token_and_early_stop(self):
        old = {"generated_token_ids": [25] * 384, "stop_reason": "cap"}
        wrong = [25] * 17 + [26, 200006]
        self.assertEqual(
            replay.prefix_check(old, wrong),
            {
                "exact": False,
                "first_difference": 17,
                "original_id": 25,
                "replay_id": 26,
            },
        )
        self.assertTrue(replay.prefix_check(old, [25] * 384 + [200006])["exact"])
        self.assertTrue(replay.prefix_check(old, [25] * 1536)["exact"])

    def test_eos_controls_compare_all_ids(self):
        old = {"generated_token_ids": [23, 200006], "stop_reason": "eos"}
        self.assertTrue(replay.prefix_check(old, [23, 200006])["exact"])
        self.assertFalse(replay.prefix_check(old, [24, 200006])["exact"])
        with self.assertRaisesRegex(ValueError, "neither EOS nor cap"):
            replay.stop_reason([23], 1536)


if __name__ == "__main__":
    unittest.main()
