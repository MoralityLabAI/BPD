"""Offline regression coverage for the published boundary recount."""

import unittest

import recount_boundaries as recount


class PublishedBoundaryRecount(unittest.TestCase):
    def test_failure_classes_preserve_capped_scoring_rule(self):
        parse = recount.run.strict_answer
        cases = (
            ("length", None, False, "truncated"),
            ("length", '{"answer": 3}', False, "truncated"),
            ("length", '{"answer": 3}', True, "exact"),
            ("length", '{"answer": 4}', True, "usable_wrong"),
            ("stop", '{"answer": true}', False, "malformed"),
            ("stop", '{"answer": 4}', False, "usable_wrong"),
            (None, None, False, "other"),
        )
        for finish, body, accept_capped, expected in cases:
            with self.subTest(finish=finish, body=body, accept_capped=accept_capped):
                self.assertEqual(recount.classify(finish, parse, body, 3, accept_capped), expected)

    def test_published_matched_outcomes_and_denominators(self):
        campaign = recount.audit08(recount.archive_path("blc08"))
        compact = campaign["dev8"]["comparisons"]["chunk"]
        self.assertEqual((compact["pairs"], compact["compact_only"], compact["control_only"]), (128, 2, 18))
        self.assertEqual(compact["control_only_compact_failure"], {"truncated": 18})
        self.assertEqual(
            [(r["root"], r["depth"], r["budget"]) for r in campaign["dev8"]["compact_only_wins"]],
            [(202612051803, 12, 1024), (202612051807, 12, 1024)],
        )
        fresh = campaign["size"]["arms"]
        self.assertEqual((fresh["full"]["exact"], fresh["full"]["tokens"], fresh["full"]["calls"]), (8, 9530, 8))
        self.assertEqual((fresh["chunk_adaptive"]["exact"], fresh["chunk_adaptive"]["tokens"],
                          fresh["chunk_adaptive"]["calls"]), (8, 14150, 27))
        self.assertIsNone(fresh["chunk_2"]["tokens_per_exact"])
        tied = [r for r in campaign["dev8"]["conditions"] if r["arm"] == "chunk"
                and r["compact"]["exact"] == r["full"]["exact"] > 0]
        self.assertEqual(len(tied), 8)
        self.assertTrue(all(r["full"]["tokens_per_exact"] < r["compact"]["tokens_per_exact"] for r in tied))

    def test_blc07_keeps_repeated_cases_separate_from_roots(self):
        campaign = recount.audit07(recount.archive_path("blc07"))
        self.assertEqual(len(campaign["development_roots"]), 72)
        self.assertEqual(campaign["development_cases"], 160)
        self.assertEqual(sum(row["cells"] for row in campaign["arms"]), 2112)
        self.assertEqual(sum(row["finish_length"] - row["truncated"] for row in campaign["arms"]), 2)
        comparisons = [r for r in campaign["comparisons"] if r["treatment"] == "bidirectional"]
        self.assertEqual(
            tuple(sum(row[key] for row in comparisons) for key in ("pairs", "compact_only", "control_only")),
            (160, 15, 50),
        )


if __name__ == "__main__":
    unittest.main()
