import itertools
import unittest
import witness as w


class TestWitness(unittest.TestCase):
    def test_deterministic_public_roots(self):
        seen = set()
        for split, (dims, p, count) in w.SPLITS.items():
            for n in dims:
                for i in range(count):
                    record = w.make_task(split, n, i)
                    self.assertEqual(record, w.make_task(split, n, i))
                    self.assertNotIn(record["task_sha256"], seen)
                    seen.add(record["task_sha256"])
                    self.assertEqual(set(record["task"]), {"C", "b", "p", "k"})
                    self.assertEqual(record["task"]["p"], p)
        with self.assertRaises(KeyError): w.make_task("confirm", 8, 0)

    def test_multiple_valid_and_unsatisfiable(self):
        t = {"C": [[1,1,2,2]], "b": [1], "p": 3, "k": 1}
        self.assertTrue(w.verify(t, "1000"))
        self.assertTrue(w.verify(t, "0100"))
        self.assertFalse(w.verify(t, "1011"))
        self.assertTrue(w.verify(t, w.mitm(t)[0]))
        t = {"C": [[0,0,0,0]], "b": [1], "p": 3, "k": 1}
        self.assertIsNone(w.mitm(t)[0])
        self.assertIsNone(w.exhaustive(t)[0])

    def test_exhaustive_agreement_all_small_rhs(self):
        for cols in itertools.product(range(3), repeat=4):
            for b in range(3):
                for k in range(3):
                    t = {"C": [list(cols)], "b": [b], "p": 3, "k": k}
                    a, _ = w.exhaustive(t)
                    m, _, _ = w.mitm(t)
                    self.assertEqual(a is None, m is None)
                    if m is not None:
                        self.assertTrue(w.verify(t, m))

    def test_exact_budget_and_malformed(self):
        t = {"C": [[1,1,1]], "b": [2], "p": 3, "k": 2}
        self.assertTrue(w.verify(t, "110"))
        for bad in ["1", "11x", "111", "000", [1,1,0], None]:
            self.assertFalse(w.verify(t, bad))
        r = {"task": t}
        self.assertTrue(w.grade(r, "work\nAnswer: 110"))
        self.assertFalse(w.grade(r, "Answer: 110\nextra"))
        self.assertFalse(w.grade(r, "Answer: 110", False))

    def test_public_multirow_and_ood(self):
        for split in ("dev", "transfer_mod", "transfer_dim", "transfer_joint"):
            for n in w.SPLITS[split][0]:
                for i in range(2):
                    t = w.make_task(split, n, i)["task"]
                    self.assertTrue(w.verify(t, w.mitm(t)[0]))
                    if n <= 16:
                        self.assertTrue(w.verify(t, w.exhaustive(t)[0]))

    def test_teacher_certificate_no_substitution(self):
        r = w.make_task("train", 8, 0)
        t = r["task"]
        mask = w.mitm(t)[0]
        order = [i for i, v in enumerate(mask) if v == "1"][::-1]
        cert = w.certificate(t, mask, order)
        self.assertTrue(w.verify_certificate(t, cert))
        accepted = w.admit_teacher(r, cert, True, "teacher")
        self.assertEqual(accepted["completion"], w.canonical(cert))
        self.assertEqual(accepted["prompt"], w.certificate_prompt(r))
        self.assertIsNone(w.admit_teacher({**r, "task_sha256": "bad"}, cert, True, "teacher"))
        self.assertIsNone(w.admit_teacher({**w.make_task("dev", 8, 0), "split": "train"}, cert, True, "teacher"))
        self.assertIsNone(w.admit_teacher(r, cert, False, "teacher"))
        self.assertIsNone(w.admit_teacher({**r, "split": "dev"}, cert, True, "teacher"))
        bad = {**cert, "residues": [[999]] * len(order)}
        self.assertFalse(w.verify_certificate(t, bad))
        self.assertIsNone(w.admit_teacher(r, bad, True, "teacher"))
        self.assertFalse(w.verify_certificate(t, {**cert, "order": [True]*len(order)}))


if __name__ == "__main__":
    unittest.main()
