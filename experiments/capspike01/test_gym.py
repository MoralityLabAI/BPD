import unittest
import gym


class TestGym(unittest.TestCase):
    def test_registered_roots_and_exact_rewards(self):
        seen = set()
        for split, n in gym.SPLITS.items():
            for i in range(n):
                r = gym.make_task(split, i)
                self.assertEqual(r, gym.make_task(split, i))
                self.assertNotIn(r["task_sha256"], seen)
                seen.add(r["task_sha256"])
                best = gym.oracle(r["task"])
                self.assertEqual(len(best), 1)
                for m in gym.candidates(r["task"]):
                    self.assertEqual(gym.grade(r, "Answer: " + m), int(m == best[0]))
        self.assertEqual(len(seen), 1152)

    def test_known_trace(self):
        t = {"p": 5, "steps": 2, "base": [0,0], "donor": [2,1],
             "A": [[1,1],[0,1]], "bias": [1,0], "readout": [1,0], "target": [2,4]}
        self.assertEqual(gym.trace(t, "01"), [2,4])
        self.assertEqual(gym.oracle(t), ["01"])

    def test_parse_and_admission(self):
        r = gym.make_task("train", 0)
        good = "Answer: " + gym.oracle(r["task"])[0]
        self.assertEqual(gym.grade(r, good), 1)
        for bad in [good + "\nextra", "x" + good, good + "0", ""]:
            self.assertEqual(gym.grade(r, bad), 0)
        self.assertEqual(gym.grade(r, good, False), 0)
        self.assertIsNotNone(gym.distill_record(r, good, "teacher"))
        d = gym.make_task("dev", 0)
        self.assertIsNone(gym.distill_record(d, "Answer: " + gym.oracle(d["task"])[0], "teacher"))

    def test_free_only(self):
        self.assertEqual(gym.require_free(gym.FREE_MODEL), gym.FREE_MODEL)
        with self.assertRaises(ValueError): gym.require_free("thinkingmachines/Inkling-2-Mini")
        with self.assertRaises(ValueError): gym.make_task("confirm", 0)

    def test_rl_alignment(self):
        self.assertEqual(gym.advantages([1,0,1,0]), [.5,-.5,.5,-.5])
        self.assertEqual(gym.advantages([0,0]), [0,0])
        x, y = gym.rl_arrays([1,2,3], [4,5], [-1.,-2.], .5)
        self.assertEqual(x, [1,2,3,4])
        self.assertEqual(y, {"target_tokens": [2,3,4,5], "logprobs": [0.,0.,-1.,-2.], "advantages": [0.,0.,.5,.5]})
        with self.assertRaises(ValueError): gym.rl_arrays([1], [2], [], 1)

    def test_context_budget(self):
        render = lambda bs: "|".join(v for _, v in bs)
        packed, ids = gym.pack_context([("a","123")], [("b","12345"),("c","4")], render, len, 5)
        self.assertEqual((packed, ids), ("123|4", ["a","c"]))
        with self.assertRaises(ValueError): gym.pack_context([("a","123")], [], render, len, 2)
        with self.assertRaises(ValueError): gym.pack_context([("a","1")], [("a","2")], render, len, 5)

    def test_retention(self):
        self.assertAlmostEqual(gym.retention(.2,.6,.1,.42), .8)
        self.assertIsNone(gym.retention(.6,.5,.1,.9))
        with self.assertRaises(ValueError): gym.retention(2,.5,.1,.9)


if __name__ == "__main__":
    unittest.main()
