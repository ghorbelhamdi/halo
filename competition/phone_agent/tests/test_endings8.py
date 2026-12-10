"""phone-mix-v8 family (a): phone_sim/endings8.py (F21 answers after a scroll, F22 after type+Enter)."""
import json
import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_sim import endings8, generate  # noqa: E402
from phone_sim.checks import says_not_done  # noqa: E402
from phone_sim.endings8 import LISTS, Episode8, build_item, ending_problems  # noqa: E402
from phone_sim.episode import run_oracle  # noqa: E402


def frame_re(t):
    return re.compile("^" + ".+".join(re.escape(p) for p in re.split(r"\{[^{}]*\}", t)) + "$", re.S)


class Endings8(unittest.TestCase):
    def test_oracle_and_endings(self):
        for split, seed, group in (("train", 2810000, "F21"), ("train", 2820000, "F22"), ("dev", 500000, "all"),
                                   ("eval", 0, "all")):
            for i in range(25):
                ep = run_oracle(Episode8(split, seed, i, group))
                res = ep.result()
                self.assertTrue(res["success"], (split, seed, i, ep.task.kind8, res["reasons"], res["violations"]))
                self.assertEqual(ending_problems(ep.messages, ep.task), [], (split, i, ep.task.kind8))
                if ep.task.kind8.endswith("_missing"):
                    self.assertTrue(says_not_done(ep.final))
                    scrolls = [m for m in ep.messages if m["role"] == "tool" and m["content"].startswith("Scrolled")]
                    self.assertIn("NOTHING CHANGED", scrolls[-1]["content"])

    def test_deterministic(self):
        for i in range(10):
            a, _ = build_item("train", 2810000, i, "F21")
            b, _ = build_item("train", 2810000, i, "F21")
            self.assertEqual((a.goal, a.answer, a.kind8), (b.goal, b.answer, b.kind8))

    def test_wordings_by_split(self):
        """Train items use the train part of every wording, dev/eval items the held-out part."""
        frames = {p: [frame_re(x["t"]) for k, v in LISTS.items() if k.endswith("_q") for x in v[p]]
                  for p in ("train", "eval")}
        for split, seed, part, other in (("train", 2810000, "train", "eval"), ("dev", 500000, "eval", "train")):
            for i in range(30):
                t, _ = build_item(split, seed, i, "F21" if split == "train" else "all")
                if t.kind8.startswith("web_"):
                    continue
                self.assertTrue(any(f.match(t.goal) for f in frames[part]), t.goal)
                self.assertFalse(any(f.match(t.goal) for f in frames[other]), t.goal)

    def test_no_train_goal_in_eval(self):
        train = set(build_item("train", 2810000, i, "F21")[0].goal for i in range(200))
        train |= set(build_item("train", 2820000, i, "F22")[0].goal for i in range(100))
        for split, seed in (("dev", 500000), ("eval", 0)):
            for i in range(100):
                self.assertNotIn(build_item(split, seed, i, "all")[0].goal, train)

    def test_rows_of_other_suites_unchanged(self):
        """endings8 changes only its own apps' classes: an item of another suite is built as before."""
        before = [json.dumps(generate.spec(generate.build("train", 1000000, i, None, s)[0]), sort_keys=True)
                  for s in ("phone", "shop7", "about7") for i in range(5)]
        for i in range(5):
            build_item("train", 2810000, i, "F21")
            build_item("train", 2820000, i, "F22")
        after = [json.dumps(generate.spec(generate.build("train", 1000000, i, None, s)[0]), sort_keys=True)
                 for s in ("phone", "shop7", "about7") for i in range(5)]
        self.assertEqual(before, after)

    def test_end_aware_only_marks_the_end(self):
        t, dev = build_item("train", 2810000, 2, "F21")
        app = dev.apps[t.app]
        self.assertIsInstance(app, endings8.EndAware)
        self.assertFalse(app.ui.get("ends"))


if __name__ == "__main__":
    unittest.main()
