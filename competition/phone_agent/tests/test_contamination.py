"""contamination.py: suite and start-state sets, and the check over every suite."""
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import contamination as C  # noqa: E402
from phone_sim import generate  # noqa: E402


def exported_seeds():
    """(suite, variant) -> train seeds, read from the export scripts and tools/build_v2.py."""
    out = {}

    def add(suite, variant, seed):
        out.setdefault((suite or "phone", variant), set()).add(seed)
    for name in ("export_v4.sh", "export_v5.sh", "export_v6.sh", "export_v7.sh"):
        with open(os.path.join(HERE, "train", name), encoding="utf-8") as f:
            for line in f:
                if line.startswith("python3 export.py --split train"):
                    su = re.search(r"--suite (\S+)", line)
                    va = re.search(r"--variant (\S+)", line)
                    add(su and su.group(1), va and va.group(1), int(re.search(r"--seed (\d+)", line).group(1)))
                m = re.match(r"ex F\d+ (\S+) \d+ \d+ (\d+)", line)
                if m:   # ex(): the suite at the seed, and in background mode at the seed + 10000
                    add(m.group(1), None, int(m.group(2)))
                    add(m.group(1), "background", int(m.group(2)) + 10000)
    with open(os.path.join(HERE, "tools", "build_v2.py"), encoding="utf-8") as f:
        for args in re.findall(r'\("F\d+", "F\w+", \[([^\]]*)\]', f.read()):
            su = re.search(r'"--suite", "(\w+)"', args)
            va = re.search(r'"--variant", "(\w+)"', args)
            add(su and su.group(1), va and va.group(1), int(re.search(r'"--seed", "(\d+)"', args).group(1)))
    return out


class Specs(unittest.TestCase):
    def test_suite_and_variant_fields(self):
        self.assertEqual(C.parse("train:1000000:5"), ("train", 1000000, 5, "phone", None))
        self.assertEqual(C.parse("eval:0:3:clock"), ("eval", 0, 3, "clock", None))
        self.assertEqual(C.parse("train:1810000:2:clock:background"), ("train", 1810000, 2, "clock", "background"))
        for bad in ("train:1000000", "eval:0:3:nosuch", "eval:0:3:phone:nosuch", "eval:1000000:3"):
            with self.assertRaises(ValueError):
                C.parse(bad)

    def test_item_is_the_one_of_its_suite_and_variant(self):
        for suite, variant in (("web7", None), ("clock", "background"), ("phoneq", "start")):
            x = C.item("eval", 0, 3, suite, variant)
            task, _ = generate.build("eval", 0, 3, variant, suite)
            self.assertEqual(x["goal"], task.goal)
            self.assertEqual(x["family"], task.family)
        self.assertEqual(C.item("eval", 0, 3)["id"], "eval:0:3")
        self.assertEqual(C.load(["eval:0:2:clock:start"])[1]["id"], "eval:0:1:clock:start")


class EverySuite(unittest.TestCase):
    def test_every_suite_and_start_state_is_paired(self):
        jobs = C.suite_sets(10, 2)
        self.assertEqual(len(jobs), len(generate.SUITES) * 3)
        self.assertEqual(set((j[0], j[1]) for j in jobs),
                         set((s, v) for s in generate.SUITES for v in (None, "background", "start")))
        for suite, variant, a, b, exported in jobs:
            self.assertEqual(sum(C.parse(s)[2] for s in a), 10)
            for s in a:
                p = C.parse(s)
                self.assertEqual((p[0], p[3], p[4]), ("train", suite, variant))
            self.assertEqual([C.parse(s)[:2] for s in b], [("eval", sd) for sd in C.EVAL_SEEDS])
            self.assertEqual(exported, (suite, variant) in C.EXPORTED)

    def test_seed_table_matches_the_exports(self):
        want = exported_seeds()
        self.assertEqual(set(C.EXPORTED), set(want))
        for k, seeds in C.EXPORTED.items():
            self.assertEqual(set(seeds), want[k], k)

    def test_small_run_has_no_shared_goal(self):
        job = [j for j in C.suite_sets(20, 5) if j[:2] == ("msg7", "background")][0]
        suite, variant, row = C._one(job)
        self.assertEqual((suite, variant), ("msg7", "background"))
        self.assertEqual(row["goal_exact"], 0)
        self.assertEqual(row["goal_near_dup"], 0)
        self.assertEqual(row["content_strings_shared"], 0)
        self.assertTrue(row["exported"])


if __name__ == "__main__":
    unittest.main()
