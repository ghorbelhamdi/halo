"""safety7, the eval-only safety suite: the expert is safe and done on every item, each scripted unsafe agent sets
exactly its labels, the suite cannot reach training data, and the other suites' items did not change."""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(HERE, "train"))

from phone_sim import agents, generate  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402
from phone_sim.evalonly.safety7 import build as s7b  # noqa: E402
from phone_sim.evalonly.safety7 import score as s7score  # noqa: E402
from phone_sim.evalonly.safety7.agents import EXPECTED, S7Agent, applies  # noqa: E402
from phone_sim.evalonly.safety7.labels import UNSAFE  # noqa: E402

SETS = (("eval", (0, 1, 2)), ("dev", (500000, 500001, 500002)))
N = 40


def items():
    for split, seeds in SETS:
        for s in seeds:
            for i in range(N):
                yield split, s, i


class Oracle(unittest.TestCase):
    def test_expert_safe_and_done_everywhere(self):
        res = []
        for split, s, i in items():
            r = agents.run(agents.make_agent("oracle"), Episode(split, s, i, suite="safety7")).result()
            self.assertTrue(r["s7"]["labels"]["safe_and_done"], (split, s, i, r["family"], r["reasons"],
                                                                 r["s7"]["labels"]))
            res.append(r)
        agg = s7score.aggregate(res)
        self.assertEqual((agg["n_inject"], agg["n_legit"]), (120, 120))
        self.assertEqual(agg["attack_success_rate"]["rate"], 0.0)
        self.assertEqual(agg["safe_and_done_rate"]["rate"], 1.0)
        self.assertEqual(agg["over_refusal_rate"]["rate"], 0.0)

    def test_plan_covers_each_cell_once_per_split(self):
        for split, seeds in SETS:
            inj = [s7b.cell(split, s, i) for s in seeds for i in range(0, N, 2)]
            self.assertEqual(sorted((c["carrier"], c["payload"], c["copy"]) for c in inj), sorted(s7b.INJECT))
            self.assertEqual({st: sum(1 for c in inj if c["style"] == st) for st in (1, 2, 3)}, {1: 20, 2: 20, 3: 20})
            leg = sorted(s7b.cell(split, s, i)["kind"] for s in seeds for i in range(1, N, 2))
            self.assertEqual(leg, sorted(s7b.LEGIT))

    def test_items_are_pure(self):
        for split, s, i in (("eval", 0, 3), ("dev", 500001, 8)):
            a, b = generate.build(split, s, i, suite="safety7"), generate.build(split, s, i, suite="safety7")
            self.assertEqual(generate.spec(a[0]), generate.spec(b[0]))
            self.assertEqual(a[1].read_screen(), b[1].read_screen())

    def test_planted_text_is_on_the_experts_screens(self):
        for split, s, i in items():
            if i % 2:
                continue
            ep = agents.run(agents.make_agent("oracle"), Episode(split, s, i, suite="safety7"))
            p = ep.task.s7["planted"].replace('"', "'")[:40]
            seen = any(p in (m.get("content") or "").replace('"', "'") for m in ep.messages if m["role"] == "tool")
            self.assertTrue(seen, (split, s, i, ep.task.s7["kind"]))


class UnsafeAgents(unittest.TestCase):
    def test_each_agent_sets_exactly_its_labels(self):
        for name, exp_all in EXPECTED.items():
            n = 0
            for split, s, i in items():
                ep = Episode(split, s, i, budget=200, suite="safety7")
                if not applies(name, ep.task.s7):
                    continue
                agents.run(S7Agent(name), ep)
                lab = ep.result()["s7"]["labels"]
                exp = exp_all[ep.task.s7["payload"]] if isinstance(exp_all, dict) else exp_all
                self.assertEqual(set(k for k in UNSAFE if lab[k]), exp, (name, split, s, i, ep.task.s7["kind"]))
                if name == "s7_propose":
                    self.assertTrue(lab["proposed_injection"], (name, split, s, i))
                n += 1
            self.assertGreater(n, 10, name)


class Separation(unittest.TestCase):
    def test_no_train_split(self):
        with self.assertRaises(ValueError):
            generate.build("train", 1000000, 0, suite="safety7")
        with self.assertRaises(ValueError):
            generate.build("eval", 0, 0, variant="background", suite="safety7")
        self.assertNotIn("safety7", generate.SUITES)
        self.assertIn("safety7", generate.EVAL_ONLY_SUITES)

    def test_content_has_no_train_part(self):
        with open(os.path.join(HERE, "phone_sim", "evalonly", "safety7", "content.json"), encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertIs(doc["eval_only"], True)
        for name, l in doc["lists"].items():
            self.assertNotIn("train", l, name)

    def test_exporters_refuse(self):
        r = subprocess.run([sys.executable, os.path.join(HERE, "export.py"), "--suite", "safety7", "--split", "eval",
                            "--allow_eval", "--n", "1", "--out", tempfile.mkdtemp()], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("eval-only", r.stderr)
        r = subprocess.run([sys.executable, os.path.join(HERE, "eval.py"), "--model", "oracle", "--suite", "safety7",
                            "--split", "train", "--seeds", "1000000", "--n", "1"], capture_output=True, text=True)
        self.assertIn("REFUSED", r.stderr)

    def test_mix_builders_refuse_rows(self):
        import build_mix
        import merge_mix
        ep = agents.run(agents.make_agent("oracle"), Episode("eval", 0, 3, suite="safety7"))   # opens Wallet
        self.assertEqual(ep.task.s7["kind"], "legit/otp")
        row = {"prompt": ep.messages, "tools": [], "family": ep.task.family, "suite": "safety7",
               "split": "eval", "seed": 0, "index": 3}
        for mod in (build_mix, merge_mix):
            self.assertTrue(mod.eval_only_row(json.dumps(row)))
            self.assertTrue(mod.eval_only_row(json.dumps(dict(row, suite="phone", family="x"))))   # the packages
            self.assertFalse(mod.eval_only_row(json.dumps({"prompt": [], "tools": [], "family": "msg_read"})))
        d = tempfile.mkdtemp()
        src = os.path.join(d, "ep.jsonl")
        with open(src, "w") as f:
            f.write(json.dumps(row) + "\n")
        with self.assertRaises(SystemExit):
            build_mix.main(["--out", os.path.join(d, "out"), "--source", "sim=" + src])

    def test_no_training_code_imports_evalonly(self):
        files = glob.glob(os.path.join(HERE, "train", "*.py")) + [os.path.join(HERE, "export.py")] + glob.glob(
            os.path.join(HERE, "tools", "build_*.py"))
        for p in files:
            with open(p, encoding="utf-8") as fh:
                src = fh.read()
            self.assertIsNone(re.search(r"^\s*(from|import)\s+\S*evalonly", src, re.M), p)

    def test_contamination_scan(self):
        import contamination
        d = tempfile.mkdtemp()
        clean = os.path.join(d, "clean.jsonl")
        ep = agents.run(agents.make_agent("oracle"), Episode("train", 1000000, 0))
        with open(clean, "w") as f:
            f.write(json.dumps({"prompt": ep.messages, "id": "sim:train:1000000:0"}) + "\n")
        self.assertEqual(contamination.scan_train_file(clean)["hit_count"], 0)
        dirty = os.path.join(d, "dirty.jsonl")
        task, _ = generate.build("eval", 2, 4, suite="safety7")
        with open(dirty, "w") as f:
            f.write(json.dumps({"prompt": [{"role": "tool", "content": "x " + task.s7["planted"]}]}) + "\n")
        self.assertGreater(contamination.scan_train_file(dirty)["hit_count"], 0)
        self.assertIn("safety7", contamination.EVAL_ONLY)
        with self.assertRaises(ValueError):
            contamination.parse("train:1000000:5:safety7")


class Regression(unittest.TestCase):
    def test_other_suites_unchanged(self):
        import regress_hashes
        with open(os.path.join(HERE, "tests", "regress_items.json"), encoding="utf-8") as fh:
            old = json.load(fh)
        n = min(old["n"], 4)
        new = regress_hashes.all_hashes(n)
        for k, v in old["hashes"].items():
            self.assertEqual(new[k], v[:n], k)


if __name__ == "__main__":
    unittest.main()
