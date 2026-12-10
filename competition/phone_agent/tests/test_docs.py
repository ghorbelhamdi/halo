"""The README and the usage text of eval.py, ac_eval.py, ac/fill.py and tools/gen_content.py agree with the code."""
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from phone_sim import generate  # noqa: E402


def read(*parts):
    with open(os.path.join(HERE, *parts), encoding="utf-8") as fh:
        return fh.read()


def docstring(*parts):
    src = read(*parts)
    return src[src.index('"""') + 3:src.index('"""', src.index('"""') + 3)]


class Docs(unittest.TestCase):
    def test_eval_lists_every_suite(self):
        doc = docstring("eval.py")
        for s in generate.SUITES:
            self.assertRegex(doc, r"\b%s\b" % s)
        self.assertNotIn("v1.4.0", doc)
        out = subprocess.run([sys.executable, os.path.join(HERE, "eval.py"), "--help"], capture_output=True,
                             text=True, cwd=HERE).stdout
        self.assertIn("generate.SUITES", out)
        self.assertNotIn("web, phoneq or ask", out)

    def test_readme_names_every_suite_and_source(self):
        text = read("README.md")
        for s in generate.SUITES:
            self.assertIn("`%s`" % s, text)
        self.assertIn("| Phone test, eval split", text)
        self.assertNotIn("HF_MODEL_URL", text)
        self.assertNotIn("HF_DATASET_URL", text)
        self.assertLess(text.index("## Results"), text.index("## Reproduce the evaluation"))
        self.assertLess(text.index("## Reproduce the evaluation"), text.index("## Terms"))
        for name in re.findall(r"`tools/(build_f\d+\.py)`|`(build_f\d+\.py)`", text):
            f = name[0] or name[1]
            self.assertTrue(os.path.exists(os.path.join(HERE, "tools", f)), f)
        self.assertNotIn("build_f9.py` ... ", text)

    def test_readme_versions_match(self):
        from phone_sim import VERSION
        text = read("README.md")
        self.assertIn("now %s" % VERSION, text)

    def test_ac_usage_has_no_home_path(self):
        self.assertNotIn("~/", docstring("ac_eval.py"))
        self.assertIn("<ac-out>/v1_filled", docstring("ac_eval.py"))

    def test_fill_usage_matches_ac_readme(self):
        doc, readme = docstring("ac", "fill.py"), read("ac", "README.md")
        self.assertIn("--out OUT/fill ", doc)
        self.assertIn("--out OUT/fill\n", readme)
        self.assertIn("--answers OUT/fill/answers --out OUT/v1_filled", doc)
        self.assertIn("--answers OUT/fill/answers --out OUT/v1_filled", readme)
        self.assertNotIn("fill_inputs", doc)

    def test_gen_content_names_its_slip(self):
        doc = docstring("tools", "gen_content.py")
        self.assertNotIn("see the README", doc)
        self.assertIn("pottery class", doc)


if __name__ == "__main__":
    unittest.main()
