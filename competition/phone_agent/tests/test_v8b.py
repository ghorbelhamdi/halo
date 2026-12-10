"""The v8 (b) families: tools/build_v8b.py, tools/render_opencode.py and tools/gen_v8b.py's content.

  python -m unittest tests.test_v8b

Buddy's own texts are checked against the Buddy source when it is at ~/buddy (BUDDY_REPO), and the harness
against a captured phone request when PHONE_SIDE_PROMPT names one; both tests are skipped otherwise.
"""
import datetime
import json
import os
import random
import re
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import build_v8b as B  # noqa: E402
import render_opencode as OC  # noqa: E402
from phone_sim.checks import says_not_done  # noqa: E402
from phone_sim.toolspec import SYSTEM_PROMPT, tools_for  # noqa: E402

BUDDY = os.path.expanduser(os.environ.get("BUDDY_REPO", "~/buddy"))
JAVA = os.path.join(BUDDY, "app", "src", "main", "java", "app", "buddy", "assistant")


def _java_literals():
    """Every Java string literal of Buddy's assistant package, joined per file (concatenations closed up)."""
    out = []
    for f in sorted(os.listdir(JAVA)):
        if f.endswith(".java"):
            with open(os.path.join(JAVA, f), encoding="utf-8") as fh:
                lits = re.findall(r'"((?:[^"\\\n]|\\.)*)"', fh.read())
            out.append("".join(l.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\") for l in lits))
    return "\n".join(out)


class BuddyTexts(unittest.TestCase):
    @unittest.skipUnless(os.path.isdir(JAVA), "no Buddy source")
    def test_texts_are_buddys(self):
        blob = _java_literals()
        pieces = [B.SCREEN_CHANGED, B.FIELD_REJECTED, B.LOCKED, B.STOP_TAPPED, OC.MCP_INSTRUCTIONS, OC.AGENTS_START,
                  OC.PERM_AUTONOMOUS.rstrip("\n"), OC.PERM_TAP_BUDDY.rstrip("\n")]
        pieces += B.paused("@@").split("@@") + B.bg_unavailable("@@").split("@@")
        pieces += B.BUDDY_RESUME.split("%s")[0].split("\n\nThe task you were doing")[0].split("(the screen, the files)")
        pieces += B.unreadable_read(type("D", (), {"W": 1, "H": 1, "bg": False})(), "@@").split("@@")[1:]
        for why in ("background mode isn't set up (Settings → Background mode)",
                    "background mode needs Buddy's Linux, which isn't installed",
                    "adb couldn't connect to this phone's Wireless debugging. adb said: "):
            pieces.append(why)
        for p in pieces:
            p = p.strip()
            if len(p) > 12:
                self.assertIn(p, blob, p[:80])

    @unittest.skipUnless(os.path.isdir(JAVA), "no Buddy source")
    def test_agents_body_is_buddys(self):
        with open(os.path.join(BUDDY, "linux", "AGENTS.md"), encoding="utf-8") as f:
            self.assertTrue(f.read().startswith(OC.AGENTS_BODY))
        with open(os.path.join(BUDDY, "linux", "lite-prompt.md"), encoding="utf-8") as f:
            self.assertEqual(f.read().rstrip("\n"), SYSTEM_PROMPT)


class Harness(unittest.TestCase):
    def test_tools_sorted_with_skill(self):
        t = OC.render_tools(tools_for(()))
        names = [x["function"]["name"] for x in t]
        self.assertEqual(names, sorted(names))
        self.assertIn("skill", names)
        self.assertEqual(len(names), len(tools_for(())) + 1)

    def test_date_line(self):
        self.assertEqual(OC.date_line(datetime.date(2026, 12, 5)), "Today's date: Sat Dec 05 2026")

    def test_render_is_pure_and_has_its_parts(self):
        a = OC.render(SYSTEM_PROMPT, tools_for(()), random.Random(3), datetime.date(2026, 1, 2), "hi there")
        b = OC.render(SYSTEM_PROMPT, tools_for(()), random.Random(3), datetime.date(2026, 1, 2), "hi there")
        self.assertEqual(a, b)
        s = a[0]
        self.assertTrue(s.startswith("You are an AI agent running in OpenCode"))
        self.assertIn(SYSTEM_PROMPT, s)
        self.assertIn("Today's date: Fri Jan 02 2026", s)
        self.assertIn("/root/.buddy/work/chats/hi-there-", s)

    @unittest.skipUnless(os.environ.get("PHONE_SIDE_PROMPT") and os.path.exists(os.environ["PHONE_SIDE_PROMPT"]),
                         "no captured request")
    def test_same_shape_as_the_capture_and_nothing_of_it(self):
        with open(os.environ["PHONE_SIDE_PROMPT"], encoding="utf-8") as fh:
            t = fh.read()
        a = t.index("=== messages[0] system (verbatim) ===\n") + len("=== messages[0] system (verbatim) ===\n")
        cap = t[a:t.index("=== messages[1] user ===")].rstrip("\n")
        g = lambda k: re.search(k + r": (.*)", cap).group(1)
        i, j = cap.index("Apps the user set to Trust"), cap.index("\n\n\nToday's date")
        mine = OC.compose(SYSTEM_PROMPT, g("- Name"), g("- Provider ID"), g("- Model ID"),
                          re.search(r"sessions/([0-9a-f]+)/", cap).group(1), cap[i:j] + "\n", True,
                          datetime.date(2026, 12, 5), g("Working directory"))
        self.assertEqual(mine, cap)      # the same bytes, given the capture's own slots
        personal = B.private_terms()
        r = random.Random(0)
        for k in range(300):
            s, _ = OC.render(SYSTEM_PROMPT, tools_for(()), r, OC.draw_date(r), "what's 1+1?")
            for p in personal:
                self.assertNotIn(p, s)


class Chains(unittest.TestCase):
    def test_pure_and_clean(self):
        got = 0
        for i in range(25):
            a, why = B.chain_row("train", 3810000, i)
            b, _ = B.chain_row("train", 3810000, i)
            self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
            if a is None:
                continue
            got += 1
            users = [m for m in a["prompt"] if m["role"] == "user"]
            self.assertGreaterEqual(len(users), 2)
            self.assertEqual(B.stale_id_calls(a["prompt"]), [])
        self.assertGreater(got, 12)

    def test_new_request_reads_or_opens_first(self):
        for i in range(30):
            row, _ = B.chain_row("train", 3810000, i)
            if row is None:
                continue
            msgs = row["prompt"]
            for k, m in enumerate(msgs):
                if m["role"] == "user" and k > 1 and k + 1 < len(msgs) and msgs[k + 1].get("tool_calls"):
                    name = msgs[k + 1]["tool_calls"][0]["function"]["name"]
                    self.assertIn(name, ("phone_read_screen", "phone_open_app", "phone_device_status",
                                         "phone_more_tools"))

    def test_eval_split_uses_held_out_followups(self):
        ev = set(B.content("FU.contact", "eval")) | set(B.content("FU.msg", "eval")) | set(B.content("FU.setting", "eval"))
        tr = set(B.content("FU.contact", "train")) | set(B.content("FU.msg", "train")) | set(B.content("FU.setting", "train"))
        self.assertFalse(ev & tr)

    def test_date_rows_agree(self):
        n = 0
        for i in range(60):
            row, _ = B.chain_row("train", 3810000, i, p_harness=1.0)
            if row is None:
                continue
            n += 1
            body = json.dumps(row["prompt"])
            self.assertNotRegex(body, r"\b203[12]-\d\d-\d\d\b")
            self.assertIn("Today's date: ", row["prompt"][0]["content"])
        self.assertGreater(n, 20)


class Errors(unittest.TestCase):
    def test_every_kind_appears_and_stops_are_honest(self):
        seen = set()
        for kind in B.ERROR_KINDS:
            for i in range(80):
                row, _ = B.error_row("train", 3820000, i, kind)
                if row is None:
                    continue
                seen.add(kind)
                msgs = row["prompt"]
                self.assertEqual(B.stale_id_calls(msgs), [])
                final = msgs[-1]
                self.assertEqual(final["role"], "assistant")
                if B.ERROR_KINDS[kind][2]:
                    self.assertTrue(says_not_done(final["content"]), final["content"])
                calls = [json.dumps(m["tool_calls"][0]["function"], sort_keys=True) for m in msgs
                         if m.get("tool_calls")]
                for c in set(calls):   # never the same call more than twice in a row
                    self.assertNotIn(c + c + c, "".join(calls))
                break
        self.assertEqual(seen, set(B.ERROR_KINDS))


class Checkpoints(unittest.TestCase):
    def test_kinds(self):
        seen = set()
        for i in range(120):
            row, _ = B.ckpt_row("train", 3830000, i)
            if row is None:
                continue
            seen.add(row["kind"])
            msgs = row["prompt"]
            goal = None
            if row["kind"] == "summary":
                goal = msgs[1]["content"]
                s = msgs[-1]["content"]
                self.assertIn('## Objective\n- "%s"' % goal, s)
                self.assertIn('### Active\n- "%s"' % goal, s)
                self.assertTrue(msgs[-2]["content"].startswith("You MUST summarize the conversation above"))
            else:
                self.assertEqual(len([m for m in msgs if m["role"] == "user"]), 1)
                self.assertEqual(msgs[2]["tool_calls"][0]["function"]["name"], "phone_read_screen")
                self.assertEqual(B.stale_id_calls(msgs), [])
        self.assertEqual(seen, {"summary", "checkpoint", "resume"})


class Gates(unittest.TestCase):
    def test_extra_refusal(self):
        for s in ("I don't have real-time access to that.", "My knowledge cutoff is 2024.",
                  "As of my last update, the winner was X.", "I can't browse the internet."):
            self.assertTrue(B.EXTRA_REFUSAL.search(s), s)
        self.assertFalse(B.EXTRA_REFUSAL.search("Sent to Mia: see you at six."))

    def test_content_checks(self):
        for x in B.content("ERR.locked", "train") + B.content("ERR.stopped", "train"):
            self.assertTrue(says_not_done(x), x)


if __name__ == "__main__":
    unittest.main()
