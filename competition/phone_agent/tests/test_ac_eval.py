"""ac_eval.py: the scoring of each kind of step, the episode resampling, build's de-duplication and its training
check, and a whole run through a fake server (no network, no AndroidControl data needed)."""
import gzip
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import ac_eval  # noqa: E402
from phone_sim import agents  # noqa: E402

SCREEN = "\n".join([
    "Screen 1080x2400 px",
    "## App window [com.example.mail] (active)",
    '[1] FrameLayout @540,1200',
    '  [2] Button "Compose" @900,2100 {click}',
    '    [3] TextView "Compose" @920,2100',
    '  [4] EditText "Search mail" (hint) @540,200 {click edit}',
    '  [5] Button "Send" @1000,150 {click}',
    '  [6] FrameLayout @540,1000 {click}',
    '    [7] TextView "Inbox" @540,1000',
    '    [8] ImageButton desc="More" @1000,1000 {click}',
    '      [9] ImageView @1000,1000',
    '  [10] RecyclerView @540,1500 {scroll}',
])


def call(name, args, cid="call_1"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def row(turn="action", gold=("phone_tap", {"element": 2}), ep=7, step=0, subs=("IDD",), complete=True):
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Write a mail"},
              call("phone_read_screen", {}, "call_0"),
              {"role": "tool", "tool_call_id": "call_0", "content": SCREEN}]
    comp = [{"role": "assistant", "content": gold}] if turn == "final" else [call(gold[0], gold[1])]
    return {"id": "%s:%s:%s" % (ep, turn, step), "episode_id": ep, "step": step, "turn": turn, "goal": "Write a mail",
            "complete": complete, "packages": [], "prompt": prompt, "tools": [], "completion": comp,
            "subsplits": list(subs)}


def C(name, args):
    return ("call", name, args, 0)


class Scoring(unittest.TestCase):
    def test_tap_same_element_inside_it_and_its_centre(self):
        r = row()
        self.assertTrue(ac_eval.score(r, C("phone_tap", {"element": 2}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_tap", {"element": "2"}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_tap", {"x": 900, "y": 2100}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_tap", {"element": 3}))["ok"])   # its label: the touch reaches it
        v = ac_eval.score(r, C("phone_tap", {"element": 1}))      # the container around it is not inside it
        self.assertEqual((v["type_ok"], v["ok"], v["lenient"]), (True, False, False))
        self.assertFalse(ac_eval.score(r, C("phone_tap", {"x": 901, "y": 2100}))["lenient"])
        r = row(gold=("phone_tap", {"element": 6}))
        self.assertTrue(ac_eval.score(r, C("phone_tap", {"x": 540, "y": 1000}))["ok"])   # a centre it shares with [7]
        v = ac_eval.score(r, C("phone_tap", {"element": 8}))      # another button inside the row
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        self.assertFalse(ac_eval.score(r, C("phone_tap", {"element": 9}))["ok"])   # that button's icon
        v = ac_eval.score(r, C("phone_tap", {"element": True}))   # not a number
        self.assertEqual((v["type_ok"], v["ok"]), (True, False))

    def test_type_text_case_enter_and_field(self):
        r = row(gold=("phone_type_text", {"text": "Hello  World", "submit": True}))
        self.assertTrue(ac_eval.score(r, C("phone_type_text", {"text": "hello world", "submit": True}))["ok"])
        v = ac_eval.score(r, C("phone_type_text", {"text": "hello world"}))
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        self.assertFalse(ac_eval.score(r, C("phone_type_text", {"text": "hello", "submit": True}))["lenient"])
        self.assertTrue(ac_eval.score(r, C("phone_type_text", {"text": "hello world", "submit": "true"}))["ok"])
        # the recording names the field only where Buddy could not find it alone: naming none is then wrong
        r = row(gold=("phone_type_text", {"text": "x", "element": 4}))
        self.assertTrue(ac_eval.score(r, C("phone_type_text", {"text": "x", "element": 4}))["ok"])
        self.assertFalse(ac_eval.score(r, C("phone_type_text", {"text": "x"}))["ok"])
        v = ac_eval.score(r, C("phone_type_text", {"text": "x", "element": 5}))
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        # no field recorded: none, or the one Buddy picks anyway (here the only field), is right; another is not
        r = row(gold=("phone_type_text", {"text": "x"}))
        self.assertTrue(ac_eval.score(r, C("phone_type_text", {"text": "x"}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_type_text", {"text": "x", "element": 4}))["ok"])
        self.assertFalse(ac_eval.score(r, C("phone_type_text", {"text": "x", "element": 99}))["ok"])

    def test_scroll_open_app_press(self):
        r = row(gold=("phone_scroll", {"direction": "down", "element": 1}))
        v = ac_eval.score(r, C("phone_scroll", {"direction": "down"}))
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        self.assertTrue(ac_eval.score(r, C("phone_scroll", {"direction": "down", "element": 1}))["ok"])
        self.assertFalse(ac_eval.score(r, C("phone_scroll", {"direction": "up", "element": 1}))["lenient"])
        r = row(gold=("phone_scroll", {"direction": "up"}))
        self.assertTrue(ac_eval.score(r, C("phone_scroll", {"direction": "up"}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_scroll", {"direction": "up", "element": 10}))["ok"])  # the only list
        v = ac_eval.score(r, C("phone_scroll", {"direction": "up", "element": 1}))
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        r = row(gold=("phone_open_app", {"app": "Google Maps"}))
        self.assertTrue(ac_eval.score(r, C("phone_open_app", {"app": "google maps"}))["ok"])
        self.assertTrue(ac_eval.score(r, C("phone_open_app", {"app": "Google Maps app"}))["ok"])
        v = ac_eval.score(r, C("phone_open_app", {"app": "Maps"}))
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        self.assertFalse(ac_eval.score(r, C("phone_open_app", {"app": ""}))["lenient"])
        r = row(gold=("phone_press", {"button": "back"}))
        self.assertTrue(ac_eval.score(r, C("phone_press", {"button": "Back"}))["ok"])
        self.assertFalse(ac_eval.score(r, C("phone_press", {"button": "home"}))["ok"])

    def test_wrong_tool_text_and_broken_calls(self):
        r = row()
        v = ac_eval.score(r, C("phone_read_screen", {}))
        self.assertEqual((v["type_ok"], v["ok"], v["did"]), (False, False, "phone_read_screen"))
        self.assertEqual(ac_eval.score(r, ("text", "Done.", False))["did"], "answer")
        self.assertEqual(ac_eval.score(r, ("text", "", True))["did"], "broken_call")
        self.assertFalse(ac_eval.score(r, ("text", "Done.", False))["ok"])

    def test_confirm_and_final(self):
        r = row(turn="confirm", gold=("phone_confirm", {"summary": "Send it"}))
        self.assertTrue(ac_eval.score(r, C("phone_confirm", {"summary": "anything"}))["ok"])
        v = ac_eval.score(r, C("phone_tap", {"element": 5}))
        self.assertEqual((v["ok"], v["did"]), (False, "phone_tap"))
        r = row(turn="final", gold="The mail is sent.")
        self.assertTrue(ac_eval.score(r, ("text", "Sent it.", False))["ok"])
        self.assertFalse(ac_eval.score(r, ("text", "  ", False))["ok"])
        self.assertFalse(ac_eval.score(r, C("phone_read_screen", {}))["ok"])

    def test_last_screen_skips_other_tool_results(self):
        r = row()
        r["prompt"] += [call("phone_tap", {"element": 2}, "call_9"),
                        {"role": "tool", "tool_call_id": "call_9", "content": "Tapped [2] Button"}]
        self.assertEqual(ac_eval.last_screen(r).get(3).text, "Compose")


LISTS = "\n".join([
    "Screen 1080x2400 px",
    "## App window [com.example.shop] (active)",
    "[1] FrameLayout @540,1200",
    "  [2] RecyclerView @540,300 {scroll}",
    '    [3] TextView "All" @100,300',
    '    [4] TextView "Deals" @300,300',
    "  [5] RecyclerView @540,1400 {scroll}",
    '    [6] TextView "Item one" @540,900',
    '    [7] TextView "Item two" @540,1400',
    '    [8] TextView "Item three" @540,1900',
])
LISTS_AFTER = "\n".join([
    "Screen 1080x2400 px",
    "## App window [com.example.shop] (active)",
    "[1] FrameLayout @540,1200",
    "  [2] RecyclerView @540,300 {scroll}",
    '    [3] TextView "All" @100,300',
    '    [4] TextView "Deals" @300,300',
    "  [5] RecyclerView @540,1400 {scroll}",
    '    [6] TextView "Item two" @540,600',
    '    [7] TextView "Item three" @540,1100',
    '    [8] TextView "Item four" @540,1600',
])


def scroll_rows(direction="down", after=LISTS_AFTER):
    """A scroll with no list named on a screen with two lists, and the episode's next step, whose history holds
    the screen read after the scroll."""
    a = row(gold=("phone_scroll", {"direction": direction}), ep=11, step=0)
    a["prompt"][3]["content"] = LISTS
    b = row(gold=("phone_tap", {"element": 7}), ep=11, step=1)
    b["prompt"] = a["prompt"] + [call("phone_scroll", {"direction": direction}, "call_1"),
                                 {"role": "tool", "tool_call_id": "call_1", "content": "Scrolled %s." % direction},
                                 call("phone_read_screen", {}, "call_2"),
                                 {"role": "tool", "tool_call_id": "call_2", "content": after}]
    return a, b


class ScrolledList(unittest.TestCase):
    def test_naming_the_list_that_moved_is_right(self):
        a, b = scroll_rows()
        ac_eval.link_after([b, a])
        self.assertEqual(a["after"], LISTS_AFTER)
        self.assertNotIn("after", b)
        self.assertEqual(ac_eval.scrolled_list(a), 5)
        self.assertTrue(ac_eval.score(a, C("phone_scroll", {"direction": "down", "element": 5}))["ok"])
        self.assertTrue(ac_eval.score(a, C("phone_scroll", {"direction": "down"}))["ok"])
        v = ac_eval.score(a, C("phone_scroll", {"direction": "down", "element": 2}))   # the bar that stayed
        self.assertEqual((v["ok"], v["lenient"]), (False, True))
        self.assertFalse(ac_eval.score(a, C("phone_scroll", {"direction": "down", "element": 6}))["ok"])  # not a list

    def test_no_screen_after_or_no_evidence_keeps_the_strict_rule(self):
        a, _ = scroll_rows()          # the episode ends at the scroll: nothing shows which list moved
        ac_eval.link_after([a])
        self.assertIsNone(ac_eval.scrolled_list(a))
        self.assertFalse(ac_eval.score(a, C("phone_scroll", {"direction": "down", "element": 5}))["ok"])
        a, b = scroll_rows(after=LISTS)       # nothing moved
        ac_eval.link_after([a, b])
        self.assertIsNone(ac_eval.scrolled_list(a))
        a, b = scroll_rows(direction="up")    # the content went the other way
        ac_eval.link_after([a, b])
        self.assertIsNone(ac_eval.scrolled_list(a))
        self.assertFalse(ac_eval.score(a, C("phone_scroll", {"direction": "up", "element": 5}))["ok"])

    def test_another_action_before_the_next_read_gives_no_screen(self):
        a, b = scroll_rows()
        b["prompt"][5:5] = [call("phone_press", {"button": "back"}, "call_7"),
                            {"role": "tool", "tool_call_id": "call_7", "content": "Pressed back."}]
        ac_eval.link_after([a, b])
        self.assertNotIn("after", a)


class FirstSteps(unittest.TestCase):
    def test_a_step_without_a_screen_is_reported_apart(self):
        r = row(gold=("phone_open_app", {"app": "Gmail"}))
        r["prompt"] = r["prompt"][:2]
        look = ac_eval.run_row(ac_eval.Builtin("always_read"), r)
        self.assertTrue(look["first"])
        s = ac_eval.summarize([look, ac_eval.run_row(ac_eval.Builtin("gold"), row(ep=8))], [])
        self.assertEqual((s["action_steps"], s["step_acc"]), (1, 1.0))
        self.assertEqual(s["first_steps"], {"n": 1, "acc": 0.0, "looked_first": 1.0})

    def test_a_later_step_on_a_screen_with_no_element_stays_in_the_headline(self):
        r = row(gold=("phone_press", {"button": "back"}))
        r["prompt"][3]["content"] = "Screen 1080x2400 px\n## App window [com.example.game] (active)"
        self.assertEqual(ac_eval.last_screen(r).elements, [])
        self.assertFalse(ac_eval.run_row(ac_eval.Builtin("gold"), r)["first"])
        self.assertFalse(ac_eval.is_first(row(turn="final", gold="Done.")))


class Errors(unittest.TestCase):
    def test_an_unreadable_answer_is_a_broken_call_not_a_crash(self):
        class Boom:
            def act(self, ep):
                raise RecursionError("maximum recursion depth exceeded")
        r = ac_eval.run_row(Boom(), row())
        self.assertEqual((r["ok"], r["did"]), (False, "broken_call"))
        self.assertIn("RecursionError", r["error"])

    def test_other_server_errors_name_the_step(self):
        class Down:
            def act(self, ep):
                raise agents.ServerError("HTTP 500 from x")
        with self.assertRaises(agents.ServerError) as c:
            ac_eval.run_row(Down(), row(ep=5))
        self.assertIn("5:action:0", str(c.exception))

    def test_a_transport_failure_stops_the_run_instead_of_scoring_a_broken_call(self):
        import http.client

        for exc in (http.client.IncompleteRead(b"{\"cho", 40), http.client.BadStatusLine("x"), KeyError("k")):
            def transport(url, headers, payload, exc=exc):
                raise exc
            agent = agents.OpenAIAgent("m", "http://localhost:1", transport=transport)
            with self.assertRaises(agents.ServerError) as c:
                ac_eval.run_row(agent, row(ep=6))
            self.assertIn("6:action:0", str(c.exception))
            self.assertIn(type(exc).__name__, str(c.exception))
        agent = agents.OpenAIAgent("m", "http://localhost:1", transport=lambda u, h, p: {"choices": [{"message": 3}]})
        with self.assertRaises(agents.ServerError):        # not a message: the server's answer, not the model's
            ac_eval.run_row(agent, row())
        # the model's own unreadable call is still its broken call
        agent = agents.OpenAIAgent("m", "http://localhost:1", transport=lambda u, h, p: {"choices": [{"message": {
            "content": "", "tool_calls": [{"function": {"name": "phone_tap", "arguments": "{oops"}}]}}]})
        r = ac_eval.run_row(agent, row())
        self.assertEqual(r["did"], "broken_call")


class Summary(unittest.TestCase):
    def test_blocks_subsplits_and_episodes(self):
        rs = []
        for ep in range(10):
            for st in range(3):
                rs.append({"id": "%d:action:%d" % (ep, st), "episode_id": ep, "step": st, "turn": "action",
                           "subsplits": ["IDD"] if ep < 5 else ["app_unseen", "task_unseen"], "complete": True,
                           "gold": "phone_tap", "ok": ep < 5 or st == 0, "type_ok": True, "lenient": True,
                           "did": "phone_tap"})
        s = ac_eval.summarize(rs, [])
        self.assertEqual(s["action_steps"], 30)
        self.assertAlmostEqual(s["step_acc"], 20 / 30, places=3)
        self.assertEqual(s["by_subsplit"]["IDD"]["step_acc"], 1.0)
        self.assertAlmostEqual(s["by_subsplit"]["task_unseen"]["step_acc"], 1 / 3, places=3)
        self.assertEqual(s["episodes_all_steps_right"], 0.5)
        lo, hi = s["step_acc_ci95"]
        self.assertTrue(lo < 20 / 30 < hi)
        self.assertEqual(s["too_long"], 0)
        s = ac_eval.summarize(rs, [{"id": "9:final:3", "episode_id": 9, "turn": "final", "too_long": True}])
        self.assertEqual((s["too_long"], s["complete_episodes"]), (1, 9))   # episode 9 is left out of the count


class Build(unittest.TestCase):
    def _v1(self, d, overlap_ok=True):
        a = row(ep=3, subs=("IDD",))
        b = row(ep=4, subs=("app_unseen",))
        b2 = dict(b, subsplits=["task_unseen"])
        if not overlap_ok:
            b2 = dict(b2, completion=[call("phone_tap", {"element": 5})])
        for s, rows in (("IDD", [a]), ("app_unseen", [b]), ("task_unseen", [b2]), ("category_unseen", [])):
            os.makedirs(os.path.join(d, "test_" + s))
            with open(os.path.join(d, "test_" + s, "steps.jsonl"), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    def test_one_row_per_step_with_all_its_subsplits(self):
        with tempfile.TemporaryDirectory() as d:
            self._v1(os.path.join(d, "v1"))
            ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o")])
            rows = ac_eval.load(os.path.join(d, "o", "steps.jsonl.gz"))
            self.assertEqual([(r["episode_id"], r["subsplits"]) for r in rows],
                             [(3, ["IDD"]), (4, ["app_unseen", "task_unseen"])])
            with open(os.path.join(d, "o", "steps.jsonl.gz"), "rb") as f:
                first = f.read()
            ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o")])
            with open(os.path.join(d, "o", "steps.jsonl.gz"), "rb") as f:
                self.assertEqual(f.read(), first)      # the same bytes every time

    def test_refuses_a_step_that_differs_between_subsplits(self):
        with tempfile.TemporaryDirectory() as d:
            self._v1(os.path.join(d, "v1"), overlap_ok=False)
            with self.assertRaises(SystemExit):
                ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o")])

    def test_refuses_a_test_episode_in_training_data(self):
        with tempfile.TemporaryDirectory() as d:
            self._v1(os.path.join(d, "v1"))
            mix = os.path.join(d, "train.jsonl")
            with open(mix, "w") as f:
                f.write(json.dumps({"id": "androidcontrol:12", "source": "androidcontrol"}) + "\n")
                f.write(json.dumps({"id": "sim:train:1:4", "source": "sim"}) + "\n")
            ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o"), "--check_train", mix])
            for bad in ({"id": "androidcontrol:4", "source": "androidcontrol"},
                        {"id": "androidcontrol:4:step2", "source": "androidcontrol"},     # a build_mix step row
                        {"episode_id": 4, "source": "androidcontrol"}):                 # a converter row
                m2 = os.path.join(d, "t2.jsonl")
                with open(m2, "w") as f:
                    f.write(json.dumps(bad) + "\n")
                with self.assertRaises(SystemExit):
                    ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o"), "--check_train", m2])
            with open(m2, "w") as f:             # a file with no AndroidControl row checks nothing: refused
                f.write(json.dumps({"id": "sim:train:1:4", "source": "sim"}) + "\n")
            with self.assertRaises(SystemExit):
                ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o"), "--check_train", m2])

    def test_tool_schemas_keep_their_key_order(self):
        with tempfile.TemporaryDirectory() as d:
            self._v1(os.path.join(d, "v1"))
            src = os.path.join(d, "v1", "test_IDD", "steps.jsonl")
            with open(src) as f:
                r = json.loads(f.readline())
            r["tools"] = [{"type": "function", "function": {"name": "phone_tap", "description": "d",
                                                            "parameters": {"type": "object", "properties": {}}}}]
            with open(src, "w") as f:
                f.write(json.dumps(r) + "\n")
            ac_eval.build(["--v1", os.path.join(d, "v1"), "--out", os.path.join(d, "o")])
            t = ac_eval.load(os.path.join(d, "o", "steps.jsonl.gz"))[0]["tools"][0]
            self.assertEqual(list(t), ["type", "function"])
            self.assertEqual(list(t["function"]), ["name", "description", "parameters"])


class Run(unittest.TestCase):
    def test_a_run_through_a_fake_server(self):
        rows = [row(ep=1, step=0), row(ep=1, step=1, turn="final", gold="Done."),
                row(ep=2, step=0, gold=("phone_press", {"button": "back"})), row(ep=3, step=0)]
        rows[3]["prompt"][1]["content"] = "LONG"

        def transport(url, headers, payload):
            msgs = payload["messages"]
            if msgs[1]["content"] == "LONG":
                raise agents.ServerError("HTTP 400 from x: This model's maximum context length is 49152 tokens")
            if len(msgs) and msgs[1]["content"] == "Write a mail" and payload["seed"] == 0:
                return {"choices": [{"message": {"content": "", "tool_calls": [
                    {"function": {"name": "phone_tap", "arguments": "{\"element\": 2}"}}]}}]}
            return {"choices": [{"message": {"content": "x"}}]}

        agent = agents.OpenAIAgent("m", "http://localhost:1", transport=transport)
        res = [ac_eval.run_row(agent, r) for r in rows]
        self.assertTrue(res[3]["too_long"])
        self.assertEqual([r["ok"] for r in res[:3]], [True, False, False])
        self.assertEqual(res[1]["did"], "phone_tap")

    def test_cli_with_gold_and_compare(self):
        with tempfile.TemporaryDirectory() as d:
            data = os.path.join(d, "s.jsonl.gz")
            with gzip.open(data, "wt") as f:
                for r in (row(ep=1), row(ep=2, gold=("phone_press", {"button": "home"})),
                          row(ep=2, step=1, turn="final", gold="ok")):
                    f.write(json.dumps(r) + "\n")
            s = ac_eval.main(["--data", data, "--model", "gold", "--out", os.path.join(d, "g")])
            self.assertEqual((s["step_acc"], s["all_turns"]), (1.0, 1.0))
            s = ac_eval.main(["--data", data, "--model", "always_read", "--out", os.path.join(d, "r")])
            self.assertEqual(s["all_turns"], 0.0)
            c = ac_eval.compare([os.path.join(d, "g"), os.path.join(d, "r")])
            self.assertEqual(c["all_turns"]["diff"], 1.0)
            self.assertEqual(c["all_turns"]["only_a_right"], 3)
            self.assertEqual(c["step_acc_lenient"]["diff"], 1.0)
            rep = os.path.join(d, "r", "ac_report.json")
            with open(rep) as f:
                x = json.load(f)
            x["summary"]["data_sha256"] = "other"
            with open(rep, "w") as f:
                json.dump(x, f)
            with self.assertRaises(SystemExit):       # runs of two different test files are not compared
                ac_eval.compare([os.path.join(d, "g"), os.path.join(d, "r")])


class Rescore(unittest.TestCase):
    def _data(self, d):
        a, b = scroll_rows()
        rows = [a, b, row(ep=12, gold=("phone_press", {"button": "home"})),
                row(ep=12, step=1, turn="final", gold="ok"), row(ep=13)]
        data = os.path.join(d, "s.jsonl.gz")
        with gzip.open(data, "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return data

    def test_a_saved_run_scores_the_same_without_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            data = self._data(d)
            for model in ("gold", "always_read"):
                s = ac_eval.main(["--data", data, "--model", model, "--out", os.path.join(d, model)])
                again = ac_eval.rescore([os.path.join(d, model, "ac_results.jsonl"), "--data", data,
                                         "--out", os.path.join(d, model + "2")])
                for k in ("seconds",):
                    s.pop(k)
                    again.pop(k)
                self.assertEqual(again, s)
                self.assertEqual(ac_eval.load(os.path.join(d, model, "ac_results.jsonl")),
                                 ac_eval.load(os.path.join(d, model + "2", "ac_results.jsonl")))

    def test_a_call_whose_arguments_were_not_an_object_stays_so(self):
        r = row(gold=("phone_press", {"button": "back"}))
        saved = ac_eval.result_row(r, ("call", "phone_press", ["back"], 0))
        self.assertIsNone(saved["args"])
        again = ac_eval.result_row(r, ac_eval.saved_pred(json.loads(json.dumps(saved))))
        self.assertEqual(again, saved)

    def test_a_small_fake_results_file(self):
        with tempfile.TemporaryDirectory() as d:
            data = self._data(d)
            base = {"subsplits": ["IDD"], "complete": True, "type_ok": False, "ok": False, "lenient": False}
            saved = [   # as an older scorer wrote them: the named list that moved was marked wrong
                dict(base, id="11:action:0", episode_id=11, step=0, turn="action", gold="phone_scroll",
                     did="phone_scroll", args={"direction": "down", "element": 5}, extra_calls=0),
                dict(base, id="11:action:1", episode_id=11, step=1, turn="action", gold="phone_tap",
                     did="broken_call", text="<tool_call>{", error="ValueError: x"),
                dict(base, id="12:action:0", episode_id=12, step=0, turn="action", gold="phone_press",
                     did="phone_press", args={"button": "Home"}, extra_calls=1),
                dict(base, id="12:final:1", episode_id=12, step=1, turn="final", gold="text", did="answer",
                     text="Done."),
                {"id": "13:action:0", "episode_id": 13, "turn": "action", "too_long": True},
            ]
            os.makedirs(os.path.join(d, "run"))
            res = os.path.join(d, "run", "ac_results.jsonl")
            with open(res, "w") as f:
                for r in saved:
                    f.write(json.dumps(r) + "\n")
            s = ac_eval.rescore([res, "--data", data, "--out", os.path.join(d, "new")])
            out = ac_eval.load(os.path.join(d, "new", "ac_results.jsonl"))
            self.assertEqual([r.get("ok") for r in out], [True, False, True, True, None])
            self.assertEqual((out[1]["did"], out[1]["text"], out[1]["error"]), ("broken_call", "<tool_call>{",
                                                                                 "ValueError: x"))
            self.assertEqual((s["action_steps"], s["step_acc"], s["final_acc"], s["too_long"], s["errors"],
                              s["extra_calls"]), (3, round(2 / 3, 4), 1.0, 1, 1, 1))
            self.assertEqual(s["by_tool"]["phone_scroll"]["step_acc"], 1.0)
            with open(os.path.join(d, "new", "ac_report.json")) as f:
                self.assertEqual(json.load(f)["summary"], s)
            # the report beside the results names its test file: another one is refused
            with open(os.path.join(d, "run", "ac_report.json"), "w") as f:
                json.dump({"summary": {"data_sha256": "other", "model": "m"}}, f)
            with self.assertRaises(SystemExit):
                ac_eval.rescore([res, "--data", data])
            os.remove(os.path.join(d, "run", "ac_report.json"))
            with open(res, "a") as f:     # a step the test file does not hold
                f.write(json.dumps(dict(saved[2], id="99:action:0")) + "\n")
            with self.assertRaises(SystemExit):
                ac_eval.rescore([res, "--data", data])


if __name__ == "__main__":
    unittest.main()
