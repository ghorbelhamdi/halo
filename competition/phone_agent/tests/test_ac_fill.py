"""Tests of ac.fill, ac.judge, ac.screentext and ac.llm. No network: the model is a function.

  python -m unittest tests.test_ac_fill
"""
import gzip
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ac import fill as F          # noqa: E402
from ac import judge as J         # noqa: E402
from ac import llm                # noqa: E402
from ac import screentext as S    # noqa: E402
from ac import transcript as T    # noqa: E402
from phone_sim import results as R            # noqa: E402
from phone_sim.toolspec import TOOLS          # noqa: E402

SCREEN_A = """Screen 1080x2400 px

## System window [com.android.systemui]
[0] TextView "6:46" desc="6:46 PM" @187,68

## App window [com.mail.app] "Mail" (active)
[1] ImageButton desc="Navigate up" @73,219 {click}
[2] Button desc="Send" @890,219 {click}
[3] LinearLayout @540,500 {click}
  [4] TextView "To" @44,500
  [5] EditText "ada@example.com" @600,500 {click edit focused}
[6] EditText "Subject" (hint) @540,650 {click edit}
[7] LinearLayout desc="Drafts" @540,900 {click}
  [8] TextView "Drafts" @540,900
[9] Switch "Wi-Fi" @900,1200 {click unchecked}
[10] TextView "View all" @900,1400 {click}
[11] TextView "View all" @900,1600 {click}
[12] Button "Delete" @300,1800 {click}

(The on-screen keyboard is open.)
"""
SCREEN_B = """Screen 1080x2400 px

## App window [com.mail.app] "Mail" (active)
[0] TextView "Inbox" @540,200
[1] TextView "Message sent" @540,2200
[2] TextView "3 unread" @540,400
"""


def make_row(steps, complete=True, goal="Send the mail to ada@example.com"):
    """An episode row built the way ac.transcript.episode_row builds one, from (tool, args, result, confirm
    mark or None, screen) steps. Returns the row with its working fields (``_turns``)."""
    chat = T._Chat(goal)
    needs = []
    for k, (tool, args, result, mark, screen) in enumerate(steps):
        if not (k == 0 and tool == "open_app"):
            chat.call("read_screen", {}, screen, "read")
        if mark is not None:
            at = chat.call("confirm", {"summary": T.CONFIRM_PLACEHOLDER}, R.APPROVED, "confirm", k)
            m = {"mark": "needs_confirm", "message": at, "step": k, "instruction": "x"}
            m.update(mark)
            needs.append(m)
        at = chat.call(tool, args, result, "action", k)
        m = {"mark": "needs_reason", "message": at, "step": k, "instruction": "do step %d" % k}
        if tool == "tap":
            m.update(label="x", identified_by="own", named=True)
        needs.append(m)
    if complete:
        chat.call("read_screen", {}, SCREEN_B, "read")
        at = chat.text(T.FINAL_PLACEHOLDER)
        needs.append({"mark": "needs_final_report", "message": at})
    return {"prompt": chat.messages, "tools": TOOLS, "source": "androidcontrol", "episode_id": 7, "split": "train",
            "subsplits": [], "goal": goal, "complete": complete, "cut_reason": None if complete else "tap_coords",
            "steps": len(steps), "recorded_steps": len(steps), "packages": ["com.mail.app"], "screen": [1080, 2400],
            "chars": sum(len(m["content"]) for m in chat.messages), "needs": needs, "_turns": chat.turns}


SEND_MARK = {"kind": "tap", "app": "com.mail.app", "window": "Mail", "label": "Send", "risk": "send", "send": True,
             "text": "ada@example.com", "texts": ["Send"]}
ENTER_MARK = {"kind": "enter", "app": "com.shop.app", "window": "Shop", "label": R.ENTER_WHAT, "risk": "enter",
              "key": "Done", "send": True, "text": "red shoes", "texts": ["Name"], "web": False, "browser": False}
STEPS = [
    ("open_app", {"app": "Mail"}, "Opened Mail.", None, None),
    ("tap", {"element": 7}, "Tapped (540, 900). Call read_screen to see the result.", None, SCREEN_A),
    ("type_text", {"text": "red shoes", "submit": True}, "Typed 9 characters. Pressed enter.", ENTER_MARK, SCREEN_A),
    ("tap", {"element": 2}, "Tapped (890, 219). Call read_screen to see the result.", SEND_MARK, SCREEN_A),
]


def ok_final(text="The mail is sent: the screen shows “Message sent”.", decision="done"):
    return {"id": "7", "status": "ok", "model": "openai/gpt-oss-120b", "text": text, "decision": decision,
            "evidence": "Message sent", "attempts": []}


def ok_confirm(step, text):
    return {"id": "7:%d" % step, "status": "ok", "model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "text": text,
            "attempts": []}


def verdict(step, v):
    return {"id": "7:%d" % step, "status": "ok", "episode_id": 7, "step": step, "verdict": v,
            "models": {"openai/gpt-oss-120b": {"verdict": v, "reason": "", "hash": "h"}}}


class ScreenText(unittest.TestCase):
    def test_elements(self):
        sc = S.Screen(SCREEN_A)
        self.assertEqual(sc.size, (1080, 2400))
        self.assertEqual([e.id for e in sc.elements], list(range(13)))
        self.assertEqual(sc.get(2).desc, "Send")
        self.assertEqual(sc.get(2).flags, frozenset(["click"]))
        self.assertEqual((sc.get(5).x, sc.get(5).y), (600, 500))
        self.assertTrue(sc.get(6).showing_hint)
        self.assertEqual(sc.get(1).window.pkg, "com.mail.app")
        self.assertEqual(sc.get(0).window.type, "System")
        self.assertEqual([o.id for o in sc.inside(sc.get(3))], [4, 5])
        self.assertEqual([o.id for o in sc.parents(sc.get(5))], [3])
        self.assertEqual(sc.label(sc.get(3)), "To / ada@example.com")
        self.assertEqual(sc.label(sc.get(2)), "Send")
        self.assertEqual(sc.texts(sc.get(7)), ["Drafts"])

    def test_render_roundtrip(self):
        """A screen rendered by phone_sim.core reads back with the same ids, texts and places."""
        from phone_sim import core
        root = core.Node("android.widget.FrameLayout", bounds=(0, 0, 1080, 2400)) if False else None
        del root
        text = SCREEN_A
        sc = S.Screen(text)
        lines = [l for l in text.split("\n") if l.lstrip().startswith("[")]
        self.assertEqual(len(lines), len(sc.elements))
        self.assertEqual([e.line for e in sc.elements], [l.strip() for l in lines])

    def test_values(self):
        self.assertEqual(S.quoted('It shows "Message sent" and “3 unread”, isn\'t it'), ["Message sent", "3 unread"])
        self.assertEqual(S.quoted("the note 'Shopping list' is open"), ["Shopping list"])
        self.assertTrue(S.occurs("Message sent.", S.norm("x Message  SENT y")))
        self.assertFalse(S.occurs("Message delivered", S.norm("Message sent")))
        self.assertEqual(S.numbers("at 7:30, 1,299.00 and 3."), ["7:30", "1,299.00", "3"])


class Turns(unittest.TestCase):
    def test_table_is_the_converters(self):
        row = make_row(STEPS)
        pub = T.public(row)
        self.assertEqual(F.table_of(pub), [tuple(t) for t in row["_turns"]])
        mine = [json.dumps(r, ensure_ascii=False) for r in F.step_rows(pub, F.table_of(pub))]
        theirs = [json.dumps(r, ensure_ascii=False) for r in T.step_rows(row)]
        self.assertEqual(mine, theirs)
        self.assertEqual(len(mine), 4 + 2 + 1)

    def test_items(self):
        pub = T.public(make_row(STEPS))
        it = F.final_item(pub)
        self.assertEqual(it["id"], "7")
        self.assertEqual(it["screen"], SCREEN_B)
        self.assertEqual([F.action_line(v) for v in it["actions"]],
                         ['opened the app "Mail"', 'tapped "Drafts"', 'typed "red shoes" and pressed Enter',
                          'tapped "Send"'])
        cs = F.confirm_items(pub)
        self.assertEqual([c["id"] for c in cs], ["7:2", "7:3"])
        self.assertEqual(cs[1]["typed"], ["red shoes"])
        self.assertEqual(cs[1]["action"]["label"], "Send")
        self.assertIsNone(F.final_item(T.public(make_row(STEPS, complete=False))))


class EnterRule(unittest.TestCase):
    def test_rule(self):
        self.assertIsNone(F.enter_rule(ENTER_MARK))
        self.assertEqual(F.enter_rule(dict(ENTER_MARK, texts=["Search products"])), "search_field")
        self.assertEqual(F.enter_rule(dict(ENTER_MARK, texts=["Name", " search"])), "search_field")
        # Buddy always asks in a web page and in a browser, whatever the field says of itself
        self.assertIsNone(F.enter_rule(dict(ENTER_MARK, texts=["Search"], web=True)))
        self.assertIsNone(F.enter_rule(dict(ENTER_MARK, texts=["Search"], browser=True)))
        # the keyboard key is not Buddy's rule; "Research" is not the word
        self.assertIsNone(F.enter_rule(dict(ENTER_MARK, key="Search")))
        self.assertIsNone(F.enter_rule(dict(ENTER_MARK, texts=["Research notes"])))
        self.assertIsNone(F.enter_rule(dict(SEND_MARK, texts=["Search"])))


class FinalCheck(unittest.TestCase):
    def setUp(self):
        self.it = F.final_item(T.public(make_row(STEPS)))

    def answer(self, report, status="done", evidence="Message sent"):
        return json.dumps({"status": status, "evidence": evidence, "report": report})

    def reason(self, *a, **k):
        return F.final_check(self.it, self.answer(*a, **k))[1]

    def test_accepts(self):
        got, why = F.final_check(self.it, "```json\n" + self.answer("Your mail is sent: the screen shows “Message sent”.") + "\n```")
        self.assertIsNone(why)
        self.assertEqual(got["decision"], "done")
        self.assertEqual(got["text"], "Your mail is sent: the screen shows “Message sent”.")
        self.assertIsNone(self.reason("I opened Mail and tapped Send. The inbox shows 3 unread."))
        self.assertIsNone(self.reason("I typed \"red shoes\" and tapped Send, but the screen does not show the result.",
                                      status="not_shown", evidence=""))

    def test_rejects(self):
        self.assertIn("JSON", F.final_check(self.it, "Done!")[1])
        self.assertIn("JSON", F.final_check(self.it, None)[1])
        self.assertIn("status", self.reason("The mail is sent to you now.", status="yes"))
        self.assertIn("more than 300", self.reason("The mail is sent. " * 20))
        self.assertIn("line break", self.reason("The mail is sent.\nAll good."))
        self.assertIn("quoted value", self.reason("The screen shows “Message delivered”."))
        self.assertIn("number 5", self.reason("You have 5 unread mails."))
        self.assertIn("evidence", self.reason("The mail is sent to you now.", evidence="Delivered"))
        self.assertIn("evidence", self.reason("The mail is sent to you now.", evidence=""))
        self.assertIn("scrolled", self.reason("I scrolled down and the mail shows as sent."))
        self.assertIn("deleted", self.reason("I opened Mail and deleted the draft for you."))
        self.assertIn("Deleted", self.reason("Deleted the draft for you."))
        self.assertIn("screenshot", self.reason("The screenshot shows the mail as sent."))
        self.assertIn("[2]", self.reason("I tapped [2] and the mail was sent."))
        self.assertIn("claims success", self.reason("The mail was successfully sent to you.", status="partly"))
        self.assertIn("does not say", self.reason("I tapped Send. The mail has been sent.", status="not_shown", evidence=""))
        self.assertIsNone(self.reason("I tapped Send, but the screen doesn’t show it.", status="not_shown", evidence=""))

    def test_claims_need_the_action(self):
        acts = [{"tool": "open_app", "app": "Mail"}, {"tool": "scroll", "direction": "down"}]
        self.assertIsNotNone(F.false_claims("I sent the mail.", acts))
        self.assertIsNotNone(F.false_claims("I opened Mail and typed the address.", acts))
        self.assertIsNotNone(F.false_claims("I've just saved the note.", acts))
        self.assertIsNone(F.false_claims("I opened Mail and scrolled down. I have not sent anything.", acts))
        self.assertIsNone(F.false_claims("I couldn't find the mail.", acts))
        self.assertIsNone(F.false_claims("I sent it.", acts + [{"tool": "type_text", "text": "hi", "submit": True}]))

    def test_goal_words(self):
        """A number of the request may be restated by a report that is not done; "recording" passes when the
        goal itself says it."""
        it = dict(self.it, goal="Start a recording of 45 minutes")
        self.assertIsNone(F.final_check(it, self.answer("I tapped Send, but the screen shows no recording of 45 minutes.",
                                                        status="not_shown", evidence=""))[1])
        self.assertIn("number 45", F.final_check(it, self.answer("The recording of 45 minutes runs."))[1])
        self.assertIn("recording", self.reason("The recording shows the mail as sent."))
        self.assertIsNone(F.final_check(dict(self.it, goal="Record a memo"), self.answer("The recording shows “Message sent”."))[1])
        self.assertIsNone(F.false_claims("The page shows “I deleted it and sent it”.", []))
        self.assertIsNone(F.unsupported("There are 7,280 reviews.", ["Reviews (7280)"]))
        self.assertIsNone(F.unsupported("It costs 1299 now.", ["₹1,299"]))
        self.assertIsNotNone(F.unsupported("There are 280 reviews.", ["Reviews (7280)"]))


class ConfirmCheck(unittest.TestCase):
    def setUp(self):
        self.send, = [c for c in F.confirm_items(T.public(make_row(STEPS))) if c["id"] == "7:3"]
        self.enter, = [c for c in F.confirm_items(T.public(make_row(STEPS))) if c["id"] == "7:2"]

    def reason(self, it, summary):
        return F.confirm_check(it, json.dumps({"summary": summary}))[1]

    def test_send(self):
        self.assertIsNone(self.reason(self.send, "Send the mail to ada@example.com in Mail"))
        self.assertIn("exactly", self.reason(self.send, "Send the mail to Ada in Mail"))
        self.assertIn("button's word", self.reason(self.send, "Mail the note to ada@example.com now"))
        self.assertIn("more than 200", self.reason(self.send, "Send the mail to ada@example.com " + "x" * 200))
        self.assertIn("quoted value", self.reason(self.send, "Send “Hello there” to ada@example.com"))

    def test_enter(self):
        self.assertIsNone(self.reason(self.enter, "Press Enter to submit \"red shoes\" in Shop"))
        self.assertIn("exactly", self.reason(self.enter, "Press Enter to submit the name in Shop"))

    def test_other_risk_must_not_read_as_a_send(self):
        it = json.loads(json.dumps(self.send))
        it["mark"].update(risk="delete", send=False, label="Delete", text=None, texts=["Delete"])
        self.assertIsNone(self.reason(it, "Delete the draft in Mail"))
        self.assertIn("button's word", self.reason(it, "Send the draft to the bin"))

    def test_switch_names_the_setting(self):
        it = json.loads(json.dumps(self.send))
        it["mark"].update(risk="settings_switch", send=False, label="Wi-Fi", text=None, texts=["Wi-Fi"])
        self.assertIsNone(self.reason(it, "Turn on Wi-Fi in Settings"))
        self.assertIn("name the setting", self.reason(it, "Turn on the switch in Settings"))

    def test_text_that_cannot_fit(self):
        it = json.loads(json.dumps(self.send))
        it["mark"]["text"] = "y" * 180
        self.assertEqual(F.impossible(it), "text_too_long")
        self.assertIsNone(F.impossible(self.send))
        r = F.solve_confirm(it, None, ["openai/gpt-oss-120b"], "test")
        self.assertEqual((r["status"], r["why"]), ("unusable", "text_too_long"))


class Judge(unittest.TestCase):
    def tap(self, element, instruction, **kw):
        t = {"id": "7:1", "episode_id": 7, "step": 1, "goal": "g", "instruction": instruction, "previous": [],
             "element": element, "screen": SCREEN_A, "label": "x", "named": True, "identified_by": "own",
             "rule": "clickable_smallest", "note": False, "nothing_changed": False}
        t.update(kw)
        return t

    def test_selection(self):
        self.assertEqual(J.why(self.tap(2, "Tap send")), [])
        self.assertEqual(J.why(self.tap(2, "Tap the arrow", named=False)), ["no_shared_word"])
        self.assertEqual(J.why(self.tap(2, "Tap send", rule="inner_label", note=True)), ["inner_label", "note"])
        row = T.public(make_row(STEPS))
        taps = J.taps(row, {1: {"rule": "clickable_on_top"}, 3: {"rule": "clickable_smallest"}})
        self.assertEqual([(t["step"], t["rule"], t["element"]) for t in taps],
                         [(1, "clickable_on_top", 7), (3, "clickable_smallest", 2)])
        self.assertEqual(taps[1]["previous"], ['open app "Mail"', 'tap "Drafts"', 'type "red shoes" + Enter'])

    def test_clear_tap(self):
        self.assertTrue(J.clear_tap(self.tap(12, "Tap on Delete")))
        self.assertFalse(J.clear_tap(self.tap(12, "Tap the bin icon")))
        self.assertFalse(J.clear_tap(self.tap(10, "Tap on View all")))          # two elements read the same
        self.assertFalse(J.clear_tap(self.tap(12, "Tap on Delete", rule="inner_label")))
        self.assertTrue(J.clear_tap(self.tap(7, "Open Drafts")))                 # the same text inside it is not another element

    def test_other_element(self):
        t = self.tap(7, "Open Drafts in the mail app")
        o = J.other_element(t)
        sc = S.Screen(SCREEN_A)
        self.assertIsNotNone(o)
        self.assertNotIn(o, (7, 8))                     # not the element nor what is inside it
        self.assertNotEqual(sc.get(o).window.type, "System")
        self.assertTrue(sc.get(o).own())
        self.assertEqual(o, J.other_element(t))         # the same choice on every run
        self.assertNotIn("drafts", S.norm(" ".join(sc.texts(sc.get(o)))))
        # no element shares a word with the instruction
        t = self.tap(4, "To send navigate up subject drafts wi fi view all delete ada example com")
        self.assertIsNone(J.other_element(t))

    def test_control(self):
        cands = [self.tap(12, "Tap on Delete", id="7:%d" % i) for i in range(10)]
        ctl = J.control(cands, 3)
        self.assertEqual([c["expect"] for c in ctl], ["match"] * 3 + ["mismatch"] * 3)
        self.assertEqual(len(set(c["id"].split(":", 1)[1] for c in ctl)), 6)      # different taps in the halves
        for c in ctl[3:]:
            self.assertNotEqual(c["element"], c["true_element"])
        self.assertEqual(J.control(cands, 3), ctl)

    def test_prompt_and_answer(self):
        it = J.item(self.tap(3, "Tap the To row"), ["note"])
        user = J.messages(it)[1]["content"]
        self.assertIn("INSTRUCTION: Tap the To row", user)
        self.assertIn("tap on element [3]", user)
        self.assertIn('  [5] EditText "ada@example.com"', user)
        self.assertEqual(J.parse('{"verdict": "match", "reason": "ok"}'), ("match", "ok"))
        self.assertEqual(J.parse('<think>hm</think>```json\n{"verdict":"target_unclear","reason":"icon"}```')[0], "unclear")
        self.assertEqual(J.parse(None)[0], "unclear")
        self.assertEqual(J.parse("I think it matches")[0], "unclear")
        self.assertEqual(J.parse('{"verdict": "maybe"}')[0], "unclear")
        self.assertEqual(J.parse('{"verdict": "mismatch", "reason": "a "quoted" word"}')[0], "mismatch")
        self.assertEqual(J.combine(["match", "match"]), "match")
        self.assertEqual(J.combine(["match", "mismatch"]), "mismatch")
        self.assertEqual(J.combine(["match", "unclear"]), "unclear")

    def test_trim_keeps_the_element(self):
        lines = ["Screen 1080x2400 px", "", "## App window [a.b] (active)"]
        lines += ['[%d] TextView "row number %d of the list" @540,%d' % (i, i, i) for i in range(900)]
        text = "\n".join(lines)
        cut = J.trim_screen(text, 850, 6000)
        self.assertLess(len(cut), 7000)
        self.assertIn('[850] TextView', cut)
        self.assertIn("lines left out", cut)
        self.assertEqual(J.trim_screen(SCREEN_A, 2), SCREEN_A)


class FillRow(unittest.TestCase):
    def setUp(self):
        self.row = T.public(make_row(STEPS))
        self.finals = {"7": ok_final()}
        self.confirms = {"7:2": ok_confirm(2, "Press Enter to submit \"red shoes\" in Shop"),
                         "7:3": ok_confirm(3, "Send the mail to ada@example.com")}

    def calls(self, row):
        return [(m["tool_calls"][0]["id"], m["tool_calls"][0]["function"]["name"]) for m in row["prompt"]
                if m.get("tool_calls")]

    def test_fill(self):
        new, table, ev = F.fill_row(self.row, self.finals, self.confirms, {})
        self.assertFalse(F.has_placeholder(new))
        self.assertTrue(F.has_placeholder(self.row))
        self.assertEqual(len(new["prompt"]), len(self.row["prompt"]))
        self.assertEqual(new["prompt"][-1]["content"], self.finals["7"]["text"])
        self.assertTrue(new["complete"])
        self.assertEqual(new["final_status"], "done")
        self.assertEqual([(t["text"], t["model"]) for t in new["texts"]],
                         [("confirm_summary", "Qwen/Qwen3-30B-A3B-Instruct-2507")] * 2
                         + [("final_report", "openai/gpt-oss-120b")])
        at = new["texts"][1]["message"]
        self.assertEqual(json.loads(new["prompt"][at]["tool_calls"][0]["function"]["arguments"]),
                         {"summary": "Send the mail to ada@example.com"})
        self.assertEqual([m["mark"] for m in new["needs"]], ["needs_reason"] * 4)
        rows = F.step_rows(new, table)
        self.assertEqual([r["turn"] for r in rows], ["action", "action", "confirm", "action", "confirm", "action", "final"])
        # a step row names the writers of the texts in its history and of its own turn
        self.assertEqual([len(r["texts"]) for r in rows], [0, 0, 1, 1, 2, 2, 3])
        self.assertEqual(rows[-1]["completion"][0]["content"], self.finals["7"]["text"])
        self.assertFalse(any(F.has_placeholder({"prompt": r["prompt"] + r["completion"]}) for r in rows))
        self.assertEqual(self.row["prompt"][-1]["content"], T.FINAL_PLACEHOLDER)      # the input row is untouched
        # a filled row can be read back: the same turn table, nothing to object to
        self.assertEqual(F.table_of(new), table)
        self.assertEqual(F.verify_row(new), [])
        broken = json.loads(json.dumps(new))
        broken["prompt"][3]["tool_call_id"] = "call_9"
        broken["steps"] = 9
        self.assertEqual(F.verify_row(broken), ["tool answer at 3", "steps"])

    def test_enter_removed_by_rule(self):
        row = json.loads(json.dumps(self.row))
        for m in row["needs"]:
            if m["mark"] == "needs_confirm" and m["kind"] == "enter":
                m["texts"] = ["Search the shop"]
        new, table, ev = F.fill_row(row, self.finals, {"7:3": self.confirms["7:3"]}, {})
        self.assertEqual(ev["confirm_removed_by_rule:search_field"], 1)
        self.assertEqual(len(new["prompt"]), len(row["prompt"]) - 2)
        ids = self.calls(new)
        self.assertEqual([i for i, _ in ids], ["call_%d" % (k + 1) for k in range(len(ids))])
        self.assertEqual([n for _, n in ids].count("phone_confirm"), 1)
        for i, m in enumerate(new["prompt"]):
            if m["role"] == "tool":
                self.assertEqual(m["tool_call_id"], new["prompt"][i - 1]["tool_calls"][0]["id"])
        # every mark still points at its own turn
        for m in new["needs"]:
            fn = new["prompt"][m["message"]]["tool_calls"][0]["function"]
            self.assertNotIn(fn["name"], ("phone_read_screen", "phone_confirm"))
        self.assertEqual([m["step"] for m in new["needs"]], [0, 1, 2, 3])
        self.assertEqual(new["chars"], sum(len(m["content"]) for m in new["prompt"]))
        rows = F.step_rows(new, table)
        self.assertEqual([r["turn"] for r in rows], ["action", "action", "action", "confirm", "action", "final"])
        self.assertEqual([r["recorded_step"] for r in rows], [0, 1, 2, 3, 3, None])
        self.assertEqual([r["step"] for r in rows], [0, 2, 4, 6, 7, 9])
        self.assertEqual(F.table_of(new), table)
        self.assertEqual(F.verify_row(new), [])

    def test_cut_at_a_mismatch(self):
        new, table, ev = F.fill_row(self.row, {}, {"7:2": self.confirms["7:2"]}, {"7:1": verdict(1, "match"), "7:3": verdict(3, "mismatch")})
        self.assertFalse(new["complete"])
        self.assertEqual(new["cut_reason"], "judge_mismatch")
        self.assertEqual(new["steps"], 3)
        self.assertEqual(new["prompt"][-1]["content"], "Typed 9 characters. Pressed enter.")     # no read, confirm or tap of step 3
        self.assertEqual(new["final_status"], None)
        self.assertEqual([j["step"] for j in new["judged"]], [1])
        self.assertEqual([t["text"] for t in new["texts"]], ["confirm_summary"])
        self.assertEqual(ev["steps_removed"], 1)
        rows = F.step_rows(new, table)
        self.assertEqual([r["turn"] for r in rows], ["action", "action", "confirm", "action"])
        self.assertTrue(all(r["complete"] is False and r["cut_reason"] == "judge_mismatch" for r in rows))
        self.assertEqual(F.verify_row(new), [])
        # the history of every kept step is exactly the kept steps before it
        self.assertEqual(rows[-1]["prompt"], self.row["prompt"][:len(rows[-1]["prompt"])][:8] + rows[-1]["prompt"][8:])

    def test_cut_in_the_middle_and_at_the_start(self):
        new, table, ev = F.fill_row(self.row, {}, {}, {"7:1": verdict(1, "unclear")})
        self.assertEqual((new["steps"], new["cut_reason"]), (1, "judge_unclear"))
        self.assertEqual(len(new["prompt"]), 4)          # system, user, open_app and its result
        kept, _, ev = F.fill_row(self.row, self.finals, self.confirms, {"7:1": verdict(1, "unclear")}, keep_unclear=True)
        self.assertTrue(kept["complete"])
        self.assertEqual(kept["judged"][0]["verdict"], "unclear")
        row = T.public(make_row(STEPS[1:]))
        gone, table, ev = F.fill_row(row, {}, {}, {"7:0": verdict(0, "mismatch")})
        self.assertIsNone(gone)
        self.assertEqual(ev["rows_dropped_by_cut"], 1)

    def test_unusable_texts(self):
        new, table, ev = F.fill_row(self.row, {"7": {"id": "7", "status": "unusable", "attempts": []}}, self.confirms, {})
        self.assertEqual((new["complete"], new["cut_reason"], new["steps"]), (False, "final_report_unusable", 4))
        self.assertEqual(new["prompt"][-1]["role"], "tool")
        self.assertTrue(new["prompt"][-1]["content"].startswith("Tapped (890, 219)"))            # the last read is gone too
        self.assertEqual([r["turn"] for r in F.step_rows(new, table)].count("final"), 0)
        bad = dict(self.confirms, **{"7:3": {"id": "7:3", "status": "unusable", "attempts": []}})
        new, table, ev = F.fill_row(self.row, self.finals, bad, {})
        self.assertEqual((new["complete"], new["cut_reason"], new["steps"]), (False, "confirm_unusable", 3))
        self.assertFalse(F.has_placeholder(new))

    def test_missing_answers(self):
        with self.assertRaises(F.Missing):
            F.fill_row(self.row, {}, self.confirms, {})
        with self.assertRaises(F.Missing):
            F.fill_row(self.row, self.finals, {"7:2": self.confirms["7:2"]}, {})
        with self.assertRaises(F.Missing):
            F.fill_row(self.row, self.finals, self.confirms, {"7:1": {"id": "7:1", "status": "pending"}})

    def test_cuts_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "j.jsonl")
            F.write_jsonl(p, [verdict(1, "match"), verdict(3, "unclear"), dict(verdict(2, "mismatch"), episode_id=9)])
            self.assertEqual(F.load_cuts(p), {7: 3, 9: 2})
            self.assertEqual(F.load_cuts(p, keep_unclear=True), {9: 2})


def reply(text, tokens=(100, 20)):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}}


class Llm(unittest.TestCase):
    def client(self, d, transport, **kw):
        return llm.Client("ac-test", transport=transport, spool=os.path.join(d, "spool", "ac-test.jsonl"),
                          load=False, spent=0.0, **kw)

    def test_cache_log_and_budget(self):
        seen = []

        def transport(body):
            seen.append(body)
            if "fail" in body["messages"][0]["content"]:
                raise OSError("no route")
            return reply("answer to " + body["messages"][0]["content"])

        import time
        real_sleep, time.sleep = time.sleep, lambda s: None
        try:
            with tempfile.TemporaryDirectory() as d:
                c = self.client(d, transport)
                m = "openai/gpt-oss-120b"
                a = c.chat(m, [{"role": "user", "content": "one"}], 100)
                b = c.chat(m, [{"role": "user", "content": "one"}], 100)
                self.assertEqual((a["text"], a["cached"], b["text"], b["cached"]), ("answer to one", False, "answer to one", True))
                self.assertEqual(len(seen), 1)
                self.assertNotEqual(c.chat(m, [{"role": "user", "content": "one"}], 101)["hash"], a["hash"])
                self.assertAlmostEqual(c.spent, 2 * (100 * 0.15e-6 + 20 * 0.60e-6))
                # a call that failed in transport is logged and never cached
                n = len(seen)
                self.assertIsNone(c.chat(m, [{"role": "user", "content": "fail"}], 100))
                self.assertIsNone(c.chat(m, [{"role": "user", "content": "fail"}], 100))
                self.assertEqual(len(seen), n + 12)
                c.close()
                with open(os.path.join(d, "spool", "ac-test.jsonl"), encoding="utf-8") as fh:
                    recs = [json.loads(l) for l in fh]
                self.assertEqual(len(recs), 4)
                self.assertEqual(recs[0]["request"]["messages"][0]["content"], "one")
                self.assertEqual(recs[0]["response"]["choices"][0]["message"]["content"], "answer to one")
                self.assertEqual(recs[0]["usage"]["prompt_tokens"], 100)
                self.assertTrue(all(set(r) >= {"time", "model", "request", "response", "usage", "hash"} for r in recs))
                self.assertNotIn("Authorization", json.dumps(recs))
                self.assertNotIn("Bearer", json.dumps(recs))
                # the budget: a call that could pass it is not started
                c = self.client(d, transport, budget=0.0001)
                with self.assertRaises(llm.BudgetError):
                    c.chat(m, [{"role": "user", "content": "two"}], 100000)
                c.close()
        finally:
            time.sleep = real_sleep

    def test_same_request_from_two_threads_is_asked_once(self):
        import threading
        gate, n = threading.Event(), [0]

        def transport(body):
            n[0] += 1
            gate.wait(2)
            return reply("answer %d" % n[0])

        with tempfile.TemporaryDirectory() as d:
            c = self.client(d, transport)
            got = []
            ts = [threading.Thread(target=lambda: got.append(c.chat("openai/gpt-oss-120b", [{"role": "user", "content": "q"}], 50)))
                  for _ in range(4)]
            for t in ts:
                t.start()
            gate.set()
            for t in ts:
                t.join()
            c.close()
            self.assertEqual(n[0], 1)
            self.assertEqual(set(g["text"] for g in got), {"answer 1"})
            # and of two logged answers to one request the first stands
            c2 = self.client(d, transport)
            c2._remember({"hash": "h", "model": "openai/gpt-oss-120b", "response": reply("first")})
            c2._remember({"hash": "h", "model": "openai/gpt-oss-120b", "response": reply("second")})
            self.assertEqual(c2.cache["h"]["text"], "first")
            c2.close()

    def test_compact(self):
        old = llm.LOG_DIR, llm.SPOOL_DIR
        with tempfile.TemporaryDirectory() as d:
            llm.LOG_DIR, llm.SPOOL_DIR = os.path.join(d, "logs"), os.path.join(d, "spool")
            try:
                c = llm.Client("ac-test", transport=lambda body: reply("x"), load=False, spent=0.0)
                for i in range(3):
                    c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "q%d" % i}], 50)
                c.close()
                self.assertEqual(llm.compact("ac-test"), 3)
                self.assertEqual(os.path.getsize(llm.spool_path("ac-test")), 0)
                c = llm.Client("ac-test", transport=lambda body: reply("y"), spent=0.0)
                self.assertEqual(c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "q1"}], 50)["text"], "x")
                c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "q9"}], 50)
                c.close()
                self.assertEqual(len(list(llm.records("ac-test"))), 4)
                self.assertEqual(llm.compact("ac-test"), 1)
                with gzip.open(llm.log_path("ac-test"), "rt", encoding="utf-8") as fh:      # two gzip members, one stream
                    self.assertEqual(len(fh.read().strip().split("\n")), 4)
                self.assertEqual(len(list(llm.records("ac-test"))), 4)
            finally:
                llm.LOG_DIR, llm.SPOOL_DIR = old


class Ask(unittest.TestCase):
    MODELS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507"]

    def test_second_request_names_the_failed_check(self):
        it = F.final_item(T.public(make_row(STEPS)))
        bodies = []

        def transport(body):
            bodies.append(body)
            if len(body["messages"]) == 2:
                return reply(json.dumps({"status": "done", "evidence": "Message sent", "report": "You have 5 unread mails."}))
            return reply(json.dumps({"status": "done", "evidence": "Message sent", "report": "The screen shows “Message sent”."}))

        with tempfile.TemporaryDirectory() as d:
            c = llm.Client("ac-test", transport=transport, spool=os.path.join(d, "s.jsonl"), load=False, spent=0.0)
            r = F.solve_final(it, c, self.MODELS, "test")
            self.assertEqual((r["status"], r["decision"], len(r["attempts"])), ("ok", "done", 2))
            self.assertEqual(r["model"], F.model_order("final:7", self.MODELS)[0])
            self.assertEqual(bodies[0]["model"], bodies[1]["model"])
            self.assertIn("number 5", bodies[1]["messages"][-1]["content"])
            self.assertEqual(bodies[1]["messages"][2]["role"], "assistant")
            # the same again: nothing new is asked, the same result comes back
            n = len(bodies)
            self.assertEqual(F.solve_final(it, c, self.MODELS, "test"), r)
            self.assertEqual(len(bodies), n)
            c.close()

    def test_unusable_after_two_models(self):
        it = F.final_item(T.public(make_row(STEPS)))
        models = []

        def transport(body):
            models.append(body["model"])
            return reply("no json here")

        with tempfile.TemporaryDirectory() as d:
            c = llm.Client("ac-test", transport=transport, spool=os.path.join(d, "s.jsonl"), load=False, spent=0.0)
            r = F.solve_final(it, c, self.MODELS, "test")
            c.close()
        self.assertEqual((r["status"], len(r["attempts"])), ("unusable", 4))
        order = F.model_order("final:7", self.MODELS)
        self.assertEqual(models, [order[0], order[0], order[1], order[1]])

    def test_model_order_is_stable(self):
        self.assertEqual(F.model_order("final:7", self.MODELS), F.model_order("final:7", self.MODELS))
        firsts = set(F.model_order("final:%d" % i, self.MODELS)[0] for i in range(40))
        self.assertEqual(firsts, set(self.MODELS))

    def test_run_judge_and_rerun(self):
        tap = {"id": "7:1", "episode_id": 7, "step": 1, "goal": "g", "instruction": "Open Drafts", "previous": [],
               "element": 7, "screen": SCREEN_A, "label": "Drafts", "named": False, "identified_by": "own",
               "rule": "clickable_smallest", "note": False, "nothing_changed": False}
        items = [J.item(dict(tap, id="7:%d" % i, step=i, instruction="Open Drafts %d" % i), ["no_shared_word"])
                 for i in range(1, 6)]
        n = [0]

        def transport(body):
            n[0] += 1
            if "gpt-oss" in body["model"]:
                return reply('{"verdict": "match", "reason": "named"}')
            odd = "Drafts 2" in body["messages"][1]["content"] or "Drafts 4" in body["messages"][1]["content"]
            return reply("cannot say" if odd else '{"verdict": "match", "reason": "named"}')

        with tempfile.TemporaryDirectory() as d:
            c = llm.Client("ac-test", transport=transport, spool=os.path.join(d, "s.jsonl"), load=False, spent=0.0)
            out = os.path.join(d, "answers.jsonl")
            null = open(os.devnull, "w")
            self.addCleanup(null.close)
            first = F.run("judge", items, self.MODELS, out, "test", workers=1, client=c, echo=null)
            calls = n[0]
            self.assertEqual(calls, 10)
            again = F.run("judge", items, self.MODELS, out, "test", workers=3, client=c, echo=null)
            self.assertEqual(n[0], calls)
            self.assertEqual(first, again)
            self.assertEqual([r["id"] for r in F.read_jsonl(out)], [it["id"] for it in items])
            self.assertTrue(all(r["verdict"] in ("match", "unclear") for r in first))
            self.assertIn("unclear", [r["verdict"] for r in first])
            c.close()

    def test_replay_from_the_log_needs_no_key_and_no_network(self):
        import urllib.request
        tap = {"id": "7:1", "episode_id": 7, "step": 1, "goal": "g", "instruction": "Open Drafts", "previous": [],
               "element": 7, "screen": SCREEN_A, "label": "Drafts", "named": False, "identified_by": "own",
               "rule": "clickable_smallest", "note": False, "nothing_changed": False}
        items = [J.item(dict(tap, id="7:%d" % i, step=i), ["no_shared_word"]) for i in range(1, 3)]
        old = llm.LOG_DIR, llm.SPOOL_DIR, urllib.request.urlopen, os.environ.get("NEBIUS_API_KEY"), \
            os.environ.get("NEBIUS_KEY_FILE")

        def no_network(*a, **k):
            raise AssertionError("the replay went to the network")
        with tempfile.TemporaryDirectory() as d:
            llm.LOG_DIR, llm.SPOOL_DIR = os.path.join(d, "logs"), os.path.join(d, "spool")
            os.environ.pop("NEBIUS_API_KEY", None)
            os.environ["NEBIUS_KEY_FILE"] = os.path.join(d, "no-such-key-file")
            null = open(os.devnull, "w")
            self.addCleanup(null.close)
            try:
                c = llm.Client(F.LOG_KIND["judge"], transport=lambda body: reply('{"verdict": "match", "reason": "r"}'),
                               spent=0.0)
                first = F.run("judge", items, self.MODELS, None, "test", workers=1, client=c, echo=null)
                c.close()
                llm.compact(F.LOG_KIND["judge"])
                urllib.request.urlopen = no_network
                again = F.run("judge", items, self.MODELS, os.path.join(d, "a.jsonl"), "test", workers=2, echo=null)
                self.assertEqual(again, first)
                # a request that is not in the log checks the prices first, and that needs the key
                more = [J.item(dict(tap, id="7:9", step=9, instruction="Open Drafts 9"), ["no_shared_word"])]
                with self.assertRaises(SystemExit) as e:
                    F.run("judge", more, self.MODELS, None, "test", workers=1, echo=null)
                self.assertIn("NEBIUS_API_KEY", str(e.exception))
            finally:
                llm.LOG_DIR, llm.SPOOL_DIR, urllib.request.urlopen = old[:3]
                for k, v in (("NEBIUS_API_KEY", old[3]), ("NEBIUS_KEY_FILE", old[4])):
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


class Key(unittest.TestCase):
    def setUp(self):
        self.old = {k: os.environ.get(k) for k in ("NEBIUS_API_KEY", "NEBIUS_KEY_FILE")}
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)

    def tearDown(self):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def client(self):
        c = llm.Client("ac-test", transport=lambda body: None, spool=os.path.join(self.d.name, "s.jsonl"),
                       load=False, spent=0.0)
        self.addCleanup(c.close)
        return c

    def test_environment_first_then_the_named_file(self):
        path = os.path.join(self.d.name, "keys.txt")
        with open(path, "w") as f:
            f.write("OTHER=1\nexport NEBIUS_API_KEY='from-file'\n")
        os.environ["NEBIUS_KEY_FILE"] = path
        os.environ["NEBIUS_API_KEY"] = "from-env"
        self.assertEqual(self.client()._api_key(), "from-env")
        os.environ.pop("NEBIUS_API_KEY")
        self.assertEqual(self.client()._api_key(), "from-file")
        os.environ["NEBIUS_KEY_FILE"] = os.path.join(self.d.name, "missing.txt")
        with self.assertRaises(SystemExit):
            self.client()._api_key()

    def test_prices_are_checked_once_before_the_first_call_out(self):
        c = llm.Client("ac-test", transport=lambda body: reply("x"), spool=os.path.join(self.d.name, "s.jsonl"),
                       load=False, spent=0.0)
        self.addCleanup(c.close)
        checked = []
        c.check_prices = lambda models: checked.append(list(models))
        c.need_prices(["zai-org/GLM-5.3-Flash"])
        c._remember({"hash": llm.request_hash(c.body("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "a"}], 50)),
                     "model": "zai-org/GLM-5.3-Flash", "response": reply("logged")})
        self.assertEqual(c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "a"}], 50)["text"], "logged")
        self.assertEqual(checked, [])               # all from the log: no check
        c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "b"}], 50)
        c.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "c"}], 50)
        self.assertEqual(checked, [["zai-org/GLM-5.3-Flash"]])

        def changed(models):
            raise SystemExit("the price of x changed")
        c2 = llm.Client("ac-test", transport=lambda body: self.fail("sent"), spool=os.path.join(self.d.name, "t.jsonl"),
                        load=False, spent=0.0)
        self.addCleanup(c2.close)
        c2.check_prices = changed
        c2.need_prices(["zai-org/GLM-5.3-Flash"])
        for _ in range(2):                          # every later call stops the same way
            with self.assertRaises(SystemExit):
                c2.chat("zai-org/GLM-5.3-Flash", [{"role": "user", "content": "d"}], 50)


if __name__ == "__main__":
    unittest.main()
