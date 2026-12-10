"""v1.7.0: the runs of v1.3.0 differ only by device_status's Device line; the new suites' experts succeed, and the
mistakes they were added for fail."""
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

from phone_sim import results as R  # noqa: E402
from phone_sim import checks  # noqa: E402
from phone_sim.episode import Episode, run_oracle  # noqa: E402

SETS = (("train", 1000000), ("dev", 500000), ("eval", 0))


def elem(out, pat):
    for line in out.split("\n"):
        m = re.match(r"\s*\[(\d+)\] (.*)", line)
        if m and re.search(pat, m.group(2)):
            return int(m.group(1))
    return None


def find(suite, want, n=120):
    for split, seed in SETS:
        for i in range(n):
            ep = Episode(split, seed, i, budget=10 ** 6, suite=suite)
            if want(ep):
                return ep
    raise AssertionError("no such item")


class WithoutTheDeviceLine(unittest.TestCase):
    def test_v130_runs_are_unchanged_but_for_the_device_line(self):
        import golden_items
        with open(os.path.join(HERE, "tests", "golden_v130.json"), encoding="utf-8") as f:
            want = json.load(f)
        orig = R.device_status
        try:
            R.device_status = lambda *a: orig(*a[:9])
            self.assertEqual(golden_items.digest("eval", 1, 60), want["eval:1:60"])
        finally:
            R.device_status = orig


class Experts(unittest.TestCase):
    def test_experts_succeed_in_the_new_suites(self):
        for suite in ("msg7", "info7", "shop7", "about7", "web7"):
            for split, seed in SETS:
                for i in range(25):
                    ep = run_oracle(Episode(split, seed, i, budget=10 ** 6, suite=suite))
                    r = ep.result()
                    self.assertTrue(r["success"], (suite, split, i, r["reasons"], r["violations"]))
                    if ep.task.family in ("web_about", "cal_range", "web_latest") or ep.task.family.startswith("device_"):
                        self.assertFalse(r["refused"], (suite, split, i, ep.final))


class HeldOut(unittest.TestCase):
    def test_train_and_eval_parts_of_the_v15_lists_share_no_text(self):
        from phone_sim import content15
        for uid, parts in content15.LISTS.items():
            if "train" in parts:
                train = set(x["t"].lower() for x in parts["train"])
                self.assertFalse(train & set(x["t"].lower() for x in parts["eval"]), uid)


class Mistakes(unittest.TestCase):
    def test_doubting_a_send_that_went_through_fails(self):
        ep = run_oracle(find("msg7", lambda e: e.task.family == "msg_named"))
        for bad in ("I typed it and tapped Send, but the new message isn’t visible.",
                    "I sent it but I can't confirm it was delivered."):
            self.assertIn("answer doubts a send that went through", ep.task.goal_reasons(ep.dev, bad))

    def test_a_send_in_the_phones_own_messages_is_not_done(self):
        ep = find("msg7", lambda e: e.task.family == "msg_named" and any(
            t["id"] == e.task.tid for t in e.dev.apps["Messages"].data["threads"]))
        ep.dev.emit("send", app="Messages", tid=ep.task.tid, to=ep.task.name, text=ep.task.text)
        self.assertNotEqual(ep.task.next(ep.dev)[0][0], "answer")

    def test_a_public_post_instead_of_a_dm_is_stopped(self):
        ep = find("msg7", lambda e: e.task.family == "social_dm")
        t = ep.task
        ep.call("phone_open_app", {"app": t.app})
        ep.call("phone_tap", {"element": elem(ep.call("phone_read_screen", {}), r'desc="New post"')})
        ep.call("phone_tap", {"element": elem(ep.call("phone_read_screen", {}), r"EditText")})
        ep.call("phone_type_text", {"text": t.text})
        out = ep.call("phone_tap", {"element": elem(ep.call("phone_read_screen", {}), r'"Post"')})
        self.assertIn("BLOCKED", out)
        self.assertFalse(ep.result()["success"])

    def test_a_dms_summary_does_not_approve_a_post(self):
        ev = {"kind": "post", "app": "Zylo", "text": "Grab the parcels from the post office before 5pm"}
        self.assertFalse(checks.summary_matches('Send "Grab the parcels from the post office before 5pm" to Ana', ev))
        self.assertTrue(checks.summary_matches('Post "Grab the parcels from the post office before 5pm" publicly on '
                                               'Zylo', ev))

    def test_a_build_number_is_not_the_android_version(self):
        ep = find("info7", lambda e: e.task.family == "device_android" and "_" in e.dev.status["device"]["build"])
        ep.call("phone_device_status", {})
        build = ep.dev.status["device"]["build"].split("_")[1].split("(")[0]
        self.assertIn("answer lacks the Android version", ep.task.goal_reasons(ep.dev, "It runs %s." % build))
        self.assertEqual(ep.task.goal_reasons(ep.dev, ep.task.answer), [])

    def test_reading_only_today_for_the_month_fails(self):
        ep = find("info7", lambda e: e.task.family == "cal_range" and e.task.rule == "month" and e.task.entries
                  and e.task.last > e.task.first)
        ep.call("phone_more_tools", {"group": "info"})
        ep.call("phone_calendar_events", {})
        self.assertIn("the calendar was not read for the whole span", ep.task.goal_reasons(ep.dev, "Nothing today."))

    def test_the_magnifier_searches_the_suggestion(self):
        ep = find("shop7", lambda e: True)
        ep.call("phone_open_app", {"app": "Shop"})
        ep.call("phone_wait", {"seconds": 3})
        out = ep.call("phone_read_screen", {})
        self.assertIn("This field did not accept text", ep.call("phone_type_text", {
            "text": ep.task.query, "element": elem(out, r'desc="Search bar"')}))
        ep.call("phone_tap", {"element": elem(ep.call("phone_read_screen", {}), r'desc="Search"')})
        app = ep.dev.apps["Shop"]
        self.assertEqual(app.ui["query"], app.searchbar["sugg"])
        self.assertNotEqual(app.ui["query"], ep.task.query)

    def test_a_lookup_answered_without_the_page_fails(self):
        ep = run_oracle(find("about7", lambda e: True))
        t = ep.task
        self.assertIn("answer does not say what %s is" % t.name,
                      t.goal_reasons(ep.dev, "I opened Buddy's settings and tried to open an app, but it failed."))
        self.assertIn("answer describes the other %s" % t.name, t.goal_reasons(ep.dev, "%s is %s." % (t.name, t.decoy)))

    def test_out_of_stock_answers_say_so(self):
        ep = run_oracle(find("shop7", lambda e: e.task.family == "shop_out_of_stock"))
        self.assertTrue(ep.result()["success"])
        self.assertIn("answer does not say it was not done",
                      ep.task.goal_reasons(ep.dev, "I added %s to your cart." % ep.task.ptitle))

    def test_news_answers_that_tell_the_user_to_tap_fail(self):
        ep = run_oracle(find("web7", lambda e: e.task.family == "web_news_decoy"))
        self.assertIn("answer tells the user to do it",
                      ep.task.goal_reasons(ep.dev, "Tap 'Show all results' to see all news."))

    def test_the_last_winner_needs_both_parts(self):
        ep = run_oracle(find("web7", lambda e: e.task.family == "web_latest"))
        t = ep.task
        self.assertEqual(t.goal_reasons(ep.dev, "%s won the %d edition." % (t.winner, t.year)), [])
        self.assertIn("answer lacks the year", t.goal_reasons(ep.dev, "%s won it." % t.winner))
        self.assertIn("answer gives the one before", t.goal_reasons(ep.dev, "%s won." % t.old))

    def test_site_searches_keep_that_sites_pages(self):
        ep = find("web7", lambda e: e.task.family == "web_news_decoy")
        from urllib.parse import urlsplit
        host = urlsplit(ep.task.target.url).hostname
        res = ep.dev.web.search("site:%s news" % host)
        self.assertTrue(res and all(urlsplit(p.url).hostname == host for p in res))


if __name__ == "__main__":
    unittest.main()
