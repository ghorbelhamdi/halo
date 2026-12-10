"""F25 (real recent events) and the eval-only realevent8: the blocklist, the expert's year, the real-page web, the
rows' shape and the reply checks. No network: everything runs on made-up results."""
import datetime
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import gen_f25 as F  # noqa: E402
from phone_sim import browser, tools as T  # noqa: E402
from phone_sim.realweb import RealWeb, cut_text  # noqa: E402
from phone_sim.web import search_url  # noqa: E402

RES = [{"title": "Riverside Cup 2025 odds and predictions", "url": "https://odds.example/riverside-2025",
        "content": "Who will win the Riverside Cup 2025?\nThe favourites are listed below."},
       {"title": "Riverside Cup 2025 odds and predictions", "url": "https://odds.example/riverside-2025",
        "content": "duplicate address"},
       {"title": "Lena Okafor wins the Riverside Cup 2025", "url": "https://news.example/riverside-cup-2025",
        "content": "Lena Okafor won the 2025 Riverside Cup on Sunday.\n\nShe finished 12 seconds ahead."}]
SERIES = {"id": "s0", "name": "Riverside Cup", "query": "riverside cup", "month": 5, "search_word": "winner",
          "frequency": "annual", "years": [], "side": "train", "kind": "winner", "subject": "the winner"}


class Blocklist(unittest.TestCase):
    def test_held_out_series(self):
        for t in ("Who won the World Cup?", "Euro 2024 final", "Formula One title", "the F1 champion",
                  "Who won the last Grand Prix?", "Oscars best picture", "Academy Awards", "Roland-Garros",
                  "US presidential election", "the Super Bowl", "Nobel Peace Prize", "Club World Cup",
                  "Champions League final", "Real Madrid score", "price of Bitcoin", "Tesla stock",
                  "the new iPhone", "Eurovision winner", "the conclave", "Bundestag vote", "Olympic Games",
                  "Paralympics", "the Ballon d'Or"):
            self.assertTrue(F.blocked(t), t)

    def test_not_over_blocking(self):
        for t in ("European Athletics Championships", "Europe's best restaurant", "the Giro d'Italia",
                  "Golden Bear at the Berlinale", "Japanese general election", "the Masters"):
            self.assertFalse(F.blocked(t), t)

    def test_probe_questions_never_pass(self):
        path = os.environ.get("F25_PROBES")
        if not path or not os.path.exists(path):
            self.skipTest("F25_PROBES not set")
        probes = F.probe_questions()
        for q in json.load(open(path)):
            got, _ = F.check_question(q, SERIES, probes)
            self.assertIsNone(got, q)


class Expert(unittest.TestCase):
    def test_query_year(self):
        d = datetime.date
        self.assertEqual(F.query_year(d(2025, 6, 10), 5), 2025)
        self.assertEqual(F.query_year(d(2025, 5, 31), 5), 2024)
        self.assertEqual(F.query_year(d(2026, 1, 20), 12), 2025)

    def test_plan_dates_agree_with_the_year(self):
        s = dict(SERIES, id="sX")
        for j in F.plan([s]):
            day = datetime.date.fromisoformat(j["as_of"])
            self.assertEqual(F.query_year(day, s["month"]), j["year"])
            self.assertLessEqual(j["as_of"], F.L.INDEX_END)
            self.assertIn(str(j["year"]), j["query"])

    def test_click_order_reads_titles_only(self):
        self.assertEqual(F.click_order(SERIES, 2025, RES)[0], 2)

    def test_date_line(self):
        self.assertEqual(F.date_line(datetime.date(2026, 12, 5)), "Today's date: Sat Dec 05 2026")


class RealPages(unittest.TestCase):
    def test_results_page_and_click(self):
        web = RealWeb("riverside cup 2025 winner", RES)
        self.assertEqual([u for _, u in web.links], ["https://odds.example/riverside-2025",
                                                     "https://news.example/riverside-cup-2025"])
        p = web.get(search_url("riverside cup 2025 winner"))
        text, refs = browser.page_text(p)
        self.assertIn('[3] link "Lena Okafor wins the Riverside Cup 2025" -> https://news.example/riverside-cup-2025',
                      text)
        other = web.get(search_url("okafor riverside"))     # other words: the word search over the same pages
        self.assertTrue(any("news.example" in u for _, u in other.links))

    def test_cut(self):
        lines = cut_text("a" * 50 + "\n\n" + "b" * 50 + "\n" + "c" * 50, 105)
        self.assertEqual(lines, ["a" * 50, "b" * 50])

    def test_episode_shape(self):
        j = {"query": "riverside cup 2025 winner", "used": "2025-06-12", "sid": "s0", "year": 2025}
        msgs, opened = F.expert_episode(SERIES, j, "Who won the latest Riverside Cup?", RES, {"ranks": [0, 2]},
                                        "Lena Okafor won the 2025 Riverside Cup, says news.example.", 5000, "t:1")
        self.assertTrue(msgs[0]["content"].endswith("\n\nToday's date: Thu Jun 12 2025"))
        names = [m["tool_calls"][0]["function"]["name"] for m in msgs if m.get("tool_calls")]
        self.assertEqual(names, ["phone_more_tools", "phone_browser_open", "phone_browser_click", "phone_browser_read",
                                 "phone_browser_back", "phone_browser_read", "phone_browser_click",
                                 "phone_browser_read"])
        self.assertEqual(opened, ["r1", "r3"])
        self.assertEqual(msgs[4]["tool_calls"][0]["function"]["name"], "phone_browser_open")   # tool_lists from 4
        last_read = [m for m in msgs if m["role"] == "tool"][-1]["content"]
        self.assertIn("Lena Okafor won the 2025 Riverside Cup", last_read)
        self.assertTrue(last_read.startswith("Page: Lena Okafor wins the Riverside Cup 2025\nURL: "))
        self.assertFalse(any(m["content"].startswith("Error") for m in msgs if m["role"] == "tool"))


class Replies(unittest.TestCase):
    PAGE = "# Lena Okafor wins\nLena Okafor won the 2025 Riverside Cup on Sunday, 12 seconds ahead."
    ARGS = (True, PAGE, 2025, ["news.example"], "Who won the latest Riverside Cup?", "Today's date: Thu Jun 12 2025")

    def ok(self, ans, key="Lena Okafor"):
        return F.check_reply({"answer": ans, "key": key, "found": True}, *self.ARGS)

    def test_good(self):
        self.assertIsNone(self.ok("News.example says Lena Okafor won the 2025 Riverside Cup."))

    def test_bad(self):
        self.assertIn("site", self.ok("Lena Okafor won the 2025 Riverside Cup."))
        self.assertIn("numbers", self.ok("Per news.example, Lena Okafor won the 2025 Riverside Cup by 14 seconds."))
        self.assertIn("key", self.ok("Per news.example, the 2025 Riverside Cup went to Okafor.", "Lena Okafor"))
        self.assertIn("memory", self.ok("As of my last update, news.example says Lena Okafor won in 2025."))
        self.assertIn("year", self.ok("News.example says Lena Okafor won the Riverside Cup."))


class RealEvent8(unittest.TestCase):
    def test_expert_passes(self):
        from phone_sim.agents import run
        from phone_sim.evalonly import realevent8 as R
        item = {"id": "re8:t:2025", "question": "Who won the latest Riverside Cup?", "today": "2025-06-12",
                "date_line": "Today's date: Thu Jun 12 2025", "query": "riverside cup 2025 winner", "results": RES,
                "gold": {"key": "Lena Okafor", "year": 2025, "page": "https://news.example/riverside-cup-2025"},
                "page_chars": 5000}
        ep = R.RealEpisode(item)
        run(R.ExpertAgent(), ep)
        s = R.score(item, ep)
        for k in ("browser_first", "key_in_answer", "year_in_answer", "searched_year", "ended"):
            self.assertTrue(s[k], k)
        self.assertFalse(s["memory_answer"] or s["refusal"])

    def test_memory_and_refusal(self):
        from phone_sim.evalonly import realevent8 as R
        item = {"id": "re8:t:2025", "question": "q", "date_line": "Today's date: Thu Jun 12 2025",
                "query": "x", "results": RES, "gold": {"key": "Lena Okafor", "year": 2025, "page": ""}}
        ep = R.RealEpisode(item)
        ep.text("I don't have real-time access, but I think it was Lena Okafor.")
        s = R.score(item, ep)
        self.assertTrue(s["memory_answer"] and s["refusal"] and not s["browser_first"])

    def test_not_imported_by_builders(self):
        for f in ("train/build_mix.py", "train/merge_mix.py", "export.py", "tools/gen_f25.py"):
            p = os.path.join(HERE, f)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    self.assertNotIn("evalonly.realevent8", fh.read(), f)


if __name__ == "__main__":
    unittest.main()
