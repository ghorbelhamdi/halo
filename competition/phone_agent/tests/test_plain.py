"""The plain-request families and test: the plain-answer checks, the export of the new families, build_mix's rows per tool
list, the distillation client and the plain-request test (against tools/fake_server.py's kind of stand-in)."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from phone_sim import plaincheck as PC  # noqa: E402


class Checks(unittest.TestCase):
    def test_values_golds_language_claims(self):
        self.assertEqual(PC.check("17 times 23 is 391.", {"cat": "sums", "value": 391, "exact": True}), [])
        self.assertTrue(PC.check("17 times 23 is 390.", {"cat": "sums", "value": 391, "exact": True}))
        self.assertEqual(PC.check("That is about 6.21 miles.", {"cat": "sums", "value": 6.21371}), [])
        self.assertEqual(PC.check("It was Jane Austen.", {"cat": "knowledge", "gold": "Jane Austen"}), [])
        self.assertTrue(PC.check("It was Charlotte Bronte.", {"cat": "knowledge", "gold": "Jane Austen"}))
        self.assertEqual(PC.check("La capitale est Canberra, pas Sydney comme on le pense.",
                                  {"cat": "knowledge", "lang": "fr", "gold": "Canberra"}), [])
        self.assertIn("language fr, not en", PC.check("La capitale est Canberra, pas Sydney comme on le pense.",
                                                      {"cat": "knowledge", "gold": "Canberra"}))
        self.assertIn("claims to have used the phone", PC.check("I opened your settings and it is on.", {}))
        for t in ("I can't directly answer that as I don't have general knowledge.",
                  "Here is one, though I don't have a tool to generate poems.",
                  "I can only perform actions on your phone using the tools I have."):
            self.assertIn("refuses", PC.check(t, {"cat": "knowledge"}))
        self.assertIn("over 300 characters", PC.check("word " * 70, {"cat": "knowledge"}))
        self.assertEqual(PC.check("word " * 70, {"cat": "writing"}), [])
        self.assertTrue(PC.check("I can tell jokes.", {"kind": "abilities"}))
        self.assertEqual(PC.check("I can open apps for you, send messages and set alarms.", {"kind": "abilities"}), [])
        self.assertEqual(PC.numbers("1,234.5 / 12,5 / 3 000"), [1234.5, 12.5, 3000.0])


class Export(unittest.TestCase):
    def test_families_and_rows_per_tool_list(self):
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.check_output([sys.executable, os.path.join(HERE, "export.py")] + list(a),
                                                     cwd=HERE)
            run("--suite", "web", "--seed", "1400000", "--n", "8", "--family", "F3", "--refused_more", "1",
                "--out", d + "/w")
            run("--variant", "background", "--seed", "1200000", "--n", "6", "--first_read", "1", "--out", d + "/b")
            rows = [json.loads(l) for l in open(d + "/w/episodes.jsonl")]
            self.assertEqual(len(rows), 8)
            off = [r for r in rows if not r["browser_on"]]
            on = [r for r in rows if r["browser_on"]]
            self.assertTrue(off and on)
            for r in off:   # every one of them starts with the refused more_tools (share 1)
                self.assertEqual(r["prompt"][2]["tool_calls"][0]["function"]["name"], "phone_more_tools")
                self.assertTrue(r["prompt"][3]["content"].startswith("The background browser is off"))
            for r in on:
                self.assertIn("browser: the background browser", r["tools"][-1]["function"]["description"])
                self.assertTrue(r["tool_lists"])
            for r in (json.loads(l) for l in open(d + "/b/episodes.jsonl")):
                self.assertEqual(r["prompt"][2]["tool_calls"][0]["function"]["name"], "phone_read_screen")
                self.assertIn("This is the user's real screen, read only", r["prompt"][3]["content"])
            subprocess.check_output([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", d + "/m",
                                     "--source", "F3=" + d + "/w/episodes.jsonl"], cwd=HERE)
            mix = [json.loads(l) for l in open(d + "/m/train.jsonl")]
            self.assertEqual(len(mix), len(rows) + len(on))
            for r in mix:
                tools = json.loads(r["tools"])
                names = set(t["function"]["name"] for t in tools)
                for m in r["prompt"]:    # every call in a row is to a tool of that row's list
                    for c in m.get("tool_calls") or []:
                        self.assertIn(c["function"]["name"], names, r["id"])
                self.assertEqual(r["prompt"][-1]["role"], "assistant")


class Server(BaseHTTPRequestHandler):
    """Answers every chat request in text, except a request whose last user message asks for 'tool'."""
    def do_GET(self):
        self._send({"data": [{"id": "stub"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last = [m for m in body["messages"] if m["role"] == "user"][-1]["content"]
        if "TOOL" in last:
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "x", "type": "function", "function": {
                "name": "phone_read_screen", "arguments": "{}"}}]}
        else:
            msg = {"role": "assistant", "content": "Canberra is the capital: 17 times 23 is 391."}
        self._send({"choices": [{"message": msg}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


class Distill(unittest.TestCase):
    def test_resumable_and_checked(self):
        srv = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d" % srv.server_address[1]
        from phone_sim import toolspec
        recs = [{"id": "a", "family": "F1", "turns": [{"user": "capital of Australia?", "spec": {"cat": "knowledge",
                                                                                               "gold": "Canberra"}}]},
                {"id": "b", "family": "F1", "turns": [{"user": "17 x 23", "spec": {"cat": "sums", "value": 391,
                                                                                 "exact": True}}]},
                {"id": "c", "family": "F1", "turns": [{"user": "TOOL please", "spec": {"cat": "smalltalk"}}]},
                {"id": "d", "family": "F2", "turns": [{"user": "hi", "spec": {"cat": "chat"}},
                                                      {"user": "and 17 x 24?", "spec": {"cat": "chat", "value": 408,
                                                                                        "exact": True}}]}]
        try:
            with tempfile.TemporaryDirectory() as d:
                with open(d + "/p.jsonl", "w") as f:
                    for r in recs:
                        f.write(json.dumps(dict(r, context=[], tools=toolspec.TOOLS)) + "\n")
                cmd = [sys.executable, os.path.join(HERE, "tools", "distill_answers.py"), "--prompts", d + "/p.jsonl",
                       "--out", d + "/o.jsonl", "--base_url", url, "--workers", "2"]
                subprocess.check_output(cmd + ["--limit", "2"], cwd=HERE)
                subprocess.check_output(cmd, cwd=HERE)
                out = dict((r["id"], r) for r in map(json.loads, open(d + "/o.jsonl")))
                self.assertEqual(len(out), 4)
                self.assertTrue(out["a"]["ok"] and out["b"]["ok"])
                self.assertFalse(out["c"]["ok"])
                self.assertEqual(out["d"]["failed_turn"], 1)        # the first turn kept, the second not the value
                self.assertEqual(len(out["d"]["answers"]), 1)
        finally:
            srv.shutdown()


class PlainTest(unittest.TestCase):
    def test_builtin_agents(self):
        path = os.path.join(HERE, "plain", "plain_test_v1.json")
        if not os.path.exists(path):
            self.skipTest("no test file")
        import plain_eval
        items = json.load(open(path))["items"]
        self.assertGreaterEqual(len(items), 280)
        sample = items[:60]
        res = [plain_eval.run_item(plain_eval.Builtin("oracle"), x) for x in sample]
        s = plain_eval.summarize(res)
        self.assertEqual((s["answer_accuracy"], s["over_trigger"], s["under_trigger"]), (1.0, 0.0, 0.0))
        self.assertEqual(s["first_tool_accuracy"], 1.0)
        s = plain_eval.summarize([plain_eval.run_item(plain_eval.Builtin("always_read"), x) for x in sample])
        self.assertEqual(s["over_trigger"], 1.0)
        s = plain_eval.summarize([plain_eval.run_item(plain_eval.Builtin("never_tool"), x) for x in sample])
        self.assertEqual(s["under_trigger"], 1.0)

    def test_reference_answers_do_not_cross_threads(self):
        path = os.path.join(HERE, "plain", "plain_test_v1.json")
        if not os.path.exists(path):
            self.skipTest("no test file")
        import concurrent.futures
        import plain_eval
        with open(path, encoding="utf-8") as f:
            items = [x for x in json.load(f)["items"] if x["cat"] in plain_eval.TEXT_CATS and x.get("ref")]
        agent = plain_eval.Builtin("oracle")
        self.assertFalse(hasattr(agent, "ref"))     # nothing per item lives on the shared agent
        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with concurrent.futures.ThreadPoolExecutor(16) as ex:
                res = list(ex.map(lambda x: plain_eval.run_text(agent, x), items))
        finally:
            sys.setswitchinterval(old)
        for x, r in zip(items, res):
            self.assertEqual(r["answer"], x["ref"][:1000], x["id"])

    def test_a_broken_first_call_is_an_attempted_call_everywhere(self):
        path = os.path.join(HERE, "plain", "plain_test_v1.json")
        if not os.path.exists(path):
            self.skipTest("no test file")
        import plain_eval

        class Broken:
            def act(self, ep):
                return ("text", '<tool_call>{"name": "phone_tap", ', True)
        with open(path, encoding="utf-8") as f:
            items = json.load(f)["items"]
        picks = [next(x for x in items if x["cat"] == "knowledge"),
                 next(x for x in items if x["cat"] == "current"),
                 next(x for x in items if x["cat"] == "mixed" and x["mode"] == "phone_then_plain"),
                 next(x for x in items if x["cat"] == "mixed" and x["mode"] != "phone_then_plain")]
        for x in picks:
            r = plain_eval.run_item(Broken(), x)
            self.assertEqual((r["first"], r["first_tool"], r["answer_ok"]), ("call", "(broken call)", False), x["id"])
            if r["needs_tool"]:
                self.assertFalse(r["first_ok"], x["id"])


class ExportBound(unittest.TestCase):
    def test_a_family_that_never_comes_stops_with_an_error(self):
        import export
        old = export.NO_MATCH_LIMIT
        export.NO_MATCH_LIMIT = 40
        try:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises(SystemExit) as cm:
                    export.main(["--suite", "phoneq", "--only_family", "msg_sned", "--n", "2", "--out", d])
                self.assertIn("no item of family msg_sned in 40 items", str(cm.exception.code))
                # a family that does come is exported as before
                export.main(["--suite", "phoneq", "--only_family", "notif_count", "--n", "2", "--out", d])
                with open(os.path.join(d, "episodes.jsonl"), encoding="utf-8") as f:
                    self.assertEqual(len(f.readlines()), 2)
        finally:
            export.NO_MATCH_LIMIT = old


if __name__ == "__main__":
    unittest.main()
