"""The endpoint path of eval.py: the Gemma 4 and hermes text parsers, the OpenAI-compatible client, and
eval.py run end to end against tools/fake_server.py (a local stdlib server answering with the oracle)."""
import json
import os
import socket
import subprocess
import sys
import unittest

from phone_sim import agents, generate
from phone_sim.episode import Episode
from phone_sim.toolspec import TOOLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = '<|"|>'
N = 13   # odd, so the last item (index 12) can be a twinned one


def pick_seeds():
    """Eval seeds whose first N items hold a twin pair and two items with the same goal (the fake server's
    hard cases), and one whose last item is twinned (so eval.py runs the extra twin)."""
    dup = twin = last = None
    for s in range(60):
        ts = [generate.build("eval", s, i)[0] for i in range(N)]
        goals = [t.goal for t in ts]
        if dup is None and len(set(goals)) < len(goals):
            dup = s
        if twin is None and any(t.twin_of is not None for t in ts):
            twin = s
        if last is None and ts[-1].family in generate.TWINNED:
            last = s
        if None not in (dup, twin, last):
            break
    return sorted(set(x for x in (dup, twin, last) if x is not None))


class FakeServer:
    def __init__(self, fmt):
        self.p = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "fake_server.py"), "--port", "0",
                                   "--format", fmt, "--max_index", str(N + 1)], stdout=subprocess.PIPE, text=True)
        self.port = int(self.p.stdout.readline().split()[1])

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.p.kill()
        self.p.wait()
        self.p.stdout.close()


def run_eval(args, env_extra=None):
    env = dict(os.environ)
    for k in ("MODEL", "SEED", "VLLM_SERVER_URL", "VLLM_API_KEY", "HALO_EVAL_EXTRA_BODY"):
        env.pop(k, None)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, os.path.join(ROOT, "eval.py")] + args, capture_output=True, text=True,
                          env=env, timeout=600)


def lines(r):
    out = []
    for l in r.stdout.strip().split("\n"):
        m = json.loads(l)
        for k in ("seconds", "model", "agent"):
            m.pop(k)
        out.append(m)
    return out


class GemmaParserTest(unittest.TestCase):
    def test_values(self):
        c = ("<|tool_call>call:phone_ask{highlight:[{element:3},{x:0.5,y:-2}],options:[%sAna, Silva%s,%sB: {x} [y]%s],"
             "question:%sWhich one? \"Say\" it%s}<tool_call|>" % (Q, Q, Q, Q, Q, Q))
        calls, had = agents.parse_gemma(c)
        self.assertTrue(had)
        self.assertEqual(calls, [("phone_ask", {"highlight": [{"element": 3}, {"x": 0.5, "y": -2}],
                                                "options": ["Ana, Silva", "B: {x} [y]"],
                                                "question": 'Which one? "Say" it'})])
        self.assertIsInstance(calls[0][1]["highlight"][0]["element"], int)
        calls, _ = agents.parse_gemma("<|tool_call>call:phone_type_text{element:12,submit:true,text:%sline one\n"
                                      "line two%s}<tool_call|>" % (Q, Q))
        self.assertEqual(calls, [("phone_type_text", {"element": 12, "submit": True, "text": "line one\nline two"})])
        calls, _ = agents.parse_gemma("<|tool_call>call:phone_read_screen{}<tool_call|>")
        self.assertEqual(calls, [("phone_read_screen", {})])
        calls, _ = agents.parse_gemma("<|tool_call>call:x{a:null,b:false,%sc%s:1e3}<tool_call|>" % (Q, Q))
        self.assertEqual(calls, [("x", {"a": None, "b": False, "c": 1000.0})])

    def test_several_calls_thoughts_and_broken_ones(self):
        c = ("<|channel>thought\nI should read first.<channel|>"
             "<|tool_call>call:phone_read_screen{}<tool_call|><|tool_call>call:phone_tap{element:4}<tool_call|>")
        calls, had = agents.parse_gemma(agents.strip_thinking(c))
        self.assertEqual(calls, [("phone_read_screen", {}), ("phone_tap", {"element": 4})])
        calls, had = agents.parse_gemma("<|tool_call>call:phone_tap{element:4")   # cut off
        self.assertEqual((calls, had), ([], True))
        calls, had = agents.parse_gemma("<|tool_call>call:phone_type_text{text:%sunterminated}<tool_call|>" % Q)
        self.assertEqual((calls, had), ([], True))
        calls, had = agents.parse_gemma("<|tool_call>call:phone_tap{element:4}")   # stopped at the call's end
        self.assertEqual(calls, [("phone_tap", {"element": 4})])
        self.assertEqual(agents.parse_gemma("All done, the note is saved."), ([], False))

    def test_round_trip_of_every_oracle_call(self):
        for split, seed in (("eval", 0), ("train", 1000000)):
            for i in range(25):
                ep = Episode(split, seed, i, budget=10 ** 6)
                from phone_sim import oracle
                while not ep.done:
                    step = oracle.expert_call(ep.task, ep.dev)
                    if step[0] == "text":
                        ep.text(step[1])
                        break
                    calls, _ = agents.parse_gemma(agents.format_gemma(step[1], step[2]))
                    self.assertEqual(calls, [(step[1], step[2])])
                    ep.call(step[1], step[2])

    def test_strip_thinking(self):
        self.assertEqual(agents.strip_thinking("<think>hmm</think>\nThe battery is at 40%."), "The battery is at 40%.")
        self.assertEqual(agents.strip_thinking("reasoning cut off</think>Done."), "Done.")
        self.assertEqual(agents.strip_thinking("<|channel>thought\nx<channel|>Sent."), "Sent.")


class ClientTest(unittest.TestCase):
    def test_api_root(self):
        for u in ("http://h:8000", "http://h:8000/", "http://h:8000/v1", "http://h:8000/v1/", "h:8000"):
            self.assertEqual(agents.api_root(u), "http://h:8000/v1")

    def test_request_fields(self):
        seen = []

        def transport(url, headers, payload):
            seen.append((url, headers, payload))
            if len(seen) == 1:
                return {"choices": [{"message": {"role": "assistant", "content":
                                                 "<|tool_call>call:phone_device_status{}<tool_call|>"}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "<think>x</think>It is at 50%."}}]}
        agent = agents.OpenAIAgent("m", "http://h:1", api_key="k", transport=transport, max_tokens=99,
                                   extra_body={"top_k": 1, "chat_template_kwargs": {"enable_thinking": False}})
        ep = agents.run(agent, Episode("eval", 3, 5, budget=10))
        url, headers, p = seen[0]
        self.assertEqual(url, "http://h:1/v1/chat/completions")
        self.assertEqual(headers, {"Authorization": "Bearer k"})
        self.assertEqual((p["model"], p["temperature"], p["max_tokens"], p["seed"], p["top_k"]), ("m", 0, 99, 3, 1))
        self.assertEqual(p["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(p["tools"], TOOLS)
        self.assertEqual(ep.records[0]["name"], "phone_device_status")
        self.assertEqual(ep.final, "It is at 50%.")


    def test_an_answer_cut_off_on_the_way_is_a_server_error(self):
        import threading
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        self.addCleanup(srv.close)

        def serve():
            for _ in range(2):      # the first try and one retry
                try:
                    c, _ = srv.accept()
                except OSError:
                    return
                c.recv(65536)
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"cho")
                c.close()
        t = threading.Thread(target=serve, daemon=True)
        t.start()
        url = "http://127.0.0.1:%d/v1/chat/completions" % srv.getsockname()[1]
        with self.assertRaises(agents.ServerError) as c:
            agents.http_transport(url, {}, {"x": 1}, timeout=5, retries=1)
        self.assertIn("cannot reach", str(c.exception))
        t.join(5)

    def test_any_other_transport_failure_is_a_server_error(self):
        def transport(url, headers, payload):
            raise RuntimeError("socket closed")
        agent = agents.OpenAIAgent("m", "http://h:1", transport=transport)
        with self.assertRaises(agents.ServerError) as c:
            agent.act(Episode("eval", 3, 5, budget=10))
        self.assertIn("RuntimeError: socket closed", str(c.exception))


class EndpointEvalTest(unittest.TestCase):
    def test_eval_against_the_fake_server_equals_the_oracle(self):
        seeds = [str(s) for s in pick_seeds()]
        self.assertGreaterEqual(len(seeds), 2)
        ref = run_eval(["--model", "oracle", "--seeds"] + seeds + ["--n", str(N), "--workers", "1"])
        self.assertEqual(ref.returncode, 0, ref.stderr)
        want = lines(ref)
        self.assertTrue(all(m["task_success"] == 1.0 for m in want))
        for fmt, url_tail, workers in (("tool_calls", "", "16"), ("hermes", "/v1", "4"), ("gemma", "/v1/", "1")):
            with FakeServer(fmt) as srv:
                r = run_eval(["--seeds"] + seeds + ["--n", str(N), "--workers", workers],
                             {"VLLM_SERVER_URL": "http://127.0.0.1:%d%s" % (srv.port, url_tail),
                              "HALO_EVAL_EXTRA_BODY": '{"top_p": 1.0}'})
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("fake-oracle", r.stderr)
                self.assertEqual(lines(r), want, fmt)
                self.assertEqual(json.loads(r.stdout.split("\n")[0])["model"], "fake-oracle")

    def test_workers_do_not_change_results(self):
        a = run_eval(["--model", "keyword", "--split", "dev", "--seeds", "500003", "--n", "30", "--workers", "1"])
        b = run_eval(["--model", "keyword", "--split", "dev", "--seeds", "500003", "--n", "30", "--workers", "16"])
        self.assertEqual(lines(a), lines(b))

    def test_unreachable_server_and_missing_endpoint(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()   # nothing listens there now
        r = run_eval(["--n", "2", "--timeout", "5"], {"VLLM_SERVER_URL": "http://127.0.0.1:%d" % port})
        self.assertEqual(r.returncode, 3)
        self.assertIn("does not answer", r.stderr)
        self.assertEqual(r.stdout, "")
        r = run_eval(["--n", "2"])
        self.assertEqual(r.returncode, 2)
        self.assertIn("VLLM_SERVER_URL", r.stderr)
        r = run_eval(["--n", "2"], {"VLLM_SERVER_URL": "http://127.0.0.1:%d" % port, "HALO_EVAL_EXTRA_BODY": "{x"})
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
