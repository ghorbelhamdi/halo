#!/usr/bin/env python3
"""A tiny OpenAI-compatible server (standard library only) that answers every chat request with the
oracle's next step, so the whole endpoint path of eval.py can be tested offline.

  python tools/fake_server.py --port 8011 --split eval --format tool_calls
  VLLM_SERVER_URL=http://127.0.0.1:8011 python eval.py --seeds 0 1 --n 20

It serves GET /v1/models and POST /v1/chat/completions on 127.0.0.1. It finds the item from the request
alone: the request's `seed` (eval.py sends the item seed there), the first user message (the goal), and,
when several items of that seed have the same goal (twins, slot-free questions), by replaying the
request's tool calls on each candidate and keeping the one whose tool results equal the request's.
--format chooses how a call is written: structured `tool_calls`, or text in the hermes or Gemma 4 format.
On start it prints "PORT <n>" on one line (useful with --port 0).
"""
import argparse
import http.server
import json
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_sim import agents, generate, oracle  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402

FORMATS = ("tool_calls", "hermes", "gemma")


class Finder:
    """Goal -> item indices of a (split, seed), built by scanning indices 0..max_index-1 once."""

    def __init__(self, split, max_index):
        self.split, self.max_index = split, max_index
        self.lock = threading.Lock()
        self.by_seed = {}

    def candidates(self, seed, goal):
        with self.lock:
            if seed not in self.by_seed:
                goals = {}
                for i in range(self.max_index):
                    goals.setdefault(generate.build(self.split, seed, i)[0].goal, []).append(i)
                self.by_seed[seed] = goals
            return list(self.by_seed[seed].get(goal, []))


def replay(split, seed, index, messages):
    """The episode after the request's history, or None when the history does not fit this item."""
    ep = Episode(split, seed, index, budget=10 ** 6)
    if messages[:2] != ep.messages[:2]:
        return None
    i = 2
    while i < len(messages):
        m = messages[i]
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            return None
        fn = m["tool_calls"][0]["function"]
        args = fn.get("arguments") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        if ep.done:
            return None
        out = ep.call(fn["name"], args)
        if i + 1 >= len(messages) or messages[i + 1].get("role") != "tool" or messages[i + 1].get("content") != out:
            return None
        i += 2
    return ep


def answer(step, fmt, n):
    """The chat-completions response for the oracle's step."""
    if step[0] == "text":
        msg, finish = {"role": "assistant", "content": step[1]}, "stop"
    elif fmt == "tool_calls":
        msg = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_%d" % n, "type": "function",
            "function": {"name": step[1], "arguments": json.dumps(step[2], ensure_ascii=False)}}]}
        finish = "tool_calls"
    elif fmt == "hermes":
        msg = {"role": "assistant", "content": "<tool_call>\n%s\n</tool_call>" % json.dumps(
            {"name": step[1], "arguments": step[2]}, ensure_ascii=False)}
        finish = "stop"
    else:
        msg = {"role": "assistant", "content": agents.format_gemma(step[1], step[2])}
        finish = "stop"
    return {"id": "fake-%d" % n, "object": "chat.completion", "model": None,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}


def make_handler(opts, finder):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):   # quiet
            pass

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": opts.model, "object": "model",
                                                                    "owned_by": "fake"}]})
            return self._send(404, {"error": {"message": "not found: %s" % self.path}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": {"message": "not found: %s" % self.path}})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8"))
                seed, msgs = req.get("seed"), req.get("messages") or []
                if not isinstance(seed, int) or len(msgs) < 2:
                    return self._send(400, {"error": {"message": "need an integer seed and the messages"}})
                for i in finder.candidates(seed, msgs[1].get("content")):
                    ep = replay(opts.split, seed, i, msgs)
                    if ep is not None and not ep.done:
                        step = oracle.expert_call(ep.task, ep.dev)
                        out = answer(step, opts.format, len(msgs))
                        out["model"] = req.get("model")
                        return self._send(200, out)
                return self._send(400, {"error": {"message": "no item of seed %d fits this conversation" % seed}})
            except Exception as e:   # a test server: report, don't die
                return self._send(500, {"error": {"message": "%s: %s" % (type(e).__name__, e)}})
    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--split", default="eval", choices=("eval", "dev", "train"))
    ap.add_argument("--format", default="tool_calls", choices=FORMATS)
    ap.add_argument("--model", default="fake-oracle")
    ap.add_argument("--max_index", type=int, default=300, help="items per seed searched for the goal")
    opts = ap.parse_args(argv)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", opts.port), make_handler(opts, Finder(opts.split, opts.max_index)))
    srv.daemon_threads = True
    sys.stdout.write("PORT %d\n" % srv.server_address[1])
    sys.stdout.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
