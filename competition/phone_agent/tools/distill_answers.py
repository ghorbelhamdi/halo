#!/usr/bin/env python3
"""The untrained model's own answers to the plain prompts (F1, F2, the plain turns of F5).

  python tools/distill_answers.py --prompts plain/distill_prompts.jsonl --out OUT/distilled.jsonl \
      [--base_url http://localhost:8000] [--model NAME] [--workers 16] [--limit N] [--max_tokens 400]

Each prompt is sent the way Buddy's lite mode sends a chat: our system prompt, the tool list in force at that
point, the conversation so far (for F5 the phone task before it) and the user's message; greedy, seed 0, with
HALO_EVAL_EXTRA_BODY (a JSON object) merged into every request. An answer is kept only if it is text without a
tool call (structured, or hermes or Gemma 4 markers in the text) and passes the code checks of
phone_sim/plaincheck.py (the value of a sum, the gold answer, 300 characters outside writing, the language, no
claim of having used the phone, Buddy's abilities for "what can you do?"). In a chat of several turns the next
turn is asked with the kept answers so far; a chat stops at its first failed turn.

The intended endpoint is the untrained google/gemma-4-E2B-it-qat-q4_0-unquantized served by vLLM (see the
command in train/README.md). The output is one JSON line per prompt: {"id", "ok", "answers" (the kept answers),
"failed_turn", "why", "raw" (the failed answer, cut to 600 characters), "model", "usage"}. A run can be stopped
and started again: prompts already in the output file are skipped. Standard library only.
"""
import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_sim import agents, plaincheck  # noqa: E402
from phone_sim.toolspec import SYSTEM_PROMPT  # noqa: E402


class _Task:
    seed = 0


class Chat:
    """What OpenAIAgent needs of an episode: the messages so far and the tool list."""
    task = _Task()

    def __init__(self, messages, tools):
        self.messages, self._tools = messages, tools

    def tools(self):
        return self._tools


def answer(agent, messages, tools):
    """("text", text) or ("call", name)."""
    step = agent.act(Chat(messages, tools))
    if step[0] == "call":
        return "call", step[1]
    if step[2]:          # tool-call markers that did not parse
        return "call", "(a broken tool call)"
    return "text", step[1]


def distill(agent, rec):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + list(rec.get("context") or [])
    kept = []
    for k, turn in enumerate(rec["turns"]):
        msgs.append({"role": "user", "content": turn["user"]})
        kind, text = answer(agent, msgs, rec["tools"])
        if kind == "call":
            return {"id": rec["id"], "ok": False, "answers": kept, "failed_turn": k, "why": ["tool call: " + text],
                    "raw": ""}
        why = plaincheck.check(text, turn["spec"])
        if why:
            return {"id": rec["id"], "ok": False, "answers": kept, "failed_turn": k, "why": why, "raw": text[:600]}
        kept.append(text)
        msgs.append({"role": "assistant", "content": text})
    return {"id": rec["id"], "ok": True, "answers": kept, "failed_turn": None, "why": [], "raw": ""}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    ap.add_argument("--model", default=os.environ.get("MODEL", ""))
    ap.add_argument("--api_key_env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="at most this many prompts (0: all)")
    ap.add_argument("--only", default="", help="comma-separated families (F1,F2,F5,F5thanks) to run")
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args(argv)
    extra = json.loads(os.environ.get("HALO_EVAL_EXTRA_BODY") or "{}")
    root = agents.api_root(a.base_url)
    key = os.environ.get(a.api_key_env, "")
    model = a.model or agents.list_models(root, key)[0]
    agent = agents.OpenAIAgent(model, root, key, max_tokens=a.max_tokens, extra_body=extra, timeout=a.timeout)
    with open(a.prompts, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.only:
        fam = set(a.only.split(","))
        recs = [r for r in recs if r["family"] in fam]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            for l in f:
                try:
                    done.add(json.loads(l)["id"])
                except (ValueError, KeyError):
                    pass
    todo = [r for r in recs if r["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    print("model %s at %s: %d prompts, %d already done, %d to do" % (model, root, len(recs), len(done), len(todo)),
          flush=True)
    lock = threading.Lock()
    t0, n, ok = time.time(), 0, 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf-8") as out, concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(distill, agent, r): r for r in todo}
        try:
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                res["model"] = model
                with lock:
                    out.write(json.dumps(res, ensure_ascii=False) + "\n")
                    out.flush()
                    n += 1
                    ok += res["ok"]
                    if n % 50 == 0 or n == len(todo):
                        print("%d/%d done, %d kept (%.0f%%), %.1f s per prompt" % (
                            n, len(todo), ok, 100.0 * ok / n, (time.time() - t0) / n), flush=True)
        except agents.ServerError as e:
            for f in futs:
                f.cancel()
            sys.exit("SERVER: %s (the prompts written so far are kept; run again to go on)" % e)
    st = agent.stats
    print(json.dumps({"done": n, "kept": ok, "requests": st["requests"], "prompt_tokens": st["prompt_tokens"],
                      "completion_tokens": st["completion_tokens"]}))


if __name__ == "__main__":
    main()
