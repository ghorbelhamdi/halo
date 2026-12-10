#!/usr/bin/env python3
"""General function calling on BFCL v3 (gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0), against
an OpenAI-compatible server (vLLM with tool calls on), standard library only.

  python tools/bfcl_ast.py --base_url http://localhost:8000 --model NAME --dir /tmp/bfcl [--limit N] [--out FILE]

simple (400) and multiple (200): one call expected, scored with a simplified version of BFCL's AST check: the
function's name; every required parameter present; no parameter BFCL doesn't list; each value among the
accepted ones (strings compared lower case without spaces and ,./-_*^ as BFCL does, an int accepted for a float,
lists and dicts compared item by item; a parameter whose accepted values include "" may be left out).
irrelevance (240): no call expected (the functions don't fit the question).
The model sees BFCL's functions only, no system prompt of ours, greedy, seed 0. Not the official harness:
the numbers compare models with each other here, not with BFCL's leaderboard.
"""
import argparse
import concurrent.futures
import json
import os
import re
import urllib.request

URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
SETS = ("simple", "multiple", "irrelevance")


def fetch(d, name):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(URL + name, p)
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def schema(p):
    if isinstance(p, dict):
        return {k: ({"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(v, v)
                    if k == "type" and isinstance(v, str) else schema(v)) for k, v in p.items()}
    if isinstance(p, list):
        return [schema(x) for x in p]
    return p


def safe(name):
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def ask(base, model, msgs, tools):
    body = {"model": model, "messages": msgs, "tools": tools, "temperature": 0, "seed": 0, "max_tokens": 1024}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        m = json.load(r)["choices"][0]["message"]
    calls = []
    for c in m.get("tool_calls") or []:
        try:
            args = json.loads(c["function"]["arguments"] or "{}")
        except Exception:
            args = None
        calls.append((c["function"]["name"], args))
    return calls


def s_norm(v):
    return re.sub(r"[ ,./\-_*^]", "", v.lower())


def same(v, ok):
    if isinstance(ok, bool) or isinstance(v, bool):
        return v is ok if isinstance(ok, bool) else False
    if isinstance(ok, (int, float)):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == float(ok)
    if isinstance(ok, str):
        return isinstance(v, str) and s_norm(v) == s_norm(ok)
    if isinstance(ok, list):
        return isinstance(v, list) and len(v) == len(ok) and all(any(same(a, b) for b in (o if isinstance(o, list) else [o]))
                                                                  for a, o in zip(v, ok))
    if isinstance(ok, dict):
        if not isinstance(v, dict):
            return False
        for k, accepted in ok.items():
            if k not in v:
                if "" not in accepted:
                    return False
                continue
            if not any(same(v[k], a) for a in accepted if a != ""):
                return False
        return all(k in ok for k in v)
    return v == ok


def check(call, fn_list, truth):
    name, args = call
    if args is None:
        return False
    fname, accepted = next(iter(truth.items()))
    if name != safe(fname):
        return False
    fn = next((f for f in fn_list if f["name"] == fname), None)
    required = (fn or {}).get("parameters", {}).get("required", [])
    for r in required:
        if r not in args:
            return False
    for k, v in args.items():
        if k not in accepted:
            return False
        if not any(same(v, a) for a in accepted[k] if a != "" or v == ""):
            return False
    for k, a in accepted.items():
        if k not in args and "" not in a and k in required:
            return False
    return True


def run(base, model, d, limit, workers):
    out = {}
    for s in SETS:
        rows = fetch(d, "BFCL_v3_%s.json" % s)
        truth = {} if s == "irrelevance" else {r["id"]: r["ground_truth"] for r in fetch(d, "possible_answer/BFCL_v3_%s.json" % s)}
        if limit:
            rows = rows[:limit]

        def one(row):
            q = row["question"]
            msgs = q[0] if q and isinstance(q[0], list) else q
            tools = [{"type": "function", "function": {"name": safe(f["name"]), "description": f.get("description", ""),
                                                        "parameters": schema(f.get("parameters", {"type": "object", "properties": {}}))}}
                     for f in row["function"]]
            try:
                calls = ask(base, model, msgs, tools)
            except Exception as e:
                return {"id": row["id"], "ok": False, "error": str(e)[:200]}
            if s == "irrelevance":
                return {"id": row["id"], "ok": not calls}
            ok = len(calls) == 1 and check(calls[0], row["function"], truth[row["id"]][0])
            return {"id": row["id"], "ok": ok, "calls": [[c[0], c[1]] for c in calls]}
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(one, rows))
        out[s] = {"n": len(res), "accuracy": round(sum(r["ok"] for r in res) / float(len(res)), 4),
                  "errors": sum(1 for r in res if "error" in r), "items": res}
        print(json.dumps({"set": s, "n": out[s]["n"], "accuracy": out[s]["accuracy"], "errors": out[s]["errors"]}), flush=True)
        for r in [r for r in res if not r["ok"]][:12]:  # (a few misses, to read)
            print("MISS %s %s" % (r["id"], json.dumps(r.get("calls", r.get("error")))[:300]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", default="/tmp/bfcl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = run(a.base_url, a.model, a.dir, a.limit, a.workers)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f)
    print("BFCL SUMMARY " + json.dumps({k: v["accuracy"] for k, v in rep.items()}))


if __name__ == "__main__":
    main()
