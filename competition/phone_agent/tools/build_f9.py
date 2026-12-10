#!/usr/bin/env python3
"""F9: general function calling, so that training on the phone doesn't cost the model its tool use elsewhere
(measured: BFCL simple 92.5% -> 81.0%, irrelevance 83.3% -> 62.1% after phone-mix-v2). Standard library only.

  python tools/build_f9.py prompts --glaive G.json --hermes H.json --bfcl DIR --out plain/f9_prompts.jsonl
  python tools/build_f9.py distill --prompts plain/f9_prompts.jsonl --out F9.jsonl --base_url URL --model NAME

prompts: requests with other people's functions, from two Apache-2.0 datasets:
  glaiveai/glaive-function-calling-v2 (the first user turn of a conversation that has functions): "call" when
      its first answer is a function call, "nocall" when it answers in text although functions are there and
      that text declines or asks for what's missing (a promise such as "Let me check" is left out)
  NousResearch/hermes-function-calling-v1, func-calling-singleturn.json: "call", one to four calls
  mismatched requests: a Glaive call request with another conversation's functions that share no word with it
      (as BFCL builds its irrelevance set): the right answer is text; kept only when the untrained model gives it
Kept apart from the test: no request near a BFCL v3 question (word 3-gram Jaccard >= 0.5 with any question of
simple, multiple, irrelevance, live_simple, live_multiple, live_irrelevance) and no function BFCL uses (by name).
Duplicates (the same request) are dropped. Chosen at random with seed 0: --call_glaive, --call_hermes, --nocall_decline, --nocall_ask.

distill: the untrained model answers each request the way BFCL asks (the functions as tools, no system prompt,
greedy, seed 0). Its answer is kept when it is right: a call case with the same calls (names, and every argument
the reference gives with an equal value, strings compared lower case without spaces and punctuation, an int
equal to a float; no argument the function doesn't have), a no-call case answered in text (no call, not empty,
at most 800 characters). Otherwise the dataset's own answer is the row's (answer_source says which). Rows are
written in the training file's shape: {"prompt": [user, assistant], "tools", "source": "F9", "id", ...}.
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def g3(s):
    w = words(s)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


# ------------------------------------------------------------------ the sources
NOCALL_OK = re.compile(r"\?|sorry|unable|can't|cannot|don't have|do not have|not able|outside|beyond|limited to", re.I)
DECLINE = re.compile(r"sorry|unable|can't|cannot|don't have|do not have|not able", re.I)
NOCALL_BAD = re.compile(r"\blet me\b|\bi'll\b|\bi will\b|one moment|just a moment", re.I)


def glaive_items(path):
    dec = json.JSONDecoder()
    out = []
    for i, r in enumerate(json.load(open(path))):
        sysm, chat = r.get("system", ""), r.get("chat", "")
        k = sysm.find("Use them if required -")
        if k < 0:
            continue
        body, fns = sysm[k + len("Use them if required -"):].strip(), []
        while body:
            try:
                o, n = dec.raw_decode(body)
            except ValueError:
                break
            fns.append(o)
            body = body[n:].strip()
        if not fns or not chat.startswith("USER:"):
            continue
        m = re.match(r"USER: (.*?)\n\n\nASSISTANT: (.*?)(?:<\|endoftext\|>|\n\n\n|$)", chat, re.S)
        if not m:
            continue
        user, ans = m.group(1).strip(), m.group(2).strip()
        if "<functioncall>" in ans:
            c = re.search(r'<functioncall>\s*\{"name":\s*"([^"]+)",\s*"arguments":\s*\'(.*)\'\s*\}', ans, re.S)
            if not c:
                continue
            try:
                args = json.loads(c.group(2))
            except ValueError:
                continue
            out.append({"id": "glaive:%d" % i, "kind": "call", "user": user, "functions": fns,
                        "ref": {"calls": [{"name": c.group(1), "arguments": args}]}})
        elif ans and NOCALL_OK.search(ans) and not NOCALL_BAD.search(ans):
            # (only a decline or a question for what's missing: "Let me calculate the route for you." is a promise
            # of a call the conversation makes next, not an answer without one)
            out.append({"id": "glaive:%d" % i, "kind": "nocall", "user": user, "functions": fns, "ref": {"text": ans}})
    return out


def hermes_items(path):
    out = []
    for r in json.load(open(path)):
        conv = r.get("conversations", [])
        if len(conv) < 3 or conv[1].get("from") != "human" or conv[2].get("from") != "gpt":
            continue
        # (the instructions name the tag first, "within <tools> </tools> XML tags": the list is the longest one)
        t = max(re.findall(r"<tools>\s*(.*?)\s*</tools>", conv[0].get("value", ""), re.S) or [""], key=len)
        try:
            tools = json.loads(t) if t else None
        except ValueError:
            tools = None
        if not tools:
            continue
        fns = [x.get("function", x) for x in tools]
        calls = []
        for c in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", conv[2]["value"], re.S):
            try:
                o = json.loads(c)
            except ValueError:
                o = None
            if not isinstance(o, dict) or "name" not in o:
                calls = None
                break
            calls.append({"name": o["name"], "arguments": o.get("arguments", {})})
        if not calls or len(calls) > 4:
            continue
        out.append({"id": "hermes:%s" % r.get("id"), "kind": "call", "user": conv[1]["value"].strip(),
                    "functions": fns, "ref": {"calls": calls}})
    return out


BFCL_SETS = ("simple", "multiple", "irrelevance", "live_simple", "live_multiple", "live_irrelevance")


def bfcl_guard(d):
    import bfcl_ast
    grams, names = [], set()
    for s in BFCL_SETS:
        for r in bfcl_ast.fetch(d, "BFCL_v3_%s.json" % s):
            q = r["question"]
            msgs = q[0] if q and isinstance(q[0], list) else q
            for m in msgs:
                if m.get("role") == "user":
                    grams.append(g3(m.get("content", "")))
            for f in r.get("function", []):
                names.add(f["name"].lower())
    idx = {}
    for i, g in enumerate(grams):
        for x in g:
            idx.setdefault(x, set()).add(i)
    return grams, idx, names


def prompts(a):
    items = glaive_items(a.glaive) + hermes_items(a.hermes)
    grams, idx, names = bfcl_guard(a.bfcl)
    seen, kept, dropped = set(), [], {"duplicate": 0, "near_bfcl": 0, "bfcl_function": 0, "too_long": 0}
    for it in items:
        key = " ".join(words(it["user"]))
        if not key or key in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(key)
        if len(it["user"]) > 1500 or len(json.dumps(it["functions"])) > 12000:
            dropped["too_long"] += 1
            continue
        if any(f.get("name", "").lower() in names for f in it["functions"]):
            dropped["bfcl_function"] += 1
            continue
        g = g3(it["user"])
        cand = set()
        for x in g:
            cand |= idx.get(x, set())
        if any(len(g & grams[i]) / float(len(g | grams[i])) >= 0.5 for i in cand if g):
            dropped["near_bfcl"] += 1
            continue
        kept.append(it)
    rnd = random.Random(0)
    pick = []
    for src, kind, n in (("glaive", "call", a.call_glaive), ("hermes", "call", a.call_hermes),
                         ("glaive", "decline", a.nocall_decline), ("glaive", "ask", a.nocall_ask)):
        pool = [x for x in kept if x["id"].startswith(src + ":") and (x["kind"] == kind if kind == "call" else
                x["kind"] == "nocall" and bool(DECLINE.search(x["ref"]["text"])) == (kind == "decline"))]
        print("pool %s %s: %d" % (src, kind, len(pool)))
        rnd.shuffle(pool)
        pick += pool[:n]
    # mismatched: a call request of Glaive's not used above, with the functions of another conversation that share
    # no word with it (names and descriptions, beyond short words): no function fits, the answer is text. No
    # reference answer: only the untrained model's own text answer is kept (distill drops the rest)
    used = {x["id"] for x in pick}
    calls = [x for x in kept if x["id"].startswith("glaive:") and x["kind"] == "call" and x["id"] not in used]
    rnd.shuffle(calls)
    donors = calls[len(calls) // 2:]
    n_mis = 0
    for x in calls[:len(calls) // 2]:
        if n_mis >= a.mismatch:
            break
        uw = {w for w in words(x["user"]) if len(w) > 3}
        for _ in range(20):
            d = rnd.choice(donors)
            fw = {w for f in d["functions"] for w in words(f.get("name", "").replace("_", " ") + " " + f.get("description", ""))
                  if len(w) > 3}
            if not (uw & fw):
                pick.append({"id": x["id"] + "+" + d["id"].split(":")[1], "kind": "nocall", "mismatch": True,
                             "user": x["user"], "functions": d["functions"], "ref": {"text": None}})
                n_mis += 1
                break
    with open(a.out, "w") as f:
        for x in pick:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"read": len(items), "kept": len(kept), "dropped": dropped, "written": len(pick),
                      "by_kind": {k: sum(1 for x in pick if x["kind"] == k) for k in ("call", "nocall")}}))


# ------------------------------------------------------------------ the answers
def tools_of(fns):
    import bfcl_ast
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                               "parameters": bfcl_ast.schema(f.get("parameters") or {"type": "object", "properties": {}})}}
            for f in fns]


def same_call(c, r, fns):
    import bfcl_ast
    if c["name"] != r["name"] or not isinstance(c["arguments"], dict):
        return False
    fn = next((f for f in fns if f["name"] == r["name"]), {})
    props = (fn.get("parameters") or {}).get("properties", {}) or {}
    if any(k not in props for k in c["arguments"]):
        return False
    return all(k in c["arguments"] and bfcl_ast.same(c["arguments"][k], v) for k, v in r["arguments"].items())


MARKERS = re.compile(r"<tool_call>|<\|tool_call|<functioncall>|\bcall:[a-z_]+\{", re.I)


def judge(it, msg):
    calls = []
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
        except ValueError:
            args = None
        calls.append({"name": c["function"]["name"], "arguments": args})
    text = (msg.get("content") or "").strip()
    if it["kind"] == "nocall":
        return (not calls and text and len(text) <= 800 and not MARKERS.search(text)), calls, text
    ref = list(it["ref"]["calls"])
    if len(calls) != len(ref):
        return False, calls, text
    for c in calls:
        hit = next((r for r in ref if same_call(c, r, it["functions"])), None)
        if hit is None:
            return False, calls, text
        ref.remove(hit)
    return True, calls, text


def row(it, calls, text, source):
    user = {"role": "user", "content": it["user"]}
    if it["kind"] == "nocall":
        asst = {"role": "assistant", "content": text}
    else:
        asst = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_%d" % (i + 1), "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
            for i, c in enumerate(calls)]}
    return {"prompt": [user, asst], "tools": tools_of(it["functions"]), "source": "F9", "id": it["id"],
            "kind": it["kind"], "answer_source": source}


def distill(a):
    items = [json.loads(l) for l in open(a.prompts) if l.strip()]
    lock, stats = threading.Lock(), {"base": 0, "reference": 0, "error": 0}
    out = open(a.out, "w")

    def one(it):
        body = {"model": a.model, "messages": [{"role": "user", "content": it["user"]}], "tools": tools_of(it["functions"]),
                "temperature": 0, "seed": 0, "max_tokens": 800}
        try:
            req = urllib.request.Request(a.base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                msg = json.load(r)["choices"][0]["message"]
            ok, calls, text = judge(it, msg)
        except Exception:
            ok, calls, text = False, [], ""
            with lock:
                stats["error"] += 1
        if ok:
            rw = row(it, calls, text, "base")
        else:
            ref = it["ref"]
            if it.get("mismatch"):  # (no reference answer: dropped)
                with lock:
                    stats["dropped_mismatch"] = stats.get("dropped_mismatch", 0) + 1
                return
            rw = row(it, ref.get("calls", []), ref.get("text", ""), "reference:" + it["id"].split(":")[0])
        if ok and it.get("mismatch"):
            rw["kind"] = "mismatch"
        with lock:
            stats["base" if ok else "reference"] += 1
            out.write(json.dumps(rw, ensure_ascii=False) + "\n")

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    out.close()
    by = {}
    for l in open(a.out):
        r = json.loads(l)
        k = r["kind"] + ":" + r["answer_source"].split(":")[0]
        by[k] = by.get(k, 0) + 1
    print("F9 SUMMARY " + json.dumps({"rows": len(items), **stats, "by": by}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--glaive", required=True)
    p.add_argument("--hermes", required=True)
    p.add_argument("--bfcl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--call_glaive", type=int, default=1200)
    p.add_argument("--call_hermes", type=int, default=600)
    p.add_argument("--nocall_decline", type=int, default=600, help="no-call rows that decline (no function fits)")
    p.add_argument("--nocall_ask", type=int, default=600, help="no-call rows that ask for a missing value")
    p.add_argument("--mismatch", type=int, default=700, help="requests given functions that don't fit (kept only "
                   "when the untrained model answers them in text)")
    d = sub.add_parser("distill")
    d.add_argument("--prompts", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--base_url", default="http://localhost:8000")
    d.add_argument("--model", default="base")
    d.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    prompts(a) if a.cmd == "prompts" else distill(a)


if __name__ == "__main__":
    main()
