#!/usr/bin/env python3
"""F15 (v7): vague coding requests and unit conversions, answered in the chat. Standard library only.

Why: on the phone, v6 answered "Write a python Script" by opening a text-editor app and failing to type there
(F13's requests all named what the code should do; none was as bare as that), and the plain test's sums fell
from v5 to v6 (70%), the misses being unit conversions.

  python tools/build_f15.py prompts --out plain/f15_prompts.jsonl [--vague 300] [--conv 900]
  python tools/build_f15.py distill --prompts plain/f15_prompts.jsonl --out F15.jsonl --base_url URL --model NAME

prompts:
  vague  bare requests for code ("write a python script", "code something for me"), written by the open models of
         F13 through tools/gen_content.py's `chat` (Nebius; logged in llm_logs/f15-gen.jsonl). Dropped
         when near one of tools/code_check.json's 20 or near an F13 request (word 3-gram Jaccard >= 0.5).
  conv   unit conversions, percentages and tips: the training wordings of tools/gen_plain.py (written by open
         models), new numbers drawn by code (seed 15015) and the value worked out by code. No wording near the plain
         test's prompts or the 30 chat questions.
distill: the untrained model answers each request the way Buddy's lite mode sends it (as F13: our system prompt,
the 13 tools, greedy, seed 0). Kept only when it is text and, for a vague request, holds code (F13's checks); for a
conversion, when phone_sim/plaincheck.py finds the right value (the plain test's check). No answer is written by
anyone else: a failed request gives no row. Rows: F13's shape, family F15.
answer_vague: the untrained model refuses bare coding requests in Buddy's setup (6 of 200 kept, and those said "I
can't write a file to your device"), so their answers come from open models instead (gpt-oss-120b and
Qwen3-30B-A3B, logged): a short working example in the language asked (or Python), then one line asking what it
should do. Kept when it holds a fenced code block, says nothing of being unable or of the phone, and is at most
1,500 characters.

  python tools/build_f15.py answer_vague --prompts plain/f15_prompts.jsonl --out F15v.jsonl

The F15 family file that export_v7.sh's build_mix line reads (out/v7/F15.jsonl) is distill's conversion rows
followed by answer_vague's rows. distill's own vague rows (answer_source "base") are left out:

  grep -v '"cat": "code:vague"' F15.jsonl > out/v7/F15.jsonl && cat F15v.jsonl >> out/v7/F15.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import random
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import build_f13 as F13  # noqa: E402

VAGUE = ("bare requests for code that say NOTHING about what the code should do, 2 to 7 words, the way people "
         "type them: write a python script, make me some code, write a program, code something for me, write me "
         "a bash script, give me some javascript, can you code, write a Script in java. Some name a language, "
         "some don't. Never a task, never what the code should do")
BARE = __import__("re").compile(r"\b(that|which|to (?!me\b)|for (?!me\b)|from|with|into|using|how|list|read|"
                                r"parse|convert|sort|fetch|print|backup|rename|count|find|calculat\w*|undo)\b", 2)
CONV_OPS = ("km_mi", "mi_km", "c_f", "f_c", "kg_lb", "lb_kg", "cm_in", "ft_m", "h_min", "min_s", "l_ml", "pct", "tip")


def prompts(a):
    import gen_content as G
    import gen_plain as GP
    G.LOG = os.path.join(HERE, "llm_logs", "f15-gen.jsonl")
    G.BUDGET_USD, G.STOP_AT_USD, G._spent = 1.0, 0.9, None
    have = [json.loads(l) for l in open(a.out)] if os.path.exists(a.out) else []
    out = open(a.out, "a")
    # ---- vague coding requests
    test = [F13.g3(q) for q in json.load(open(os.path.join(HERE, "tools", "code_check.json")))["questions"]]
    grams = [F13.g3(json.loads(l)["user"]) for l in open(os.path.join(HERE, "plain", "f13_prompts.jsonl"))]
    vague = [r for r in have if r["kind"] == "vague"]
    grams += [F13.g3(r["user"]) for r in vague]
    drop = {"near_test": 0, "near_other": 0, "shape": 0}
    rnd = 0
    while len(vague) < a.vague and rnd < 15:
        writer = F13.WRITERS[rnd % 3]
        taken = "\n".join("- " + r["user"][:120] for r in vague[-50:]) or "- (none yet)"
        text = G.chat(writer, F13.ASK.format(n=40, what=VAGUE, taken=taken), {"family": "F15", "kind": "vague",
                                                                             "round": rnd}, max_tokens=4000)
        rnd += 1
        try:
            items = G.parse_json(text or "")
        except Exception:
            items = None
        for s in items if isinstance(items, list) else []:
            if not isinstance(s, str) or not (2 <= len(s.split()) <= 8) or BARE.search(s):
                drop["shape"] += 1
                continue
            s = s.strip()
            g = F13.g3(s)
            if any(F13.jac(g, t) >= 0.5 for t in test):
                drop["near_test"] += 1
                continue
            if any(F13.jac(g, t) >= 0.5 for t in grams):
                drop["near_other"] += 1
                continue
            grams.append(g)
            r = {"id": "f15:v%04d" % len(vague), "kind": "vague", "user": s, "writer": G.SHORT[writer]}
            vague.append(r)
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            if len(vague) >= a.vague:
                break
        out.flush()
    # ---- conversions
    if not any(r["kind"] == "conv" for r in have):
        state = GP.load()
        tp = json.load(open(os.path.join(HERE, "plain", "test_prompts.json")))
        banned = [GP.masked_grams(q) for q in GP.chat_check_questions()]
        banned += [GP.masked_grams(t["user"]) for k, v in tp.items() if k != "_apart" for x in v for t in x["turns"]]
        frames = [f for f in GP.sum_frames(state, "train") if f[2]["t"]["op"] in CONV_OPS
                  and not GP.close_to(GP.masked_grams(f[2]["t"]["q"]), banned)]
        r = random.Random(15015)
        for i in range(a.conv):
            uid, lang, x = frames[i % len(frames)] if i < len(frames) else frames[r.randrange(len(frames))]
            op = x["t"]["op"]
            av, bv, v = GP.draw(op, r)
            q = x["t"]["q"].replace("{a}", GP.fmt(av)).replace("{b}", GP.fmt(bv) if bv is not None else "")
            out.write(json.dumps({"id": "f15:c%04d" % i, "kind": "conv", "op": op, "lang": lang, "user": q,
                                  "writer": x["m"], "spec": GP.spec_of("sums", lang, value=v,
                                                                       exact=GP.OPS[op][3])},
                                 ensure_ascii=False) + "\n")
        print("conv frames %d (of the training wordings, none near the test)" % len(frames))
    out.close()
    print(json.dumps({"vague": len(vague), "dropped": drop, "spent_usd": round(G.spent(), 4)}))


def distill(a):
    from phone_sim import plaincheck, toolspec
    from build_v2 import plain_tools
    items = [json.loads(l) for l in open(a.prompts) if l.strip()]
    lock, stats, why = threading.Lock(), {"kept": 0, "dropped": 0, "error": 0}, {}
    out = open(a.out, "w")
    sysm = {"role": "system", "content": toolspec.SYSTEM_PROMPT}

    def one(it):
        tools = plain_tools(it["id"])
        msgs = [sysm, {"role": "user", "content": it["user"]}]
        body = {"model": a.model, "messages": msgs, "tools": tools, "temperature": 0, "seed": 0,
                "max_tokens": a.max_tokens}
        try:
            req = urllib.request.Request(a.base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                ch = json.load(r)["choices"][0]
        except Exception:
            with lock:
                stats["error"] += 1
            return
        text = (ch["message"].get("content") or "").strip()
        calls = ch["message"].get("tool_calls")
        if it["kind"] == "vague":
            w = F13.keep("write", text, ch.get("finish_reason"), calls)
        elif calls or F13.MARKERS.search(text):
            w = "tool call"
        else:
            w = "; ".join(plaincheck.check(text, it["spec"]) or []) or None
        with lock:
            k = "%s:%s" % (it["kind"], w)
            if w:
                stats["dropped"] += 1
                why[k] = why.get(k, 0) + 1
                return
            stats["kept"] += 1
            out.write(json.dumps({"prompt": msgs + [{"role": "assistant", "content": text}], "tools": tools,
                                  "family_set": "F15", "episode_id": it["id"],
                                  "cat": "code:vague" if it["kind"] == "vague" else "sums:" + it["op"],
                                  "writer": it["writer"], "answer_source": "base", "source": "plain"},
                                 ensure_ascii=False) + "\n")

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    out.close()
    print("F15 SUMMARY " + json.dumps({"prompts": len(items), **stats, "why": why}))


ANSWER = """A person typed this into the chat of an AI assistant on their Android phone:

{q}

Write the assistant's reply. The request gives almost no details, so: write one short, useful, working example in the language asked (Python if none is named), in a fenced code block with the language tag, introduced by at most one short sentence; then one short sentence asking what they would like it to do, so you can tailor it. At most 25 lines of code. No apologies, never say you can't create files or that you are on a phone, no headings. Reply with the assistant's message only."""
UNABLE = __import__("re").compile(r"\b(can['\u2019]?t|cannot|unable|not able|as an ai|on your (phone|device))\b", 2)


def answer_vague(a):
    import gen_content as G
    from phone_sim import toolspec
    from build_v2 import plain_tools
    G.LOG = os.path.join(HERE, "llm_logs", "f15-gen.jsonl")
    G.BUDGET_USD, G.STOP_AT_USD, G._spent = 1.0, 0.9, None
    items = [json.loads(l) for l in open(a.prompts) if l.strip()]
    items = [it for it in items if it["kind"] == "vague"]
    writers = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507"]
    lock, stats, out = threading.Lock(), {"kept": 0, "dropped": 0}, open(a.out, "w")

    def one(k_it):
        k, it = k_it
        w = writers[k % 2]
        text = (G.chat(w, ANSWER.format(q=it["user"]), {"family": "F15", "kind": "vague_answer", "id": it["id"]},
                       max_tokens=3000, temperature=0.3) or "").strip()
        bad = (not __import__("re").search(r"```\w*\n.+?```", text, 16)) or UNABLE.search(text) or len(text) > 1500
        with lock:
            if bad:
                stats["dropped"] += 1
                return
            stats["kept"] += 1
            msgs = [{"role": "system", "content": toolspec.SYSTEM_PROMPT}, {"role": "user", "content": it["user"]},
                    {"role": "assistant", "content": text}]
            out.write(json.dumps({"prompt": msgs, "tools": plain_tools(it["id"]), "family_set": "F15",
                                  "episode_id": it["id"], "cat": "code:vague", "writer": it["writer"],
                                  "answer_source": "open:" + G.SHORT[w], "source": "plain"}, ensure_ascii=False) + "\n")

    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, enumerate(items)))
    out.close()
    print("F15 VAGUE " + json.dumps({**stats, "spent_usd": round(G.spent(), 4)}))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prompts")
    p.add_argument("--out", default=os.path.join(HERE, "plain", "f15_prompts.jsonl"))
    p.add_argument("--vague", type=int, default=300)
    p.add_argument("--conv", type=int, default=900)
    d = sp.add_parser("distill")
    d.add_argument("--prompts", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--base_url", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--workers", type=int, default=32)
    d.add_argument("--max_tokens", type=int, default=1536)
    v = sp.add_parser("answer_vague")
    v.add_argument("--prompts", required=True)
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prompts": prompts, "distill": distill, "answer_vague": answer_vague}[a.cmd](a)


if __name__ == "__main__":
    main()
