#!/usr/bin/env python3
"""F13: coding and other technical requests, answered in the chat. Standard library only.

Why: on the phone, "Write for me a python hello world script" sent the trained model to open "VS Code", then a
made-up website, then a web search. The training data had almost no coding requests (5 of 4,324 plain prompts even
mention code), and v4 answered 12 of the 20 coding requests of tools/code_check.json in text (v3 17, the untrained
base 20). These rows teach the obvious: a request for code, a command or an explanation is answered in the chat.

  python tools/build_f13.py prompts --out plain/f13_prompts.jsonl     # open models write the requests (logged)
  python tools/build_f13.py distill --prompts plain/f13_prompts.jsonl --out F13.jsonl --base_url URL --model NAME

prompts: requests in seven kinds (write code, explain a snippet, fix a snippet, a command, a concept, a small piece
of an Android app, a quick tech how-to), written by gpt-oss-120b, Qwen3-30B-A3B-Instruct-2507 and GLM-5.3-Flash
through tools/gen_content.py's `chat` (Nebius; every call in llm_logs/f13-gen.jsonl). Requests close
to one of the test's 20 (word 3-gram Jaccard >= 0.5) or to each other are dropped.

distill: the untrained model answers each request the way Buddy's lite mode sends it (our system prompt, the 13
tools, 30% with the background browser on, as F1), greedy, seed 0, up to 1,536 tokens. An answer is kept only when
it is text (no tool call, no tool-call markers), was not cut off, says nothing of having used the phone, and, for
the kinds that ask for code, holds code (a fenced block or code-shaped lines). No answer is written by anyone else:
a failed request gives no row. Rows: export.py's shape, family F13.
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import threading
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

KINDS = {   # kind: (share, what to ask for, needs code in the answer)
    "write": (0.34, "requests to write a small piece of code: a function, a short script, a query, a small web page "
              "or a snippet. Spread them over Python, JavaScript, TypeScript, Kotlin, Java, C, C++, C#, Go, Rust, "
              "PHP, Ruby, Swift, SQL, HTML and CSS, bash and PowerShell", True),
    "explain": (0.12, "requests to explain what a short piece of code does. Each request includes the code itself, "
                "2 to 8 lines, written inline (use \\n for line breaks inside the JSON string)", False),
    "fix": (0.12, "requests to fix a short piece of broken code (a syntax error, a wrong result, an exception). Each "
            "request includes the broken code, 2 to 8 lines (use \\n for line breaks inside the JSON string), and "
            "sometimes the error message", True),
    "command": (0.14, "questions asking for a terminal command or how to do something on the command line: git, "
                "pip, npm, docker, ssh, find, grep, tar, chmod, curl, ffmpeg, adb, gradle, conda, systemctl", True),
    "concept": (0.12, "questions about a programming or computing concept: what something is, how it works, the "
                "difference between two things, when to use which", False),
    "android": (0.10, "requests for a small piece of an Android app: a Kotlin or Java function, a Jetpack Compose "
                "element, an XML layout, a manifest permission, an intent, a Gradle line. Small pieces only, never a "
                "whole app", True),
    "howto": (0.06, "quick technical how-to questions answered from knowledge: a regex for something, a spreadsheet "
              "formula, a JSON or YAML example, an HTTP status code, a keyboard shortcut in a code editor", False),
}
WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
ASK = """You are writing test requests for a phone assistant. A person types a request into a chat assistant on their Android phone.

Write {n} different {what}.

Rules:
- The way real people type to an assistant on a phone: some short and casual ("how do i undo my last git commit"), some careful and detailed, some with a small typo or no capital letters, some polite, some blunt. Vary the first words and the sentence shapes.
- Each request must make sense on its own and must be answerable in a chat reply.
- English only. No names of real people. Never ask to build a whole app, a whole website or a large project.
- Do not repeat or reword any of these, already taken:
{taken}

Answer with a JSON array of strings only."""


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def g3(s):
    w = words(s)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)} or {tuple(w)}


def jac(a, b):
    return len(a & b) / float(len(a | b)) if a and b else 0.0


def prompts(a):
    import gen_content as G
    G.LOG = os.path.join(HERE, "llm_logs", "f13-gen.jsonl")
    G.BUDGET_USD, G.STOP_AT_USD, G._spent = 2.0, 1.9, None
    test = [g3(q) for q in json.load(open(os.path.join(HERE, "tools", "code_check.json")))["questions"]]
    have = {}
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            have.setdefault(r["kind"], []).append(r)
    grams = [g3(r["user"]) for v in have.values() for r in v]
    drop = {"near_test": 0, "near_other": 0, "shape": 0}
    with open(a.out, "a") as out:
        for kind, (share, what, _) in KINDS.items():
            need = int(round(a.n * share))
            rnd = 0
            while len(have.get(kind, [])) < need and rnd < 12:
                writer = WRITERS[rnd % 3]
                taken = "\n".join("- " + r["user"][:120].replace("\n", " ") for r in have.get(kind, [])[-40:]) or "- (none yet)"
                text = G.chat(writer, ASK.format(n=40, what=what, taken=taken), {"family": "F13", "kind": kind, "round": rnd},
                              max_tokens=6000)
                rnd += 1
                try:
                    items = G.parse_json(text or "")
                except Exception:
                    items = None
                if not isinstance(items, list):
                    continue
                for s in items:
                    if not isinstance(s, str) or not (8 <= len(s.strip()) <= 700):
                        drop["shape"] += 1
                        continue
                    s = s.strip()
                    g = g3(s)
                    if any(jac(g, t) >= 0.5 for t in test):
                        drop["near_test"] += 1
                        continue
                    if any(jac(g, t) >= 0.5 for t in grams):
                        drop["near_other"] += 1
                        continue
                    grams.append(g)
                    n = sum(len(v) for v in have.values())
                    r = {"id": "f13:%05d" % n, "kind": kind, "user": s, "writer": G.SHORT[writer]}
                    have.setdefault(kind, []).append(r)
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if len(have[kind]) >= need:
                        break
                out.flush()
            print("%-8s %d/%d" % (kind, len(have.get(kind, [])), need), flush=True)
    print(json.dumps({"dropped": drop, "spent_usd": round(G.spent(), 4)}))


MARKERS = re.compile(r"<\|?tool_call|<tool_call>|\"name\"\s*:\s*\"phone_|call:phone_|<function", re.I)
USED_PHONE = re.compile(r"\b(i (have )?(opened|tapped|launched|searched|typed|checked your|looked at your screen)|"
                        r"on your screen|i('ll| will) open)\b", re.I)
CODE = re.compile(r"```|`[^`\n]{2,}`|^(\s{2,}|\t)\S|^\s*(def |class |import |from |fun |val |var |public |private |function |const |"
                  r"let |#include|SELECT |select |<\w+|\$ |git |pip |npm |docker |sudo |adb |for |if |while |echo |"
                  r"print\(|console\.)", re.M)


def keep(kind, text, finish, calls):
    if calls:
        return "tool call"
    if finish == "length":
        return "cut off"
    t = (text or "").strip()
    if not t:
        return "empty"
    if MARKERS.search(t):
        return "tool markers"
    if USED_PHONE.search(t):
        return "says it used the phone"
    if KINDS[kind][2] and not CODE.search(t):
        return "no code"
    if len(t) > 6000:
        return "over 6,000 characters"
    return None


def distill(a):
    from phone_sim import toolspec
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
        text = ch["message"].get("content") or ""
        w = keep(it["kind"], text, ch.get("finish_reason"), ch["message"].get("tool_calls"))
        with lock:
            if w:
                stats["dropped"] += 1
                why[w] = why.get(w, 0) + 1
                return
            stats["kept"] += 1
            out.write(json.dumps({"prompt": msgs + [{"role": "assistant", "content": text.strip()}], "tools": tools,
                                  "family_set": "F13", "episode_id": it["id"], "cat": "code:" + it["kind"],
                                  "writer": it["writer"], "answer_source": "base", "source": "plain"},
                                 ensure_ascii=False) + "\n")

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    out.close()
    print("F13 SUMMARY " + json.dumps({"prompts": len(items), **stats, "why": why}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prompts", "distill"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--prompts")
    ap.add_argument("--base_url", default="http://localhost:8000")
    ap.add_argument("--model", default="base")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_tokens", type=int, default=1536)
    a = ap.parse_args()
    prompts(a) if a.cmd == "prompts" else distill(a)


if __name__ == "__main__":
    main()
