#!/usr/bin/env python3
"""F10: instruction following, so that training on short phone answers doesn't teach the model to ignore what a
request asks of the answer's form (measured: IFEval prompt-level strict 78.4% -> 55.6% after phone-mix-v2).
Standard library only.

  python tools/build_f10.py prompts --rlvr RLVR.jsonl --ifeval IFEVAL.jsonl --out plain/f10_prompts.jsonl
  python tools/build_f10.py distill --prompts plain/f10_prompts.jsonl --out F10.jsonl --base_url URL --model NAME

prompts: allenai/RLVR-IFeval (ODC-BY; Tulu 3 prompts, each with one checkable constraint, 24 kinds). Kept apart
from the test: no prompt near one of IFEval's 541 (google/IFEval; word 3-gram Jaccard >= 0.5 on the request), no
exact duplicates. At most --per_kind of each constraint kind, chosen at random with seed 0.

distill: the untrained model answers each prompt as IFEval asks (the prompt alone, no tools, no system prompt,
greedy, seed 0, up to 2,048 tokens). An answer is kept only when it was not cut off and passes the constraint's
check (written here after the kinds' wording: lower case, a word count with "at least / around / at most",
keywords, a postscript, ...; "around" is within 10% or 1). No answer is written by anyone else: a failed prompt
gives no row. Rows: {"prompt": [user, assistant], "tools": [], "source": "F10", "id", "kind"}.
"""
import argparse
import concurrent.futures
import json
import random
import re
import threading
import urllib.request


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def g3(s):
    w = words(s)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def request_part(text, constraint):
    i = text.find(constraint[:40]) if constraint else -1
    return text[:i] if i > 0 else text


def prompts(a):
    test = []
    for l in open(a.ifeval):
        r = json.loads(l)
        test.append(g3(r.get("prompt", "")))
    idx = {}
    for i, g in enumerate(test):
        for x in g:
            idx.setdefault(x, set()).add(i)
    seen, by_kind, drop = set(), {}, {"duplicate": 0, "near_ifeval": 0}
    for n, l in enumerate(open(a.rlvr)):
        r = json.loads(l)
        text = r["messages"][0]["content"]
        gt = json.loads(r["ground_truth"])
        key = " ".join(words(text))
        if key in seen:
            drop["duplicate"] += 1
            continue
        seen.add(key)
        g = g3(request_part(text, r.get("constraint", "")))
        cand = set()
        for x in g:
            cand |= idx.get(x, set())
        if any(len(g & test[i]) / float(len(g | test[i])) >= 0.5 for i in cand if g):
            drop["near_ifeval"] += 1
            continue
        by_kind.setdefault(gt["func_name"], []).append({"id": "rlvr-ifeval:%d" % n, "user": text, "check": gt})
    rnd, out = random.Random(0), []
    for k in sorted(by_kind):
        rnd.shuffle(by_kind[k])
        out += by_kind[k][:a.per_kind]
    with open(a.out, "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"kinds": len(by_kind), "dropped": drop, "written": len(out)}))


# ------------------------------------------------------------------ the checks
def _q(n, target, quant):
    if quant == "at least":
        return n >= target
    if quant == "at most":
        return n <= target
    return abs(n - target) <= max(1, round(target * 0.1))


def _wb(w):
    return re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(w), re.I)


def check(c, resp):
    f, t = c["func_name"], resp.strip()
    N = c.get("N")
    if f == "validate_lowercase":
        return t == t.lower() and any(ch.isalpha() for ch in t)
    if f == "validate_uppercase":
        return t == t.upper() and any(ch.isalpha() for ch in t)
    if f == "validate_no_commas":
        return "," not in t
    if f == "verify_paragraph_count":
        return len([p for p in re.split(r"\n\s*\* \* \*\s*\n", t) if p.strip()]) == N
    if f == "verify_keyword_frequency":
        return len(_wb(c["word"]).findall(t)) == N
    if f == "validate_quotation":
        return len(t) > 1 and t[0] == '"' and t[-1] == '"'
    if f == "validate_highlighted_sections":
        return len(re.findall(r"\*[^\n\*]+\*", t)) >= N
    if f == "validate_repeat_prompt":
        p = (c.get("original_prompt") or "").strip()
        return bool(p) and t.lower().startswith(p.lower())
    if f == "validate_paragraphs":
        ps = [p for p in re.split(r"\n\s*\n", t) if p.strip()]
        i = c.get("i") or 1
        return len(ps) == N and len(ps) >= i and ps[i - 1].strip().lower().startswith(c["first_word"].lower())
    if f == "validate_json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
        try:
            json.loads(s)
            return True
        except ValueError:
            return False
    if f == "verify_letter_frequency":
        return t.lower().count(c["letter"].lower()) == N
    if f == "validate_frequency_capital_words":
        return _q(len(re.findall(r"\b[A-Z][A-Z]+\b", t)), N, c.get("quantifier"))
    if f == "verify_sentence_constraint":
        return _q(len([s for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]), N, c.get("quantifier"))
    if f == "validate_word_constraint":
        return _q(len(re.findall(r"\b\w+\b", t)), N, c.get("quantifier"))
    if f == "validate_end":
        return t.endswith(c["end_phrase"].strip())
    if f == "validate_sections":
        return len(re.findall(re.escape(c["section_splitter"]) + r"\s*\d+", t)) == N
    if f == "validate_forbidden_words":
        return not any(_wb(w).search(t) for w in c["forbidden_words"])
    if f == "validate_choice":
        opts = [o.strip() for o in c["options"].split(",") if o.strip()]
        return any(t == o or t.startswith(o) and len(t) < len(o) + 120 for o in opts)
    if f == "validate_title":
        return bool(re.search(r"<<[^\n<>]+>>", t))
    if f == "verify_postscript":
        return bool(re.search(r"(?m)^\s*%s" % re.escape(c["postscript_marker"].strip()), t))
    if f == "validate_placeholders":
        return len(re.findall(r"\[[^\[\]\n]+\]", t)) >= N
    if f == "verify_bullet_points":
        return len(re.findall(r"(?m)^\s*[\*\-] ", t)) == N
    if f == "validate_two_responses":
        parts = [p.strip() for p in t.split("******")]
        return len(parts) == 2 and all(parts) and parts[0] != parts[1]
    if f == "verify_keywords":
        return all(_wb(w).search(t) for w in c["keyword_list"])
    return False


def distill(a):
    items = [json.loads(l) for l in open(a.prompts) if l.strip()]
    lock, stats, out = threading.Lock(), {"kept": 0, "failed": 0, "cut": 0, "error": 0}, open(a.out, "w")
    per = {}

    def one(it):
        body = {"model": a.model, "messages": [{"role": "user", "content": it["user"]}], "temperature": 0, "seed": 0,
                "max_tokens": 2048}
        try:
            req = urllib.request.Request(a.base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                ch = json.load(r)["choices"][0]
        except Exception:
            with lock:
                stats["error"] += 1
            return
        text = (ch["message"].get("content") or "")
        k = it["check"]["func_name"]
        if ch.get("finish_reason") == "length" or ch["message"].get("tool_calls"):
            with lock:
                stats["cut"] += 1
            return
        ok = check(it["check"], text)
        with lock:
            per.setdefault(k, [0, 0])[0 if ok else 1] += 1
            if not ok:
                stats["failed"] += 1
                return
            stats["kept"] += 1
            out.write(json.dumps({"prompt": [{"role": "user", "content": it["user"]},
                                             {"role": "assistant", "content": text.strip()}],
                                  "tools": [], "source": "F10", "id": it["id"], "kind": k,
                                  "answer_source": "base"}, ensure_ascii=False) + "\n")

    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    out.close()
    print("F10 SUMMARY " + json.dumps({"prompts": len(items), **stats,
                                       "kept_by_kind": {k: v[0] for k, v in sorted(per.items())}}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--rlvr", required=True)
    p.add_argument("--ifeval", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per_kind", type=int, default=250)
    d = sub.add_parser("distill")
    d.add_argument("--prompts", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--base_url", default="http://localhost:8000")
    d.add_argument("--model", default="base")
    d.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    prompts(a) if a.cmd == "prompts" else distill(a)


if __name__ == "__main__":
    main()
