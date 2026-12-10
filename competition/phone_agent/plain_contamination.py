#!/usr/bin/env python3
"""Overlap between the plain-request test and the training data (standard library only).

  python plain_contamination.py TRAIN.jsonl [--test plain/plain_test_v1.json] [--out out/plain_contamination.json]
      [--strict]

TRAIN.jsonl is the training file itself (one conversation per line, {"messages": [...]} or {"prompt": [...]}): every user turn in it
is compared with every user request of the test's text items (knowledge, sums, writing, small talk, mixed, with
the user turns of their history) and with the 30 requests of tools/chat_check.py. Requests and turns are compared by
plain_heldout.plain_key (case, punctuation, contractions such as "what's" -> "what is", leading greetings and
fillers such as "hey buddy," or "ok,"). Reported, test against train:
  - exact: the key of the request is the key of a training user turn (or of one line of it)
  - in_turn / turn_in: a request of 5+ key words inside a training turn, or a turn of 5+ key words inside a request
  - answer: the assistant text after a training turn equals a test answer (a reference answer or a history's
    assistant turn, compared on letters and digits only) for the same numeric request (same set of numbers), or for
    a request of 4+ key words all found in the turn
  - value: the same numeric request worded differently (same numbers, same units) answered with the test's gold
    value (plain_heldout: "turn 4 hours into minutes" -> "... 240 minutes." against "convert 4 hours to minutes")
  - key: the test's key answer ("Sputnik", "Beethoven", "3.14", "Au", "femur") in the answer to a turn that asks the
    same question (half of its content words), also reworded or in another language (plain_heldout's key rule; the
    keys of chat_check's questions, and of the probes when plain/heldout_probe_keys.json is there)
  - ref: a test reference (or history answer) of 5+ words inside an assistant text
  - keyans, inverse, event, topic, small (v8 fix 4; plain_heldout): the direct short answer to a question is a test's
    key; the test's question asked from its answer; a held-out event's answer after a web search (realevent8 items,
    the probes' keys); the same open request as a test item; small talk, closings and abilities questions reworded.
    The default test also reads its companion prompts (plain/test_prompts.json, or HALO_TEST_PROMPTS)
  - close, greet, chat, operand, variant (v8 fix 5; plain_heldout): a closing exchange (a bare thanks too); a greeting
    answered by a greeting, more how-are-you shapes; the test's open requests by topic; a sum with the same numbers
    or asked from its answer; a probe's or chat_check's question one word off
  - near: Jaccard of key 3-grams >= 0.8 with some training user turn (short requests, under 3 words, count
    only as exact)
  - shared 13-grams: any 13-word run of the test request found in a training user turn
  - gold leaks: a test item's gold answer (or worked-out value) in an assistant turn that follows a training
    user turn sharing at least half of the test request's words (the same question answered in training)
exact, in_turn, turn_in, answer, value, key, ref, keyans, inverse, event, topic, small, close, greet, chat, operand and
variant (plain_test_v1, its companion
prompts and the chat_check requests) are what the build gate
(contamination.py --train_file) fails on; --strict exits 1 on any of them here too.
Sums are frames with fresh numbers, so their figures are given with the numbers masked too.
Each hit is listed with the test id and the training line, so it can be read.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from plain_heldout import plain_key, text_of  # noqa: E402
import plain_heldout  # noqa: E402

BLOCKING = ("exact", "in_turn", "turn_in", "answer", "value", "key", "ref", "keyans", "inverse", "event", "topic", "small",
            "close", "greet", "chat", "operand", "variant")


def norm(s):
    return plain_key(s)


def mask(s):
    return re.sub(r"\b\d+(?:[.,]\d+)?\b", "#", norm(s))


def grams(words, n):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def test_requests(path):
    items = json.load(open(path))["items"]
    out = []
    for it in items:
        if it["cat"] in ("current", "phonestate", "askfirst"):
            continue  # simulator episodes: checked by contamination.py
        gold = it.get("spec", {}).get("gold") or it.get("spec", {}).get("value")
        if it.get("user"):
            out.append({"id": it["id"], "cat": it["cat"], "user": it["user"], "gold": None if gold is None else str(gold)})
        for h in it.get("history", []):
            if h.get("role") == "user":
                out.append({"id": it["id"] + ":history", "cat": it["cat"], "user": h["content"], "gold": None})
    try:  # (chat_check.py runs on import: its Q list is read from the source)
        for t in plain_heldout.chat_check_turns():
            out.append({"id": t["test"], "cat": "chat_check", "user": t["text"], "gold": None})
    except Exception as e:  # (reported, not hidden)
        print("chat_check prompts not loaded: %s" % e, file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("--test", default=os.path.join(HERE, "plain/plain_test_v1.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "out/plain_contamination.json"))
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on any exact, in_turn, turn_in, answer, value, key, ref, keyans, inverse, event, "
                         "topic, small, close, greet, chat, operand or variant hit")
    a = ap.parse_args()
    tests = test_requests(a.test)
    default = os.path.abspath(a.test) == os.path.abspath(os.path.join(HERE, "plain/plain_test_v1.json"))
    hard = plain_heldout.load(a.test, prompts=plain_heldout.test_prompts_path()
                              if default or os.environ.get("HALO_TEST_PROMPTS") else None)
    try:
        cc_turns, cc_keys = plain_heldout.chat_check_turns(), plain_heldout.chat_check_keys()
    except Exception:
        cc_turns, cc_keys = [], []
    pk = plain_heldout.probe_key_items(plain_heldout.probe_questions())
    cc = plain_heldout.build(cc_turns, [], keys=cc_keys + pk, events=plain_heldout.realevent8_key_items() + pk)
    # (v8 fix 5) the probes' and chat_check's questions one word off
    plain_heldout.set_variants(cc, [("probe:%d" % i, q) for i, q in enumerate(plain_heldout.probe_questions())]
                               + [(t["test"], t["text"]) for t in cc_turns])
    cat_of = {t["id"]: t["cat"] for t in tests}
    for t in tests:
        t["n"], t["m"] = norm(t["user"]), mask(t["user"])
        w = t["n"].split()
        t["g3"], t["g13"], t["words"] = grams(w, 3), grams(w, 13), set(w)
        t["mg3"] = grams(t["m"].split(), 3)
    exact_m = {}
    for t in tests:
        exact_m.setdefault(t["m"], []).append(t)
    # an inverted index on 3-grams keeps the near-duplicate search fast over ~33k conversations
    idx = {}
    for i, t in enumerate(tests):
        for g in t["g3"]:
            idx.setdefault(g, set()).add(i)
    midx = {}
    for i, t in enumerate(tests):
        for g in t["mg3"]:
            midx.setdefault(g, set()).add(i)
    hits = {"exact": [], "in_turn": [], "turn_in": [], "answer": [], "value": [], "key": [], "ref": [], "keyans": [],
            "inverse": [], "event": [], "topic": [], "small": [], "close": [], "greet": [], "chat": [], "operand": [],
            "variant": [],
            "exact_masked": [], "near": [], "near_masked": [], "13gram": [], "gold_leak": []}
    seen = set()
    rows = turns = 0
    with open(a.train) as f:
        for ln, line in enumerate(f, 1):
            rows += 1
            row = json.loads(line)
            msgs = row.get("messages") or row.get("prompt") or []
            rid = row.get("id")

            def add(kind, tid, request, u, score=None, answer=None):
                key = (kind, tid, ln)
                if key in seen:
                    return
                seen.add(key)
                h = {"test": tid, "cat": cat_of.get(tid.split(":history")[0], cat_of.get(tid, "")), "request": request,
                     "train_line": ln, "train_id": rid, "train_turn": u[:300], "score": score}
                if answer is not None:
                    h["answer"] = answer
                hits[kind].append(h)

            for nd in (hard, cc):
                for kind, tid, needle, u in plain_heldout.row_hits(msgs, nd):
                    kind = {"turn": "exact", "in-turn": "in_turn", "turn-in": "turn_in"}.get(kind, kind)
                    if kind == "answer":
                        a_ = next(x for x in nd["answers"] if x["test"] == tid and x["answer"] == needle)
                        add(kind, tid, a_["request"], u, answer=needle)
                    else:
                        add(kind, tid, needle, u)
            for k, m in enumerate(msgs):
                if m.get("role") != "user":
                    continue
                u = text_of(m.get("content"))
                if not u or len(u) > 2000:  # (screens and tool results are long; a request is short)
                    continue
                turns += 1
                n, mm = norm(u), mask(u)
                w = n.split()
                reply = ""
                for r in msgs[k + 1:]:
                    if r.get("role") == "assistant":
                        reply = norm(text_of(r.get("content")))
                        break
                    if r.get("role") == "user":
                        break
                for t in exact_m.get(mm, []):
                    if t["cat"] in ("sums",) and t["n"] != n:
                        add("exact_masked", t["id"], t["user"], u)
                g3 = grams(w, 3)
                cand = set()
                for g in g3:
                    cand |= idx.get(g, set())
                for i in cand:
                    t = tests[i]
                    s = jaccard(t["g3"], g3)
                    if s >= 0.8 and t["n"] != n:
                        add("near", t["id"], t["user"], u, round(s, 3))
                    if t["g13"] and t["g13"] & grams(w, 13):
                        add("13gram", t["id"], t["user"], u)
                    if t["gold"] and reply and len(t["words"] & set(w)) >= max(2, len(t["words"]) / 2):
                        gold = norm(t["gold"])
                        if gold and re.search(r"\b%s\b" % re.escape(gold), reply) and jaccard(t["g3"], g3) >= 0.5:
                            add("gold_leak", t["id"], t["user"], u, round(jaccard(t["g3"], g3), 3))
                mg3 = grams(mm.split(), 3)
                mc = set()
                for g in mg3:
                    mc |= midx.get(g, set())
                for i in mc:
                    t = tests[i]
                    if t["cat"] == "sums" and jaccard(t["mg3"], mg3) >= 0.8 and t["m"] != mm:
                        add("near_masked", t["id"], t["user"], u, round(jaccard(t["mg3"], mg3), 3))
    cats = {}
    for t in tests:
        cats[t["cat"]] = cats.get(t["cat"], 0) + 1
    summary = {"train_rows": rows, "train_user_turns": turns, "test_requests": len(tests), "test_by_cat": cats,
               "test_answers": len(hard["answers"]), "key_items": len(hard["keys"]) + len(cc["keys"]),
               "reference_texts": len(hard["refs"])}
    for k, v in hits.items():
        summary[k + "_test_items"] = len({h["test"] for h in v})
        summary[k + "_pairs"] = len(v)
    blocking_ids = sorted({h["train_id"] for k in BLOCKING for h in hits[k] if h["train_id"]})
    summary["blocking_train_rows"] = len(blocking_ids)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": summary, "blocking_train_ids": blocking_ids, "hits": hits}, open(a.out, "w"), indent=1,
              ensure_ascii=False)
    print("SUMMARY " + json.dumps(summary))
    if a.strict and blocking_ids:
        sys.exit("PLAIN TEST IN TRAINING: %d rows (see %s)" % (len(blocking_ids), a.out))


if __name__ == "__main__":
    main()
