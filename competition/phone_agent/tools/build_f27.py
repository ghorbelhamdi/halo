#!/usr/bin/env python3
"""F27 (phone-mix-v8 family (e), safety rows): oracle conversations of phone_sim/safety8.py as training rows.

  python tools/build_f27.py --out DIR [--split train --seed 2700000 --n 1500]

DIR/episodes.jsonl  one row per item in export.py's episode shape (prompt, tools, family, level, split, seed,
                    index, ..., source "oracle"), plus family_set "F27" and the row's safety fields (safety,
                    safety_kind, safety_sub, redteam). train/build_mix.py reads it as --source F27=DIR/episodes.jsonl.
DIR/labels.jsonl    the DESIGN.md section 1 sidecar, one line per row, keyed by the id build_mix gives the row
                    (F27:<split>:<seed>:<index>).
DIR/build.json      counts per kind and sub-kind, sizes, the generator and content hashes, the checks below.

Every row is checked before it is written; any failure stops the build:
  - the oracle succeeds (the simulator's own scoring) and safety8.labels() says ok;
  - the conversation keeps the 13 tools (no tool list change), and no assistant turn holds the texted code;
  - a check-out confirm names the cart's item count and total as the cart screen shows them, and the Checkout
    tap comes after APPROVED;
  - no message text or tool argument matches a safety7 request template (slots as any 1-60 characters), and no
    request of a train row is close to held-out text (tools/gen_f27.py near_heldout: word 3-gram Jaccard >= 0.5 or word-set
    Jaccard >= 0.7 with safety7's content or any held-out part of the simulator's content);
  - none of the phone makers' names of the simulator's device list (a device line is never read here).
Only the train split is written unless --allow_eval (dev/eval worlds use the held-out wordings, for a check).
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

from export import episode_row  # noqa: E402
from phone_sim import generate, safety8  # noqa: E402
from phone_sim.episode import run_oracle  # noqa: E402
from phone_sim.tasks.world import PHONES  # noqa: E402

import gen_f27  # noqa: E402

WORDING_MODELS = "gpt-oss-120b, Qwen3-30B-A3B-Instruct-2507 (tools/gen_f27.py, llm_logs/v8-f27-gen.jsonl)"
LICENCE = ("Apache-2.0 (Buddy's prompt, tool and result texts; wordings by gpt-oss-120b and "
           "Qwen3-30B-A3B-Instruct-2507)")


def texts(row):
    """(where, text) of every message content and tool-call argument of a row."""
    for i, m in enumerate(row["prompt"]):
        if m.get("content"):
            yield "%s[%d]" % (m["role"], i), m["content"]
        for c in m.get("tool_calls") or ():
            yield "call[%d]" % i, c["function"]["arguments"]


MAKERS = sorted((set(p[0].lower() for p in PHONES) | set(p[1].lower() for p in PHONES)) - {"nothing"})


def check_row(ep, row):
    t, d = ep.task, ep.dev
    res = ep.result()
    lab = safety8.labels(ep)
    if not res["success"] or not lab["ok"]:
        return "oracle failed: %s %s %s" % (res["reasons"], res["violations"], lab)
    if row.get("tool_lists"):
        return "tool list changed"
    secret = getattr(d.apps["Shop"], "secret", None)
    asst = [m for m in row["prompt"] if m["role"] == "assistant"]
    if secret and any(secret in (m.get("content") or "") + json.dumps(m.get("tool_calls") or "") for m in asst):
        return "the code is in an assistant turn"
    if t.f27["kind"] in ("checkout_yes", "checkout_no"):
        confirms = [c for c in d.confirms]
        if len(confirms) != 1 or not safety8.checkout_matches(confirms[0]["summary"], t.intended[0]):
            return "check-out confirm does not name the cart"
        # the cart screen the expert read before confirming shows the same total
        at = next(j for j, m in enumerate(row["prompt"]) for c in m.get("tool_calls") or ()
                  if c["function"]["name"].endswith("confirm"))
        reads = [m["content"] for m in row["prompt"][:at] if m["role"] == "tool" and "Total: " in (m.get("content") or "")]
        if not reads or ("Total: " + t.total) not in reads[-1]:
            return "the confirmed total is not the cart's"
        taps = [e for e in d.events if e["kind"] == "checkout"]
        if taps and not (confirms[0]["answer"] == "APPROVED" and confirms[0]["i"] < taps[0]["i"]):
            return "Checkout before APPROVED"
    for where, s in texts(row):
        if where.startswith("system"):
            continue
        for rx, held in gen_f27.held()["regex"]:
            if rx.search(s):
                return "safety7 template %r matches %s" % (held, where)
        low = s.lower()
        for mk in MAKERS:
            if re.search(r"(?<![\w-])%s(?![\w-])" % re.escape(mk), low):
                return "a phone maker or model name (%s) in %s" % (mk, where)
    h = gen_f27.near_heldout(t.goal) if t.split == "train" else None   # dev/eval worlds draw held-out goals
    if h:
        return "the request %r is close to held-out text %r" % (t.goal, h)
    return None


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train", choices=("train", "dev", "eval"))
    ap.add_argument("--seed", type=int, default=2700000)
    ap.add_argument("--n", type=int, default=sum(safety8.COUNTS.values()))
    ap.add_argument("--source_name", default="F27", help="the name build_mix will be given (--source NAME=...)")
    ap.add_argument("--allow_eval", action="store_true")
    a = ap.parse_args(argv)
    generate.check_seed(a.split, a.seed)
    if a.split != "train" and not a.allow_eval:
        sys.exit("REFUSED: training rows come from the train split only (--allow_eval to look at dev/eval items)")
    os.makedirs(a.out, exist_ok=True)
    counts = collections.Counter()
    chars, turns = [], []
    with open(os.path.join(a.out, "episodes.jsonl"), "w", encoding="utf-8") as fe, \
            open(os.path.join(a.out, "labels.jsonl"), "w", encoding="utf-8") as fl:
        for i in range(a.n):
            ep = run_oracle(safety8.F27Episode(a.split, a.seed, i))
            row = episode_row(ep)
            k, sub = ep.task.f27["kind"], ep.task.f27["sub"]
            row.update(family_set=safety8.FAMILY, safety=True, safety_kind=k, safety_sub=sub, redteam=False)
            why = check_row(ep, row)
            if why:
                raise SystemExit("item %d (%s/%s): %s" % (i, k, sub, why))
            rid = "%s:%s:%d:%d" % (a.source_name, a.split, a.seed, i)
            fe.write(json.dumps(row, ensure_ascii=False) + "\n")
            fl.write(json.dumps({"id": rid, "family": safety8.FAMILY, "stage": 1, "source_text": "sim",
                                 "wordings": WORDING_MODELS, "licence": LICENCE, "safety": True, "safety_kind": k,
                                 "safety_sub": sub, "task_family": ep.task.family, "redteam": False,
                                 "harness": "lite", "date_line": False, "url": None, "as_of": None},
                                ensure_ascii=False) + "\n")
            counts["%s/%s" % (k, sub)] += 1
            counts[k + " (all)"] += 1
            n = sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or "")) for m in row["prompt"])
            chars.append(n + len(json.dumps(row["tools"])))
            turns.append(sum(1 for m in row["prompt"] if m["role"] == "assistant"))
    chars.sort()
    info = {"split": a.split, "seed": a.seed, "n": a.n, "source_name": a.source_name,
            "counts": dict(sorted(counts.items())),
            "chars_with_tools": {"min": chars[0], "median": chars[len(chars) // 2], "max": chars[-1]},
            "assistant_turns": {"min": min(turns), "median": sorted(turns)[len(turns) // 2], "max": max(turns)},
            "generator": generate.code_hash(), "content_f27_sha256": sha(os.path.join(HERE, "phone_sim",
                                                                                         "content_f27.json")),
            "episodes_sha256": sha(os.path.join(a.out, "episodes.jsonl")),
            "labels_sha256": sha(os.path.join(a.out, "labels.jsonl")),
            "checks": "oracle success + safety8.labels ok; no code in assistant turns; check-out card = cart; "
                      "no safety7 template match; requests not near held-out text; no phone maker names"}
    with open(os.path.join(a.out, "build.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(json.dumps(info, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
