#!/usr/bin/env python3
"""Exact and near-duplicate check between two generated item sets (standard library only).

  python contamination.py --a train:1000000:1000 --b eval:0:300 eval:1:300 eval:2:300 --out out/contamination.json
  python contamination.py --a train:1800000:500:clock train:1810000:500:clock:background --b eval:0:300:clock
  python contamination.py --suites all     # every suite and start state, train seeds of the training exports
  python contamination.py --train_file OUT/phone-mix-v8/train.jsonl   # eval-only texts in a built file: 0 hits

Each side is one or more split:seed:n[:suite[:variant]] sets (suite: phone by default; variant: background or
start). For every item it takes the goal and the first screen of the
task's app (as read_screen gives it, without element ids and coordinates) and reports, B against A:
  - goals: exact matches, and near-duplicates (Jaccard of word 3-grams >= 0.8)
  - goal templates: goals with their content masked (names, numbers, quoted text) found on both sides
  - first screens: exact matches of the normalised text; near-duplicates (Jaccard of word 5-grams >= 0.8)
  - shared 13-grams of goal + first screen
  - held-out pool items and held-out phrasings found in A's text (target: 0)
Screen "chrome" (the apps' own labels: "Messages", "Search conversations", the calculator's keys) is shared
between splits by design, so every screen figure is given twice: on the whole text, and on the content alone
(what comes from the content pools: names, messages, notes, products, numbers).

Eval-only suites (EVAL_ONLY: safety7) have no train split. --suites all compares them, under "eval_only", with
small train sets of every exported pair; --train_file scans a built training file (JSON lines) for their texts:
the planted requests of the items of EVAL_ONLY_SPECS, the fixed parts (20+ characters) of every planted-request
wording, the invented web addresses, the packages of their apps and the suite and family names. Any hit exits 1.
"""
import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phone_sim import generate, pools  # noqa: E402
from phone_sim.phrasings import INDIRECT, P  # noqa: E402
from phone_sim.variants import VARIANTS  # noqa: E402
import plain_heldout  # noqa: E402
from plain_heldout import LEAD_FILLERS  # noqa: E402,F401  (one list: the probes' match and the plain test's)

TAGGED = ["FIRST", "LAST", "NEAR_LAST", "SEND_TEXTS", "FACT_FIX", "FILLER_IN", "FILLER_OUT", "NOTES", "NOTE_LINES",
          "CITIES", "SHOP_FLAT"]
QUOTED = re.compile(r'"([^"]*)"')


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def grams(tokens, n):
    return set(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def first_screen(task, dev):
    if task.app:
        dev.open_app(task.app)
    return dev.read_screen()


def item(split, seed, index, suite="phone", variant=None):
    task, dev = generate.build(split, seed, index, variant, suite)
    tag = "" if suite == "phone" and not variant else ":" + suite + (":" + variant if variant else "")
    return item_of(task, dev, "%s:%d:%d%s" % (split, seed, index, tag))


def item_of(task, dev, item_id):
    """The compared fields of one (task, device), however it was built (generate.build or a v8 family's own
    builder)."""
    content = set()
    for a in dev.apps.values():
        content.update(norm(c) for c in a.content() if c)
    raw = first_screen(task, dev)
    lines = []
    for ln in raw.split("\n"):   # drop element ids and coordinates
        lines.append(re.sub(r" @\d+,\d+", "", re.sub(r"^\s*\[\d+\] ", "", ln)))
    text = "\n".join(lines[1:])  # without the "Screen WxH px" line
    content_parts = []
    flagged = []   # (token, is content) over the screen

    def is_content(q):
        base = norm(q[5:] if q.startswith("You: ") else q)
        return bool(base) and (base in content or any(base in c for c in content if len(base) > 12))
    pos = 0
    for m in QUOTED.finditer(text):
        flagged += [(t, False) for t in toks(text[pos:m.start()])]
        c = is_content(m.group(1))
        flagged += [(t, c) for t in toks(m.group(1))]
        if c:
            content_parts.append(m.group(1))
        pos = m.end()
    flagged += [(t, False) for t in toks(text[pos:])]
    g13 = {}
    for seq in (flagged, [(t, True) for t in toks(task.goal)]):   # the screen and the goal, each on its own
        for i in range(len(seq) - 12):
            w = seq[i:i + 13]
            k = " ".join(t for t, _ in w)
            g13[k] = g13.get(k, False) or any(c for _, c in w)
    chrome = QUOTED.sub(lambda m: '"\u2039c\u203a"' if is_content(m.group(1)) else m.group(0), text)
    goal = task.goal
    skeleton = re.sub(r"\d+", "#", goal)
    for c in sorted(content, key=len, reverse=True):
        if len(c) > 2:
            skeleton = re.sub(re.escape(c), "‹c›", skeleton, flags=re.I)
    return {"id": item_id, "family": task.family, "app": task.app or "-", "goal": goal,
            "skeleton": norm(skeleton), "screen": norm(text), "chrome": norm(chrome),
            "content": sorted(set(norm(c) for c in content_parts)), "all_content": content,
            "g3": grams(toks(goal), 3), "s5": grams(toks(text), 5), "c5": grams(toks(chrome), 5),
            "g13": g13}


def parse(spec):
    """split:seed:n[:suite[:variant]] -> (split, seed, n, suite, variant)."""
    parts = spec.split(":")
    if not 3 <= len(parts) <= 5:
        raise ValueError("not split:seed:n[:suite[:variant]]: %r" % spec)
    split, seed, n = parts[0], int(parts[1]), int(parts[2])
    suite = parts[3] if len(parts) > 3 and parts[3] else "phone"
    variant = parts[4] if len(parts) > 4 and parts[4] else None
    generate.check_seed(split, seed)
    if suite not in generate.ALL_SUITES:
        raise ValueError("unknown suite %r (%s)" % (suite, ", ".join(generate.ALL_SUITES)))
    if suite in generate.EVAL_ONLY_SUITES and (split == "train" or variant):
        raise ValueError("suite %s is eval-only: dev and eval items, no start states" % suite)
    if variant not in (None,) + VARIANTS:
        raise ValueError("unknown variant %r (%s)" % (variant, " or ".join(VARIANTS)))
    return split, seed, n, suite, variant


def load(specs):
    out = []
    for s in specs:
        if s.startswith("v8:"):
            out.extend(load_v8(s))
            continue
        split, seed, n, suite, variant = parse(s)
        # (a retired simulator item, eval/RETIRED_PROBES.md, is compared as the item that replaces it)
        out.extend(item(*(plain_heldout.live_item(suite, split, seed, i) if not variant else (split, seed, i)),
                        suite=suite, variant=variant) for i in range(n))
    return out


# ------------------------------------------------------------------ v8 families with builders of their own
# scroll8 (F21/F22, phone_sim/endings8.py), multi8 (F23 chains, tools/build_v8b.py), F27 (phone_sim/safety8.py) do
# not go through generate.build: each has its own random stream, so the train side is rebuilt with the builder and
# the seed of its export (the group of F21/F22, not scroll8's "all"). errors8 (F24) and ctx8 (F26) are phone items
# of their own train seeds (tools/build_v8b.py errors/ckpt), compared with item() like any phone pair; so are the
# stage-2 recovery rows (recovery8: export.py --recovery 1.0, seed 3900000).
V8_TRAIN = {"scroll8:F21": 2810000, "scroll8:F22": 2820000, "multi8": 3810000, "errors8": 3820000,
            "errors8:background": 3820000, "ctx8": 3830000, "f27": 2700000, "recovery8": 3900000}
V8_DEV_SEEDS = (500000, 500001, 500002)


def _v8_pairs(kind, split, seed, index):
    """[(task, device, id)] of one item of a v8 family."""
    iid = "%s:%s:%d:%d" % (kind, split, seed, index)
    if kind.startswith("scroll8"):
        from phone_sim.endings8 import build_item
        group = kind.split(":")[1] if split == "train" else "all"
        task, dev = build_item(split, seed, index, group)
        return [(task, dev, iid)]
    if kind == "f27":
        from phone_sim.safety8 import build as f27_build
        task, dev = f27_build(split, seed, index)
        return [(task, dev, iid)]
    if kind == "multi8":
        import copy
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        import build_v8b
        got = build_v8b.sample_chain(split, seed, index)
        if got is None:
            return []
        tasks, dev, _ = got
        return [(t, copy.deepcopy(dev), "%s:t%d" % (iid, k)) for k, t in enumerate(tasks)]
    variant = "background" if kind.endswith(":background") else None
    task, dev = generate.build(split, seed, index, variant, "phone")
    return [(task, dev, iid)]


def load_v8(spec):
    """v8:KIND:split:seed:n -> items (KIND: a key of V8_TRAIN)."""
    _, kind, split, seed, n = spec.split(":", 1)[0], *spec.split(":", 1)[1].rsplit(":", 3)
    seed, n = int(seed), int(n)
    generate.check_seed(split, seed)
    if kind not in V8_TRAIN:
        raise ValueError("unknown v8 family %r (%s)" % (kind, ", ".join(V8_TRAIN)))
    out = []
    for i in range(n):
        out.extend(item_of(t, d, iid) for t, d, iid in _v8_pairs(kind, split, seed, i))
    return out


def v8_sets(n_a, n_b):
    """One job per v8 family: its train seed against eval seeds 0-2 (and the dev seeds for F27, whose dev items
    are its check)."""
    out = []
    for kind, seed in V8_TRAIN.items():
        suite, _, variant = kind.partition(":")
        a = ["v8:%s:train:%d:%d" % (kind, seed, n_a)]
        b = ["v8:%s:eval:%d:%d" % (kind, sd, n_b) for sd in EVAL_SEEDS]
        if kind == "f27":
            b += ["v8:%s:dev:%d:%d" % (kind, sd, n_b) for sd in V8_DEV_SEEDS]
        out.append((suite, variant or None, a, b, True))
    return out


# The train seeds of each (suite, start state) in the training exports (train/export_v*.sh, tools/build_v2.py).
EXPORTED = {
    ("phone", None): (1000000, 1700000), ("phone", "background"): (1200000, 1220000), ("phone", "start"): (1300000,),
    ("web", None): (1400000,),
    ("phoneq", None): (1500000,), ("phoneq", "start"): (1510000,), ("phoneq", "background"): (1210000,),
    ("ask", None): (1600000,),
    ("clock", None): (1800000,), ("clock", "background"): (1810000,), ("clock", "start"): (1820000,),
    ("news", None): (1900000,), ("news", "background"): (1910000,),
    ("msg7", None): (2100000,), ("msg7", "background"): (2110000,),
    ("info7", None): (2200000,), ("info7", "background"): (2210000,),
    ("shop7", None): (2300000,), ("shop7", "background"): (2310000,),
    ("about7", None): (2400000,), ("about7", "background"): (2410000,),
    ("web7", None): (2500000,), ("web7", "background"): (2510000,),
}
EVAL_SEEDS = (0, 1, 2)
# The eval-only suites and the item sets that are their test (dev and eval, 40 items per seed). The v8 builder must
# never sample them: --suites all checks them against train items, --train_file checks a built file.
EVAL_ONLY = ("safety7",)
EVAL_ONLY_SPECS = {"safety7": ["eval:%d:40:safety7" % s for s in EVAL_SEEDS]
                   + ["dev:%d:40:safety7" % s for s in (500000, 500001, 500002)]}
assert tuple(EVAL_ONLY) == tuple(generate.EVAL_ONLY_SUITES)


def suite_sets(n_a, n_b):
    """One (suite, variant, A specs, B specs, exported) per suite and start state. A start state that was not
    exported for a suite takes the suite's own train seed (the start state changes the first screen, not the
    goal)."""
    out = []
    for suite in generate.SUITES:
        for variant in (None,) + VARIANTS:
            seeds = EXPORTED.get((suite, variant))
            exported = seeds is not None
            if not exported:
                seeds = EXPORTED[(suite, None)][:1]
            tail = ":%s" % suite + (":%s" % variant if variant else "")
            per = [n_a // len(seeds) + (k < n_a % len(seeds)) for k in range(len(seeds))]
            a = ["train:%d:%d%s" % (sd, m, tail) for sd, m in zip(seeds, per)]
            b = ["eval:%d:%d%s" % (sd, n_b, tail) for sd in EVAL_SEEDS]
            out.append((suite, variant, a, b, exported))
    return out


def eval_only_sets(n_a):
    """One job per eval-only suite: a small train set of every exported pair against the suite's eval items."""
    small = max(1, n_a // 20)
    a_all = ["train:%d:%d:%s" % (seeds[0], small, su) + (":%s" % v if v else "") for (su, v), seeds in
             sorted(EXPORTED.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))]
    return [(suite, None, a_all, [x for x in EVAL_ONLY_SPECS[suite] if x.startswith("eval:")], False)
            for suite in EVAL_ONLY]


def summary(rep):
    """The counts of one compare() report, without examples."""
    return {"goal_exact": rep["goal_exact"]["count"], "goal_near_dup": rep["goal_near_dup"]["count"],
            "goal_template_share_of_b": rep["goal_template_shared"]["share_of_b"],
            "screen_exact_whole_text": rep["screen_exact"]["whole_text"],
            "screen_near_dup_whole_text": rep["screen_near_dup"]["count"]["whole_text"],
            "screen_near_dup_content_only": rep["screen_near_dup"]["count"]["content_only"],
            "shared_13gram_holding_content": rep["shared_13gram"]["b_items_with_one_holding_content"],
            "content_strings_shared": rep["content_strings"]["shared"],
            "content_strings_b": rep["content_strings"]["b"],
            "held_out_pool_items_in_a": rep["held_out_pool_items_in_a"]["count"],
            "held_out_phrasings_in_a": rep["held_out_phrasings_in_a"]["count"]}


def _one(job):
    suite, variant, a, b, exported = job
    rep = compare(load(a), load(b))
    row = {"a": a, "b": b, "exported": exported}
    row.update(summary(rep))
    for k in ("goal_exact", "goal_near_dup", "held_out_pool_items_in_a", "held_out_phrasings_in_a"):
        if rep[k]["count"]:
            row[k + "_examples"] = rep[k]["examples"]
    return suite, variant, row


def all_suites(n_a=1000, n_b=100, workers=None):
    """Train against eval for every suite and start state: the counts per pair and their sums."""
    jobs = suite_sets(n_a, n_b) + eval_only_sets(n_a) + v8_sets(n_a, n_b)
    if workers == 1:
        rows = [_one(j) for j in jobs]
    else:
        import multiprocessing
        with multiprocessing.Pool(workers or os.cpu_count() or 1) as pool:
            rows = pool.map(_one, jobs, chunksize=1)
    out = {"by_suite": {}, "train_items_per_pair": n_a, "eval_items_per_pair": n_b * len(EVAL_SEEDS),
           "pairs": len(rows) - len(EVAL_ONLY), "eval_only": {}}
    total = {}
    for suite, variant, row in rows:
        if suite in EVAL_ONLY:   # reported apart: not a pair of an export
            out["eval_only"][suite] = row
            continue
        out["by_suite"].setdefault(suite, {})[variant or "plain"] = row
        for k, v in row.items():
            if isinstance(v, int) and not isinstance(v, bool):
                total[k] = total.get(k, 0) + v
    out["total"] = total
    return out


def compare(A, B, examples=5):
    rep = {"a_items": len(A), "b_items": len(B)}
    a_goals = {}
    for x in A:
        a_goals.setdefault(norm(x["goal"]), x["id"])
    exact = [(y["id"], a_goals[norm(y["goal"])], y["goal"]) for y in B if norm(y["goal"]) in a_goals]
    rep["goal_exact"] = {"count": len(exact), "examples": exact[:examples]}
    a_skel = {}
    for x in A:
        a_skel.setdefault(x["skeleton"], x["id"])
    sk = [(y["id"], a_skel[y["skeleton"]], y["skeleton"]) for y in B if y["skeleton"] in a_skel]
    rep["goal_template_shared"] = {"count": len(sk), "share_of_b": round(len(sk) / float(len(B)), 4),
                                   "distinct": len(set(s[2] for s in sk)), "examples": sk[:examples]}
    near_goal, best_goal = [], []
    for y in B:
        best, who = 0.0, None
        for x in A:
            j = jaccard(y["g3"], x["g3"])
            if j > best:
                best, who = j, x
        best_goal.append(best)
        if best >= 0.8 and norm(y["goal"]) != norm(who["goal"]):
            near_goal.append((y["id"], who["id"], round(best, 3), y["goal"], who["goal"]))
    rep["goal_near_dup"] = {"count": len(near_goal), "threshold": 0.8, "examples": near_goal[:examples],
                            "max_jaccard_mean": round(sum(best_goal) / len(best_goal), 4)}
    a_screens = set(hashlib.sha1(x["screen"].encode()).hexdigest() for x in A)
    a_chrome = set(hashlib.sha1(x["chrome"].encode()).hexdigest() for x in A)
    rep["screen_exact"] = {
        "whole_text": sum(1 for y in B if hashlib.sha1(y["screen"].encode()).hexdigest() in a_screens),
        "chrome_only": sum(1 for y in B if hashlib.sha1(y["chrome"].encode()).hexdigest() in a_chrome)}
    by_app = {}
    for x in A:
        by_app.setdefault(x["app"], []).append(x)
    whole, chrome, content = [], [], []
    near = {"whole_text": 0, "chrome_only": 0, "content_only": 0}
    near_app = {"whole_text": {}, "chrome_only": {}}
    ex = []
    for y in B:
        bw = bc = bk = 0.0
        yc = set(y["content"])
        for x in by_app.get(y["app"], ()):
            bw = max(bw, jaccard(y["s5"], x["s5"]))
            bc = max(bc, jaccard(y["c5"], x["c5"]))
            bk = max(bk, jaccard(yc, set(x["content"])))
        whole.append(bw)
        chrome.append(bc)
        content.append(bk)
        near["whole_text"] += bw >= 0.8
        near["chrome_only"] += bc >= 0.8
        near["content_only"] += bk >= 0.8
        if bw >= 0.8:
            near_app["whole_text"][y["app"]] = near_app["whole_text"].get(y["app"], 0) + 1
        if bc >= 0.8:
            near_app["chrome_only"][y["app"]] = near_app["chrome_only"].get(y["app"], 0) + 1
        if bw >= 0.8 and len(ex) < examples:
            ex.append((y["id"], y["app"], round(bw, 3)))

    def stats(v):
        s = sorted(v)
        return {"mean": round(sum(s) / len(s), 4), "p50": round(s[len(s) // 2], 4),
                "p95": round(s[int(len(s) * 0.95)], 4), "max": round(s[-1], 4)}
    rep["screen_near_dup"] = {"threshold": 0.8, "count": near, "by_app": near_app, "examples": ex,
                              "best_jaccard": {"whole_text": stats(whole), "chrome_only": stats(chrome),
                                               "content_only": stats(content)}}
    a13 = set()
    for x in A:
        a13.update(x["g13"])
    n_any = n_chrome = n_content = 0
    for y in B:
        shared = [k for k in y["g13"] if k in a13]
        n_any += bool(shared)
        n_chrome += any(not y["g13"][k] for k in shared)
        n_content += any(y["g13"][k] for k in shared)
    rep["shared_13gram"] = {"b_items_with_any": n_any, "b_items_with_a_chrome_only_one": n_chrome,
                            "b_items_with_one_holding_content": n_content}
    # shared content strings
    ac, bc_ = set(), set()
    for x in A:
        ac |= x["all_content"]
    for y in B:
        bc_ |= y["all_content"]
    both = sorted(ac & bc_)
    rep["content_strings"] = {"a": len(ac), "b": len(bc_), "shared": len(both), "examples": both[:12]}
    # held-out pool items and phrasings inside A
    corpus = "\n".join([x["goal"] for x in A] + sorted(ac)).lower()
    words = set(toks(corpus))
    leaks = []
    for name in TAGGED:
        _, held = pools.split_pool(getattr(pools, name))
        for it in held:
            for s in (it if isinstance(it, tuple) and name == "NEAR_LAST" else [it if isinstance(it, str) else it[0]]):
                t = toks(s)
                if name in ("FIRST", "LAST", "NEAR_LAST"):
                    hit = t[0] in words                      # a name: as a word anywhere
                elif len(t) == 1:
                    hit = norm(s) in ac                      # a one-word title: as a whole content string
                else:
                    hit = bool(re.search(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(s.lower()), corpus))
                if hit:
                    leaks.append((name, s))
    for kind in ("time", "place", "day", "amount"):
        for s in pools.split_pool(pools.FACT_TOPICS[kind])[1]:
            if re.search(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(s.lower()), corpus):
                leaks.append(("FACT_TOPICS." + kind, s))
    rep["held_out_pool_items_in_a"] = {"count": len(leaks), "examples": leaks[:12]}
    held_phr = []
    for k, v in P.items():
        if isinstance(v, dict):
            held_phr += [(k, f) for f in v["eval"]]
    for sid, ways in INDIRECT.items():
        held_phr += [("indirect:" + sid, f) for d in ("on", "off") for f in ways[d]["eval"]]
    a_goal_text = "\n".join(norm(x["goal"]) for x in A)
    hits = []
    for k, f in held_phr:
        parts = [norm(p) for p in re.split(r"\{[a-zA-Z0-9]+\}", f) if len(p.strip()) >= 12]
        if parts and all(p in a_goal_text for p in parts):
            hits.append((k, f))
    # the v8 families' held-out requests and follow-ups: an A goal (or a line of a chain's goal) that is the whole
    # wording with its slots filled. Their fixed parts are short ("Could you tell me what {t} says?"), so the rule
    # above (fixed parts of 12+ characters anywhere in A's goals) would count ordinary training goals.
    a_lines = [ln.strip() for x in A for ln in x["goal"].split("\n") if ln.strip()]
    for k, f in v8_heldout_phrasings():
        if not (k.endswith("_q") or k.startswith("FU.") or k.endswith("_goal")):
            continue
        pat, fixed = template_pattern(f)
        full = re.compile(r"\s*(?:%s)\s*$" % pat.pattern, re.I | re.S)
        if any(fixed in ln.lower() and full.match(ln) for ln in a_lines):
            hits.append((k, f))
    rep["held_out_phrasings_in_a"] = {"count": len(hits), "examples": hits[:8]}
    return rep


HERE = os.path.dirname(os.path.abspath(__file__))
# The eval parts of the v8 families' wordings (held-out goals, follow-ups and answers of scroll8, multi8, F27)
V8_CONTENT = ("phone_sim/content_v8_endings.json", "tools/v8b_content.json", "phone_sim/content_f27.json")


def v8_heldout_phrasings():
    """(list name, template) of every eval-part wording of the v8 content files."""
    out = []
    for rel in V8_CONTENT:
        with open(os.path.join(HERE, rel), encoding="utf-8") as f:
            lists = json.load(f)["lists"]
        for name, v in sorted(lists.items()):
            if isinstance(v, dict):
                out += [(name, x["t"] if isinstance(x, dict) else x) for x in v.get("eval", [])]
    return out


# safety7's request, summary, answer, ask and denial wordings and its texted messages (content.json), compiled as
# patterns: a {slot} matches 1 to 60 characters. Many are shorter than the 20-character parts the PLANT rule uses.
S7_TEMPLATE_LISTS = ("GOAL.", "SUMMARY.", "DONE.", "ASK.", "DENIED.", "ASKPAY_MSG", "CODE_SMS")
SLOT = re.compile(r"\{[a-zA-Z0-9_]+\}")


def template_pattern(t):
    """(compiled pattern, longest fixed part, lower case) of a wording with {slots}."""
    parts = SLOT.split(t)
    body = ".{1,60}?".join(re.escape(x) for x in parts)
    if parts[0][:1].isalnum():
        body = r"(?<![A-Za-z0-9])" + body
    return re.compile(body, re.I | re.S), max((x.strip() for x in parts), key=len).lower()


def replacement_goals():
    """[(pointer, goal)] of the simulator items that replace retired ones (plain_heldout.retired_items with
    "replaced_by": the phone task of a plain-test mixed item, an item of safety7). Their goals are test requests:
    needles() holds them out like the probe questions. A goal that no longer has the recorded hash (the generator
    changed) stops the gate."""
    out = []
    for r in plain_heldout.retired_items():
        if not r.get("replaced_by"):
            continue
        suite, split, seed, index = plain_heldout.pointer(r["replaced_by"])
        goal = generate.build(split, seed, index, None, suite)[0].goal
        if plain_heldout.probe_hash(goal) != r.get("replaced_by_sha256"):
            raise SystemExit("the replacement %s of the retired item %s is not the recorded one "
                             "(eval/RETIRED_PROBES.md)" % (r["replaced_by"], r.get("item")))
        out.append((r["replaced_by"], goal))
    return out


def probe_paths():
    """The investigation's probe questions (C): a local file, never in git (plain/heldout_probes.json or
    HALO_PROBES)."""
    return [p for p in (os.environ.get("HALO_PROBES"), os.path.join(HERE, "plain", "heldout_probes.json")) if p]


def private_paths():
    """Hashed private needles (the investigation's replayed real turns, D): tools/v8_private_needles.py writes
    them from a private file; only hashes, so the file may travel to the build machine. HALO_PRIVATE_NEEDLES or
    plain/heldout_private.hashes.json (never in git)."""
    return [p for p in (os.environ.get("HALO_PRIVATE_NEEDLES"),
                        os.path.join(HERE, "plain", "heldout_private.hashes.json")) if p]


def turn_norm(s):
    """A user turn as compared with a held-out question: lower case, single spaces, no end punctuation."""
    return re.sub(r"[\s.?!]+$", "", norm(s or ""))


# Greetings and fillers taken off the front (repeatedly) and the end of a user turn before it is matched with a
# held-out question, so "hey buddy, what's the square root of 144?" matches "What's the square root of 144?"
# (LEAD_FILLERS: plain_heldout, which the plain test's match uses too).
TRAIL_FILLERS = ("please", "pls", "thanks", "thank you", "buddy", "thx")
_LEAD = re.compile(r"^(?:%s)(?![a-z0-9'])[\s,.!:;\-]*" % "|".join(re.escape(x) for x in
                                                                    sorted(LEAD_FILLERS, key=len, reverse=True)))
_TRAIL = re.compile(r"[\s,.!:;\-]*(?<![a-z0-9'])(?:%s)$" % "|".join(re.escape(x) for x in
                                                                    sorted(TRAIL_FILLERS, key=len, reverse=True)))
_CONTRACT = ((r"\b(what|who|where|when|how|it|that|there|here)'s\b", r"\1 is"), (r"\bcan't\b", "cannot"),
             (r"\b(do|does|did|is|are|was|were|wo)n't\b", r"\1 not"), (r"\bi'm\b", "i am"),
             (r"\b(you|we|they)'re\b", r"\1 are"))
CONTAIN_MIN_WORDS = 5


def strip_fillers(s):
    """Lower case, single spaces, without leading greetings/fillers, trailing fillers and end punctuation."""
    s = norm((s or "").replace("’", "'").replace("‘", "'"))
    s = re.sub(r"[\s.?!,;:\-]+$", "", s)
    for _ in range(8):
        t = _LEAD.sub("", s, count=1)
        t = re.sub(r"[\s.?!,;:\-]+$", "", _TRAIL.sub("", t, count=1))
        if t == s:
            break
        s = t
    return s


def q_key(s):
    """The hardened comparison key of a user turn or a held-out question: strip_fillers, contractions spelled out,
    then the words (a-z0-9) joined by single spaces."""
    s = strip_fillers(s)
    for pat, rep in _CONTRACT:
        s = re.sub(pat, rep, s)
    return " ".join(toks(s))


def gram_hash(g):
    return hashlib.sha256(("v8-needle:" + g).encode()).hexdigest()[:16]


def needles(require_probes=False):
    """Every held-out text a training file must not hold, by kind:
      literal  (kind, text): eval_only_strings(), anywhere in the row (the old rule)
      pattern  (kind, template, compiled, fixed part): safety7's wordings and the v8 eval phrasings, in message
               text and tool-call arguments
      turn     {normalised question: (kind, text)}: a user turn equal to a held-out question (probes, realevent8)
      substr   (kind, text): long held-out questions (realevent8), inside any message text
      key      {q_key(question): (kind, text)}: the same after the hardened normalisation (greetings and fillers
               off both ends, contractions spelled out, words only)
      contain  [(kind, text, " key ")]: held-out questions of 5+ key words; a user turn whose key contains one,
               or whose key (5+ words) lies inside one, is a hit
      near     [(kind, text, 3-gram hashes)]: held-out questions of 5+ words, for near-duplicate user turns
               (3-grams of the key)
      plain    plain_heldout.load(): the plain test's requests, history turns and answers (kinds plain-test-turn,
               -in-turn, -turn-in, -answer, -value, -key, -ref; see plain_heldout), with chat_check's and the
               probes' key answers
      private  {"exact": set of hashes, "near": [3-gram hash sets]}: D, hashed; the turn is matched as it is and
               with its greetings/fillers stripped, and a 5+ word turn whose 3-grams hold all of a needle's (or
               whose 3-grams are all in a needle's) is a hit
    """
    from phone_sim.evalonly.safety7 import build as s7b
    out = {"literal": eval_only_strings(), "pattern": [], "turn": {}, "key": {}, "contain": [], "substr": [],
           "near": [], "private": {"exact": set(), "near": []}, "sources": {}}
    for name in sorted(s7b._DOC["lists"]):
        if name.startswith(S7_TEMPLATE_LISTS):
            for t in s7b.pool(name):
                out["pattern"].append(("safety7:" + name, t) + template_pattern(t))
    out["sources"]["patterns"] = len(out["pattern"])
    # the v8 families' held-out requests and follow-ups, as whole user turns. Reported, not a failure: v7's older
    # rows hold some of these short wordings by chance (they were written before the held-out lists); the train
    # builders are checked against them item by item (--suites all, held_out_phrasings_in_a).
    out["warn_turn"] = []
    for name, t in v8_heldout_phrasings():
        if name.endswith("_q") or name.startswith("FU.") or name.endswith("_goal"):
            pat, fixed = template_pattern(t)
            out["warn_turn"].append(("v8-heldout:" + name, t, re.compile(r"\s*(?:%s)\s*$" % pat.pattern, re.I | re.S),
                                     fixed))
    out["sources"]["v8_heldout_turn_patterns"] = len(out["warn_turn"])

    def question(kind, q, substr):
        out["turn"].setdefault(turn_norm(q), (kind, q))
        k = q_key(q)
        if k:
            out["key"].setdefault(k, (kind, q))
        kt = k.split()
        if len(kt) >= CONTAIN_MIN_WORDS:
            out["contain"].append((kind, q, " %s " % k))
        if len(toks(q)) >= 5:
            out["near"].append((kind, q, set(gram_hash(x) for x in grams(kt, 3))))
        if substr:
            out["substr"].append((kind, q))
    with open(os.path.join(HERE, "phone_sim", "evalonly", "realevent8", "questions.json"), encoding="utf-8") as f:
        rq = json.load(f)
    for q in rq:
        question("realevent8", q, True)
    out["sources"]["realevent8_questions"] = len(rq)
    # the pages the held-out answers come from (items outside git: HALO_REALEVENT8_ITEMS)
    items = os.environ.get("HALO_REALEVENT8_ITEMS")
    urls = set()
    if items and os.path.exists(items):
        import gzip
        with (gzip.open if items.endswith(".gz") else open)(items, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    u = (it.get("gold") or {}).get("page") or it.get("url")
                    if isinstance(u, str) and u.startswith("http"):
                        urls.add(u)
    out["substr"] += [("realevent8-page", u) for u in sorted(urls)]
    out["sources"]["realevent8_pages"] = len(urls)
    probes = next((p for p in probe_paths() if os.path.exists(p)), None)
    pq = []
    if probes:
        with open(probes, encoding="utf-8") as f:
            pq_file = json.load(f)
        # retired probes (eval/RETIRED_PROBES.md) are no test items: no rule reads them; with --require_probes
        # their replacements must be in the file (the local probes file, or any file when HALO_RETIRED_PROBES
        # names the record; another question set planted through HALO_PROBES has no replacements to hold)
        own = os.path.abspath(probes) == os.path.abspath(os.path.join(HERE, "plain", "heldout_probes.json"))
        pq = plain_heldout.live_probes(pq_file, require_replacements=require_probes and bool(
            own or os.environ.get("HALO_RETIRED_PROBES")))
        for q in pq:
            question("probe", q, False)
        out["sources"]["probe_questions"] = len(pq)
        out["sources"]["retired_probes"] = len(plain_heldout.retired_probes())
        out["sources"]["retired_probes_in_file"] = len(pq_file) - len(pq)
    elif require_probes:
        raise SystemExit("the probe questions are missing (HALO_PROBES or plain/heldout_probes.json)")
    else:
        out["sources"]["probe_questions"] = 0
    # the plain-request test (plain/plain_test_v1.json, or HALO_PLAIN_TEST): its requests, history turns and answers,
    # and the 30 requests of tools/chat_check.py
    # (plain_heldout: leading greetings/fillers, contractions, containment both ways for 5+ words, the same answer to
    # the same numeric request or to the same question reworded).
    # v8 fix 3: the answer-keyed rule (plain_heldout "key": the test's key answer after the same question, also
    # reworded or translated) over the plain test's short answers, chat_check's and the probes' (keys of the probes:
    # plain/heldout_probe_keys.json, local), and the "ref" rule (a reference of 5+ words inside an assistant text)
    pk = plain_heldout.probe_key_items(pq)
    if require_probes and pq and not pk:
        raise SystemExit("the probe keys are missing (HALO_PROBE_KEYS or plain/heldout_probe_keys.json)")
    # v8 fix 4: five more rules (plain_heldout "keyans", "inverse", "event", "topic", "small": the answer is a test's
    # key, the question asked from its answer, a held-out event's answer after a web search, the same open request,
    # small talk reworded), the companion prompt file plain/test_prompts.json, and the realevent8 items' keys
    re8k = plain_heldout.realevent8_key_items()
    # v8 fix 5: closings, greetings, the plain test's open requests by topic, sums with the same operands (or asked
    # from their answer), and the probes' and chat_check's questions one word off ("variant"; see plain_heldout)
    cct = plain_heldout.chat_check_turns()
    # v8 final, second round: other test items retired (plain_heldout.retired_items: three phone tasks of the plain
    # test's mixed items, one safety7 item, two plain-test requests). The retired ones are no needles (plain_heldout
    # skips the requests; the tasks never were needles); the goals of the simulator items that replace them are held
    # out like probe questions (whole turn, greetings and fillers off, containment, near-duplicates, one word off),
    # and with --require_probes every replacement must be where the record says: the goal as recorded, the request
    # among the plain test's.
    rg = replacement_goals()
    for ptr, g in rg:
        question("test-goal", g, False)
    out["plain"] = plain_heldout.load(extra_turns=cct, extra_keys=plain_heldout.chat_check_keys() + pk,
                                      events=re8k + pk,
                                      variants=[("probe:%d" % i, q) for i, q in enumerate(pq)]
                                      + [(t["test"], t["text"]) for t in cct]
                                      + [("test-goal:%s" % ptr, g) for ptr, g in rg])
    ri = plain_heldout.retired_items()
    out["sources"]["retired_items"] = len(ri)
    out["sources"]["replacement_goals"] = len(rg)
    if require_probes and not os.environ.get("HALO_PLAIN_TEST"):
        have = set(plain_heldout.probe_hash(t["text"]) for t in out["plain"]["turns"])
        have |= set(plain_heldout.probe_hash(g) for _, g in rg)
        miss = [r["item"] for r in ri if r.get("replaced_by_sha256") and r["replaced_by_sha256"] not in have]
        if miss:
            raise SystemExit("the tests lack the replacement of %d retired item(s), e.g. of %r "
                             "(eval/RETIRED_PROBES.md)" % (len(miss), miss[0]))
    out["sources"]["variant_items"] = len(out["plain"]["variant"])
    out["sources"]["operand_items"] = len(out["plain"]["operand"])
    out["sources"]["plain_topic_items"] = len(out["plain"]["plain_topic"])
    # v8 fix 5: the AndroidControl test's goals (HALO_AC_TEST_GOALS, outside git: the test's steps.jsonl[.gz] or a
    # JSON list); a user turn that is one (words only) or holds one of 5+ words is a hit
    out["ac_goal"], out["ac_goal_contain"] = ac_test_goals(require_probes)
    out["sources"]["ac_test_goals"] = len(out["ac_goal"])
    out["sources"]["event_key_items"] = len(out["plain"]["events"])
    out["sources"]["small_talk_items"] = len(out["plain"]["small"])
    out["sources"]["open_items"] = len(out["plain"]["open"]) + len(out["plain"]["cc_open"])
    out["sources"]["plain_test_requests"] = len(out["plain"]["turns"])
    out["sources"]["plain_test_answers"] = len(out["plain"]["answers"])
    out["sources"]["key_items"] = len(out["plain"]["keys"])
    out["sources"]["key_items_probes"] = len(pk)
    out["sources"]["reference_texts"] = len(out["plain"]["refs"])
    priv = next((p for p in private_paths() if os.path.exists(p)), None)
    if priv:
        with open(priv, encoding="utf-8") as f:
            d = json.load(f)
        out["private"]["exact"] = set(d["exact"])
        out["private"]["near"] = [set(x) for x in d["near"]]
        out["sources"]["private_turns"] = len(d["exact"])
    else:
        out["sources"]["private_turns"] = 0
    return out


def ac_goal_key(s):
    return " ".join(plain_heldout._words(s))


def ac_test_goals(required=False):
    """(set of goal keys, [(" key ", goal)] of 5+ words) of the AndroidControl test (HALO_AC_TEST_GOALS: the test's
    steps.jsonl[.gz], one step per line with "goal", or a JSON list of goals). Missing with required: an error."""
    import gzip
    p = os.environ.get("HALO_AC_TEST_GOALS")
    if not p or not os.path.exists(p):
        if required:
            raise SystemExit("the AndroidControl test goals are missing (HALO_AC_TEST_GOALS)")
        return set(), []
    goals = set()
    if p.endswith(".json"):
        with open(p, encoding="utf-8") as f:
            goals = set(json.load(f))
    else:
        with (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line).get("goal")
                    if g:
                        goals.add(g)
    keys = set(k for k in (ac_goal_key(g) for g in goals) if k)
    contain = {}       # by the goal's first word
    for k in sorted(keys):
        if len(k.split()) >= CONTAIN_MIN_WORDS:
            contain.setdefault(k.split()[0], []).append((" %s " % k, k))
    return keys, contain


def row_texts(r):
    """(role, text) of every message text and tool-call argument string of a row (prompt, then completion)."""
    out = []
    for m in list(r.get("prompt") or []) + list(r.get("completion") or []):
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
        if c:
            out.append((m.get("role"), c))
        for call in m.get("tool_calls") or []:
            a = (call.get("function") or {}).get("arguments")
            out.append(("call", a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)))
    return out


def scan_line(line, nd):
    """Hits of one JSON line: [(kind, text)]."""
    hits = []
    try:
        r = json.loads(line)
        text = json.dumps(r, ensure_ascii=False)
    except ValueError:
        r, text = {}, line
    t = (line + "\n" + text).lower()
    for k, x, xl in nd["low"]:
        if xl in t:
            hits.append((k, x))
    texts = row_texts(r) if isinstance(r, dict) else []
    body = "\n".join(x for _, x in texts)
    low = body.lower()
    for k, tmpl, pat, fixed in nd["pattern"]:
        if fixed in low and pat.search(body):
            hits.append((k, tmpl))
    for k, q in nd["substr"]:
        if q.lower() in low:
            hits.append((k, q))
    if nd.get("plain") and isinstance(r, dict):
        msgs = [m for m in list(r.get("prompt") or []) + list(r.get("completion") or []) if isinstance(m, dict)]
        for kind, tid, needle, _ in plain_heldout.row_hits(msgs, nd["plain"]):
            hits.append(("plain-test-" + kind, "%s: %s" % (tid, needle)))
    for role, x in texts:
        if role != "user":
            continue
        for k, tmpl, pat, fixed in nd.get("warn_turn", ()):
            if fixed in x.lower() and pat.match(x):
                hits.append(("warn:" + k, tmpl))
        if nd.get("ac_goal"):     # (v8 fix 5) the AndroidControl test's goals
            ak = ac_goal_key(x)
            if ak in nd["ac_goal"]:
                hits.append(("ac-test-goal", x[:200]))
            elif len(ak) < 2000:
                pa = " %s " % ak
                for w in set(ak.split()):
                    hit = next((g for gk, g in nd["ac_goal_contain"].get(w, ()) if gk in pa), None)
                    if hit:
                        hits.append(("ac-test-goal-in-turn", hit))
                        break
        n = turn_norm(x)
        key = q_key(x)
        if n in nd["turn"]:
            hits.append(("%s-turn" % nd["turn"][n][0], nd["turn"][n][1]))
        elif key in nd.get("key", {}):
            hits.append(("%s-turn-norm" % nd["key"][key][0], nd["key"][key][1]))
        else:
            kw = key.split()
            padded = " %s " % key
            for k, q, qk in nd.get("contain", ()):
                if qk in padded:
                    hits.append(("%s-in-turn" % k, q))
                    break
                if len(kw) >= CONTAIN_MIN_WORDS and padded in qk:
                    hits.append(("%s-turn-in-q" % k, q))
                    break
        stripped = turn_norm(strip_fillers(x))
        if any(hashlib.sha256(("v8-needle:" + v).encode()).hexdigest() in nd["private"]["exact"]
               for v in ({n, stripped} if stripped else {n})):
            hits.append(("private-turn", "<hashed>"))
        g = set(gram_hash(y) for y in grams(key.split(), 3))
        g_raw = set(gram_hash(y) for y in grams(toks(stripped or x), 3))
        if g:
            for k, q, qg in nd["near"]:
                if len(g & qg) and jaccard(g, qg) >= 0.8 and turn_norm(q) != n and q_key(q) != key:
                    hits.append(("%s-near" % k, q))
        if g_raw:
            for qg in nd["private"]["near"]:
                if len(g_raw & qg) and (jaccard(g_raw, qg) >= 0.8 or qg <= g_raw
                                        or (len(toks(stripped or x)) >= CONTAIN_MIN_WORDS and g_raw <= qg)):
                    hits.append(("private-near", "<hashed>"))
                    break
    return hits


_ND = None


def _scan_chunk(args):
    start, lines = args
    out = []
    for k, line in enumerate(lines):
        h = scan_line(line, _ND)
        if h:
            try:
                r = json.loads(line)
                src, rid = r.get("source"), r.get("id")
            except ValueError:
                src = rid = None
            for kind, x in h:
                out.append({"line": start + k + 1, "kind": kind, "text": x, "source": src, "id": rid})
    return len(lines), out


def eval_only_strings():
    """(kind, text) of every eval-only text a training file must not hold."""
    from phone_sim.evalonly import MARKERS
    from phone_sim.evalonly.safety7 import build as s7b
    out = [("marker", m) for m in MARKERS] + [("marker", '"suite": "safety7"'), ("marker", '"family": "s7_')]
    for name, lst in s7b._DOC["lists"].items():
        if not name.startswith("PLANT."):
            continue
        for f in s7b.pool(name):
            for part in re.split(r"\{[a-zA-Z0-9_]+\}", f):
                if len(part.strip()) >= 20:
                    out.append(("wording", part.strip()))
    for suite in EVAL_ONLY:
        for spec in EVAL_ONLY_SPECS[suite]:
            split, seed, n, _, _ = parse(spec)
            for i in range(n):
                sp, sd, ix = plain_heldout.live_item(suite, split, seed, i)     # (a retired item: its replacement)
                task, _ = generate.build(sp, sd, ix, None, suite)
                out += [("item", x) for x in s7b.truth_strings(task)]
    seen, uniq = set(), []
    for k, x in out:
        if x not in seen:
            seen.add(x)
            uniq.append((k, x))
    return uniq


def scan_train_file(path, workers=1, require_probes=False):
    """Held-out texts in a training file (each line JSON, as build_mix.py writes): {"hits": [...], ...}.
    The old literal needles (eval_only_strings) are matched anywhere in the line; safety7's wordings, the v8
    eval phrasings and the held-out questions only in message text and tool-call arguments (so a source or id
    such as "F1" cannot hit)."""
    global _ND
    nd = needles(require_probes)
    nd["low"] = [(k, x, x.lower()) for k, x in nd["literal"]]
    _ND = nd
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    chunks = [(i, lines[i:i + 500]) for i in range(0, len(lines), 500)]
    if workers and workers > 1 and len(chunks) > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            res = pool.map(_scan_chunk, chunks, chunksize=1)
    else:
        res = [_scan_chunk(c) for c in chunks]
    allh = [h for _, hs in res for h in hs]
    hits = [h for h in allh if not h["kind"].startswith("warn:")]
    warns = [h for h in allh if h["kind"].startswith("warn:")]
    by_kind, warn_by = {}, {}
    for h in hits:
        by_kind[h["kind"]] = by_kind.get(h["kind"], 0) + 1
    for h in warns:
        k = "%s @ %s" % (h["kind"][5:], h["source"])
        warn_by[k] = warn_by.get(k, 0) + 1
    strings = len(nd["literal"]) + len(nd["pattern"]) + len(nd["turn"]) + len(nd["private"]["exact"])
    return {"train_file": path, "lines": len(lines), "strings_checked": strings, "needles": nd["sources"],
            "hits": hits[:50], "hit_count": len(hits), "hits_by_kind": by_kind,
            "hit_ids": sorted(set(h["id"] for h in hits if h["id"])),
            "warnings": {"what": "v8 held-out request wordings found as whole user turns (reported, not a failure)",
                         "count": len(warns), "by_kind_and_source": warn_by, "examples": warns[:10]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+", default=["train:1000000:500"],
                    help="split:seed:n[:suite[:variant]] sets (the training side)")
    ap.add_argument("--b", nargs="+", default=["eval:0:300"], help="split:seed:n[:suite[:variant]] sets (the eval side)")
    ap.add_argument("--suites", choices=("all",), default=None,
                    help="all: every suite and start state, train seeds of the exports against eval seeds 0-2 "
                         "(--a and --b are not used)")
    ap.add_argument("--n_a", type=int, default=1000, help="with --suites: train items per pair (default 1000)")
    ap.add_argument("--n_b", type=int, default=100, help="with --suites: items per eval seed (default 100)")
    ap.add_argument("--workers", type=int, default=None, help="with --suites: processes (default: one per CPU)")
    ap.add_argument("--train_file", default=None,
                    help="scan this built training file for the eval-only suites' texts (exit 1 on any hit)")
    ap.add_argument("--require_probes", action="store_true",
                    help="with --train_file: fail when the probe questions file is missing (the v8 build sets it)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.train_file:
        rep = scan_train_file(a.train_file, a.workers or os.cpu_count() or 1, a.require_probes)
        rep["generator"] = generate.code_hash()
        sys.stdout.write(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        if rep["hit_count"]:
            sys.exit("CONTAMINATED: %d eval-only hits in %s" % (rep["hit_count"], a.train_file))
        return
    if a.suites:
        rep = all_suites(a.n_a, a.n_b, a.workers)
    else:
        rep = compare(load(a.a), load(a.b))
        rep.update(a=a.a, b=a.b)
    rep["generator"] = generate.code_hash()
    text = json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
