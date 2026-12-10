#!/usr/bin/env python3
"""phone-mix-v8, family (a) on the AndroidControl side: A1 (the cut rows that end on a scroll, to drop by exact id)
and A4/A5 (step rows for the short last-assistant-only stage 2). (the v8 design notes, section 2; they are not in this repository).

  python tools/build_v8_ac_endings.py --mix V7/train.jsonl --steps AC/train/steps.jsonl \
      --episodes AC/train/episodes.jsonl --out DIR [--tokenizer google/gemma-4-E2B-it] [--workers 20]

The last action of a history is its last tool call other than phone_read_screen and phone_confirm; type_text
counts as "type" (with or without submit), phone_swipe as "scroll" (the design's definition, finalans/verify/t1.py).

A1  v7 rows `androidcontrol:<episode_id>` that were cut (the conversation ends on a tool call, not a report) and
    whose last action is a scroll: they train a last scroll with nothing after it. Written as exact ids
    (a1_drop_ids.txt); merge_mix must drop by exact id, never by prefix.
A4  The AC finals of complete episodes after a scroll or a type whose final report the filling step marked
    `done` (the screen shows the result): history up to the last read, the report as the completion.
A5  As many continuation steps from complete episodes: after scroll+read whose gold is another scroll (as many
    as A4's after-scroll finals) or a tap (--taps, 300); after type+read whose gold is an action (as many as
    A4's after-type finals). Sampled with --seed after the token gate, so the length drops can't skew the ratio.

Every row over --max_tokens (15,500) under the model's chat template is dropped before sampling (with
--tokenizer; without it a length estimate of chars/3.0 is used and the output says so).
Writes a1_drop_ids.txt, a4_ac_final.jsonl, a5_ac_cont.jsonl (step rows: prompt, completion, tools and the
episode's metadata, family AC-final / AC-cont, prev_action, gold, final_status, writer) and stats.json.
"""
import argparse
import collections
import json
import os
import random
import sys

READS = ("phone_read_screen", "phone_confirm")


def _args(c):
    a = c["function"].get("arguments")
    if isinstance(a, str):
        try:
            return json.loads(a) if a.strip() else {}
        except ValueError:
            return {}
    return a or {}


def act_name(call):
    n = call["function"]["name"]
    if n in READS:
        return None
    s = n.replace("phone_", "")
    if s == "type_text":
        return "type"
    if s in ("scroll", "swipe"):
        return "scroll"
    return s


def last_action(msgs):
    last = "none"
    for m in msgs:
        for c in m.get("tool_calls") or []:
            a = act_name(c)
            if a:
                last = a
    return last


def ends_on_read(msgs):
    """The history ends with the result of a phone_read_screen call."""
    if not msgs or msgs[-1]["role"] != "tool":
        return False
    for m in reversed(msgs[:-1]):
        if m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            return bool(calls) and calls[-1]["function"]["name"] == "phone_read_screen"
    return False


def gold_kind(completion):
    m = completion[0]
    calls = m.get("tool_calls") or []
    if not calls:
        return "answer"
    return act_name(calls[0]) or calls[0]["function"]["name"].replace("phone_", "")


# ------------------------------------------------------------------ token gate

_TOK = None


def _init(path):
    global _TOK
    if path:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(path)


def _as_mappings(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=_args(c))) for c in m["tool_calls"]]
        out.append(m)
    return out


def n_tokens(line):
    r = json.loads(line)
    msgs = list(r["prompt"]) + list(r.get("completion") or [])
    tools = r.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools) if tools.strip() else None
    if _TOK is None:
        return int(len(json.dumps(msgs, ensure_ascii=False)) / 3.0 + len(json.dumps(tools or [])) / 3.0)
    text = _TOK.apply_chat_template(_as_mappings(msgs), tools=tools, tokenize=False)
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


# ------------------------------------------------------------------ main

def a1(mix_path):
    ids, ends = [], collections.Counter()
    with open(mix_path, encoding="utf-8") as f:
        for line in f:
            if '"androidcontrol:' not in line[-200:] and '"source": "androidcontrol"' not in line:
                continue
            r = json.loads(line)
            if not r["id"].startswith("androidcontrol:"):
                continue
            msgs = r["prompt"]
            cut = msgs[-1]["role"] == "assistant" and bool(msgs[-1].get("tool_calls"))
            la = last_action(msgs)
            ends[("cut" if cut else "complete", la)] += 1
            if cut and la == "scroll":
                ids.append(r["id"])
    return ids, ends


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", required=True, help="phone-mix-v7 train.jsonl")
    ap.add_argument("--steps", required=True, help="AndroidControl v1_filled train steps.jsonl")
    ap.add_argument("--episodes", required=True, help="AndroidControl v1_filled train episodes.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=15500)
    ap.add_argument("--taps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    stats = {"tokenizer": a.tokenizer or "estimate chars/3.0", "max_tokens": a.max_tokens, "seed": a.seed}

    ids, ends = a1(a.mix)
    with open(os.path.join(a.out, "a1_drop_ids.txt"), "w") as f:
        f.writelines(i + "\n" for i in sorted(ids, key=lambda x: int(x.split(":")[1])))
    stats["a1_drop"] = len(ids)
    stats["v7_ac_rows_by_ending"] = {"%s|%s" % k: v for k, v in sorted(ends.items())}
    print("A1", len(ids), file=sys.stderr)

    status, writer = {}, {}
    with open(a.episodes, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            status[r["episode_id"]] = r.get("final_status")
    pools = collections.defaultdict(list)       # key -> [(episode_id, step, line)]
    seen = collections.Counter()
    with open(a.steps, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "train" or not r.get("complete") or r.get("turn") == "confirm":
                continue
            msgs = r["prompt"]
            if not ends_on_read(msgs):
                continue
            prev = last_action(msgs)
            if prev not in ("scroll", "type"):
                continue
            g = gold_kind(r["completion"])
            if r["turn"] == "final":
                st = w = None
                for t in r.get("texts") or []:
                    if t.get("text") == "final_report":
                        st, w = t.get("status"), t.get("model")
                st = st or status.get(r["episode_id"])
                seen["final|%s|%s" % (prev, st)] += 1
                if st != "done":
                    continue
                key = "final|" + prev
                extra = {"family": "AC-final", "final_status": st, "writer": w}
            else:
                seen["action|%s|%s" % (prev, g)] += 1
                if g == "answer":
                    continue
                if prev == "scroll" and g not in ("scroll", "tap"):
                    continue
                key = "cont|%s|%s" % (prev, g if prev == "scroll" else "action")
                extra = {"family": "AC-cont"}
            row = {"prompt": msgs, "completion": r["completion"], "tools": r["tools"], "source": "androidcontrol",
                   "episode_id": r["episode_id"], "split": "train", "step": r.get("step"), "turn": r["turn"],
                   "goal": r.get("goal"), "complete": True, "prev_action": prev, "gold": g}
            row.update(extra)
            pools[key].append((r["episode_id"], r.get("step") or 0, json.dumps(row, ensure_ascii=False)))
    stats["candidates_before_gate"] = {k: len(v) for k, v in sorted(pools.items())}
    stats["steps_seen_after_scroll_or_type_read"] = dict(sorted(seen.items()))

    # token gate
    from multiprocessing import Pool
    order = [(k, i) for k in sorted(pools) for i in range(len(pools[k]))]
    lines = [pools[k][i][2] for k, i in order]
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as p:
        lens = p.map(n_tokens, lines, chunksize=16)
    gated = collections.defaultdict(list)
    dropped = collections.Counter()
    for (k, i), n in zip(order, lens):
        if n > a.max_tokens:
            dropped[k] += 1
            continue
        e, s, l = pools[k][i]
        gated[k].append((e, s, l, n))
    stats["dropped_over_tokens"] = dict(dropped)
    stats["candidates_after_gate"] = {k: len(v) for k, v in sorted(gated.items())}

    rng = random.Random(a.seed)
    fin_s, fin_t = gated["final|scroll"], gated["final|type"]
    want = {"cont|scroll|scroll": len(fin_s), "cont|scroll|tap": a.taps, "cont|type|action": len(fin_t)}
    a5 = []
    for k in sorted(want):
        pool = sorted(gated[k])
        if len(pool) < want[k]:
            stats.setdefault("short", {})[k] = [len(pool), want[k]]
        a5 += rng.sample(pool, min(want[k], len(pool)))
    a4 = sorted(fin_s + fin_t)
    a5.sort()
    for name, rows in (("a4_ac_final.jsonl", a4), ("a5_ac_cont.jsonl", a5)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8") as f:
            for e, s, l, n in rows:
                r = json.loads(l)
                r["tokens"] = n
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = lambda rows: collections.Counter("%s|%s" % (json.loads(l)["prev_action"], json.loads(l)["gold"])
                                           for _, _, l, _ in rows)
    stats["a4"] = {"rows": len(a4), "by": dict(cnt(a4)), "tokens": sum(x[3] for x in a4)}
    stats["a5"] = {"rows": len(a5), "by": dict(cnt(a5)), "tokens": sum(x[3] for x in a5)}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1, sort_keys=True)
    print(json.dumps(stats, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
