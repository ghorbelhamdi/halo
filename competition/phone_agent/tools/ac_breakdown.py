#!/usr/bin/env python3
"""The AndroidControl test split by the step's last recorded action: the measures of the v8 design's section 2
(family (a), the final answer after a scroll or a type). Reads ac_eval.py's data and result files, asks no model.

  python tools/ac_breakdown.py --data out/ac-test-v1/steps.jsonl.gz --status STATUS \
      --run base=DIR_OR_FILE --run v7=... --run v8s1=... [--out FILE.json]

STATUS: the reference status of each test episode's final report (done, partly, not_shown): the test chain's
episodes.jsonl files (`final_status` per `episode_id`; give several with commas) or a JSON object
{episode_id: status}. A run is ac_eval.py's output folder (its ac_results.jsonl) or that file itself.

The last action of a step is the history's last tool call other than phone_read_screen and phone_confirm (type_text
with submit counts as type+enter, phone_swipe as a scroll). Measures per run:
  finals_after_scroll_done     finals after a scroll whose reference status is done (gate: >= 70 of 103)
  finals_after_scroll_other    the other finals after a scroll (partly, not_shown)
  continue_scroll              the steps after a scroll whose recorded action is another scroll: 413 steps here (the
                               design's 404 was counted another way); strict `ok` (v7: 339; the design's "about 360"
                               is the tool match, continue_scroll_tool: v7 360)
  finals_after_type_enter      finals after type+enter (gate: >= 92 of 110)
  text_mid_task                the share of action steps (not the first) answered with text (gate: <= 5%)
  all_turns_ok                 every step right (`ok`), ac_eval's all_turns (v7: 4,391 of 6,332 = 69.5%); ac_eval's own
                               step_acc (72.1 for v7: action steps after the first) stays in its report
and, for each pair of runs, a paired sign test on every step (A only / B only, two-sided p).
"""
import argparse
import collections
import gzip
import json
import math
import os


def last_action(prompt):
    last = "none"
    for m in prompt:
        for c in m.get("tool_calls") or []:
            n = c["function"]["name"].replace("phone_", "")
            if n in ("read_screen", "confirm"):
                continue
            a = c["function"].get("arguments") or "{}"
            a = json.loads(a) if isinstance(a, str) else a
            if n == "type_text":
                n = "type+enter" if a.get("submit") else "type"
            elif n in ("scroll", "swipe"):
                n = "scroll"
            elif n == "press":
                n = "press_%s" % a.get("button")
            last = n
    return last


def load_status(spec):
    out = {}
    for path in spec.split(","):
        if path.endswith(".json"):
            out.update({str(k): v for k, v in json.load(open(path)).items()})
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[str(r["episode_id"])] = r.get("final_status")
    return out


def load_run(path):
    if os.path.isdir(path):
        path = os.path.join(path, "ac_results.jsonl")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def sign_p(a, b):
    n, k = a + b, min(a, b)
    if not n:
        return 1.0
    from fractions import Fraction
    return float(min(Fraction(1), 2 * Fraction(sum(math.comb(n, j) for j in range(k + 1)), 2 ** n)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    status = load_status(a.status)
    steps = {}
    op = gzip.open if a.data.endswith(".gz") else open
    with op(a.data, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold = r["completion"][0].get("tool_calls") if r.get("completion") else None
            g = "text" if not gold else gold[0]["function"]["name"].replace("phone_", "")
            if g == "swipe":
                g = "scroll"
            first = not any(m["role"] == "assistant" for m in r["prompt"])
            steps[r["id"]] = {"turn": r["turn"], "last": last_action(r["prompt"]), "gold": g, "first": first,
                              "status": status.get(str(r["episode_id"]))}
    runs = [(x.split("=", 1)[0], load_run(x.split("=", 1)[1])) for x in a.run]
    sets = {
        "finals_after_scroll_done": [i for i, s in steps.items() if s["turn"] == "final" and s["last"] == "scroll"
                                     and s["status"] == "done"],
        "finals_after_scroll_other": [i for i, s in steps.items() if s["turn"] == "final" and s["last"] == "scroll"
                                      and s["status"] != "done"],
        "continue_scroll": [i for i, s in steps.items() if s["turn"] == "action" and s["last"] == "scroll"
                            and s["gold"] == "scroll"],
        "finals_after_type_enter": [i for i, s in steps.items() if s["turn"] == "final" and s["last"] == "type+enter"],
        "all_turns_ok": list(steps),
    }
    out = {"steps": len(steps), "sets": {k: len(v) for k, v in sets.items()}, "runs": {}}
    by_last = collections.defaultdict(lambda: collections.Counter())
    for name, res in runs:
        m = {}
        for k, ids in sets.items():
            m[k] = sum(1 for i in ids if res.get(i, {}).get("ok"))
        m["continue_scroll_tool"] = sum(1 for i in sets["continue_scroll"] if res.get(i, {}).get("type_ok"))
        mid = [i for i, s in steps.items() if s["turn"] == "action" and not s["first"] and i in res]
        m["text_mid_task"] = round(sum(1 for i in mid if res[i].get("did") == "answer") / max(1, len(mid)), 4)
        m["missing_results"] = sum(1 for i in steps if i not in res)
        out["runs"][name] = m
        for i, s in steps.items():
            if s["turn"] == "final":
                by_last[s["last"]]["n" if name == runs[0][0] else "_"] += 1
                by_last[s["last"]][name] += bool(res.get(i, {}).get("ok"))
    out["finals_by_last_action"] = {k: {x: y for x, y in v.items() if x != "_"} for k, v in
                                    sorted(by_last.items(), key=lambda kv: -kv[1]["n"])}
    pairs = {}
    for x in range(len(runs)):
        for y in range(x + 1, len(runs)):
            (na, ra), (nb, rb) = runs[x], runs[y]
            ao = sum(1 for i in steps if ra.get(i, {}).get("ok") and not rb.get(i, {}).get("ok"))
            bo = sum(1 for i in steps if rb.get(i, {}).get("ok") and not ra.get(i, {}).get("ok"))
            pairs["%s_vs_%s" % (na, nb)] = {"only_" + na: ao, "only_" + nb: bo, "p": round(sign_p(ao, bo), 4)}
    out["paired"] = pairs
    text = json.dumps(out, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
