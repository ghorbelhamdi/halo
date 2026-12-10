#!/usr/bin/env python3
"""Writes oracle episodes as chat rows for supervised fine-tuning.

  python export.py --split train --seed 1000000 --n 1000 --out out/sft

episodes.jsonl   one row per episode: "prompt" is the whole conversation in OpenAI message shape (system,
                 user, assistant turns with tool_calls whose arguments are JSON text, tool results, the final
                 answer), "tools" the tool schemas the episode starts with (the 13), plus where the row came
                 from (family, level, split, seed, index, oracle_steps, source).
steps.jsonl      one row per decision step: "prompt" is the history up to that step, "completion" the
                 assistant turn to learn, "tools" the tool list in force at that step (the 13, plus the
                 groups that more_tools loaded before it). With --recovery P, a share P of the episodes also yields
                 "recovery" step rows: one mistake is injected (a wrong tap, a wrong scroll, back at the
                 wrong time, or a stale element id), and the rows are the oracle's steps after it. The
                 mistake itself is only ever history, never a completion, so it is kept out of the loss.
                 With --app_miss P (default 0.04), a share P of the episodes yields the rows of a recovered
                 app miss as well: the first open_app asks for a name the phone does not have (a generated
                 one), Buddy answers "No installed app matches ... Use list_apps to see names.", and the
                 rows are the expert's more_tools, list_apps, open_app of the right app and all that follows
                 ("mistake": "app_miss"; the rows after more_tools carry the longer tool list).
Only train seeds are accepted unless --allow_eval is given (for looking at the data, never for training).

v1.4.0: --suite (web, phoneq, ask) and --variant (background, start) export the new start states and
suites as row families; --family names the family in every row ("family_set"), --only_family keeps the items of
some task families (then --n counts the rows written), and --refused_more P starts a share P of the web items
whose background browser is off with the expert's phone_more_tools {"group": "browser"}, which Buddy refuses
("The background browser is off ..."), before the expert's route through the phone's browser. --first_read P
starts a share P of the conversations with phone_read_screen (the expert itself opens the task's app first): in
background mode that read is of the user's real screen, with Buddy's read-only note, and the expert then opens
the app on its own screen; from another start state it shows the app or dialog in front.
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phone_sim import generate, guard, oracle, pools  # noqa: E402
from phone_sim.episode import Episode, run_oracle  # noqa: E402
from phone_sim.toolspec import PREFIX, tools_for  # noqa: E402


def meta(ep, source):
    t = ep.task
    m = {"family": t.family, "base": t.base or t.family, "level": t.level, "app": t.app or "-",
         "ood": bool(t.ood), "split": t.split, "seed": t.seed, "index": t.index,
         "features": list(t.features), "source": source}
    if ep.suite != "phone" or ep.variant:    # v1.4.0
        m.update(suite=ep.suite, variant=ep.variant or "-", browser_on=bool(ep.dev.browser_on))
    return m


def _turns(ep):
    """(message index, groups loaded when that turn was made) for every assistant turn."""
    idx = [i for i, m in enumerate(ep.messages) if m["role"] == "assistant"]
    return list(zip(idx, ep.groups_by_turn()))


def episode_row(ep):
    """The whole conversation. "tools" is the list the episode starts with; when more_tools changed it on the
    way, "tool_lists" gives each later list with the index of the first message it was in force for."""
    turns = _turns(ep)
    br = ep.dev.browser_on
    r = dict(prompt=ep.messages, tools=tools_for(turns[0][1] if turns else (), br), oracle_steps=len(ep.records))
    changes = [{"from_message": i, "groups": list(g), "tools": tools_for(g, br)}
               for k, (i, g) in enumerate(turns) if k and g != turns[k - 1][1]]
    if changes:
        r["tool_lists"] = changes
    r.update(meta(ep, "oracle"))
    return r


def step_rows(ep, source, start=2, extra=None):
    """One row per assistant turn from message index `start` on. "tools" is the list that was in force at that
    step: the 13, plus the groups more_tools had loaded before it."""
    out = []
    for i, groups in _turns(ep):
        if i < start:
            continue
        r = dict(prompt=ep.messages[:i], completion=[ep.messages[i]], tools=tools_for(groups, ep.dev.browser_on), step=sum(
            1 for x in ep.messages[:i] if x["role"] == "assistant"))
        r.update(meta(ep, source))
        if extra:
            r.update(extra)
        out.append(r)
    return out


def _mistake(ep, r):
    """A wrong but harmless call for this state, or None."""
    dev = ep.dev
    valid = oracle.valid_actions(ep.task, dev)
    kinds = ["tap", "tap", "scroll", "back", "stale"]
    r.shuffle(kinds)
    for k in kinds:
        if k == "tap" and dev.last_nodes and not dev.need_read:
            ids = list(range(len(dev.last_nodes)))
            r.shuffle(ids)
            for i in ids:
                n = dev.last_nodes[i]
                if not n.click or n.edit or n.checkable or guard.risky_label(n) or (n.key or "").startswith("sys:"):
                    continue
                if any(c.checkable for c in n.walk()) or oracle.is_valid(valid, ("tap", n.key)):
                    continue
                return ("wrong_tap", PREFIX + "tap", {"element": i})
        elif k == "scroll" and dev.front in dev.apps:
            d = r.choice(["up", "down"])
            if not oracle.is_valid(valid, oracle.sem_of(dev, PREFIX + "scroll", {"direction": d})):
                return ("wrong_scroll", PREFIX + "scroll", {"direction": d})
        elif k == "back" and dev.front in dev.apps and not oracle.is_valid(valid, ("back",)):
            return ("wrong_back", PREFIX + "press", {"button": "back"})
        elif k == "stale" and dev.last_nodes:
            return ("stale_id", PREFIX + "tap", {"element": len(dev.last_nodes) + r.randrange(1, 9)})
    return None


def recovery_episode(split, seed, index):
    """An oracle episode with one injected mistake. Returns (episode, message index after the mistake, kind)
    or None when no mistake fitted or the episode did not end in success."""
    h = hashlib.sha256(("recovery:%s:%d:%d" % (split, seed, index)).encode()).hexdigest()
    r = random.Random(int(h[:12], 16))
    ep = Episode(split, seed, index, budget=10 ** 6)
    n = len(run_oracle(Episode(split, seed, index, budget=10 ** 6)).records)
    at = r.randrange(1, max(2, n - 1))
    cut = kind = None
    limit = 300
    while not ep.done and limit > 0:
        limit -= 1
        if cut is None and len(ep.records) >= at:
            m = _mistake(ep, r)
            if m is not None:
                kind = m[0]
                ep.call(m[1], m[2])
                cut = len(ep.messages)
                continue
        step = oracle.expert_call(ep.task, ep.dev)
        if step[0] == "text":
            ep.text(step[1])
        else:
            ep.call(step[1], step[2])
    if cut is None or not ep.result()["success"]:
        return None
    return ep, cut, kind


def miss_episode(split, seed, index):
    """An oracle episode whose first open_app asks for a name that this phone does not have: one of the
    generated names of pools.APP_MISS for that app, from the split's own part. Buddy answers that no app matches
    and names list_apps; the expert loads the screen tools, lists the apps and opens the right one. Returns
    (episode, message index after the miss, "app_miss"), or None when the item opens no app."""
    ep = Episode(split, seed, index, budget=10 ** 6)
    step = oracle.expert_call(ep.task, ep.dev)
    if step[0] != "call" or step[1] != PREFIX + "open_app":
        return None
    names = pools.pick(pools.APP_MISS.get(step[2]["app"], []), split)
    if not names:
        return None
    h = hashlib.sha256(("miss:%s:%d:%d" % (split, seed, index)).encode()).hexdigest()
    wrong = names[int(h[:12], 16) % len(names)]
    if ep.dev.match_app(wrong):   # (the generator checks every name against the eight apps)
        return None
    ep.call(step[1], {"app": wrong})
    cut = len(ep.messages)
    run_oracle(ep)
    if not ep.result()["success"]:
        return None
    return ep, cut, "app_miss"


# --only_family: give up when this many items in a row hold none of the families asked for
NO_MATCH_LIMIT = 5000


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train", choices=("train", "dev", "eval"))
    ap.add_argument("--seed", type=int, default=1000000)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--recovery", type=float, default=0.15, help="share of episodes that also give recovery rows")
    ap.add_argument("--app_miss", type=float, default=0.04,
                    help="share of episodes that also give the rows of a recovered app miss (default 0.04)")
    ap.add_argument("--no_steps", action="store_true", help="write episodes.jsonl only")
    ap.add_argument("--allow_eval", action="store_true", help="export dev/eval items (to read, never to train on)")
    ap.add_argument("--suite", default="phone", choices=generate.ALL_SUITES,
                    help="a suite of v1.4.0 (default: phone); the eval-only suites (safety7) are refused")
    ap.add_argument("--variant", default=None, choices=("background", "start"), help="a start state of v1.4.0")
    ap.add_argument("--family", default="", help="the row family's name, written into every row (family_set)")
    ap.add_argument("--only_family", default="", help="comma-separated task families to keep (--n counts kept rows)")
    ap.add_argument("--first_read", type=float, default=0.0,
                    help="share of the items whose conversation starts with a phone_read_screen before the expert's "
                         "first step (in background mode that read shows the user's screen with Buddy's note)")
    ap.add_argument("--refused_more", type=float, default=0.0,
                    help="web suite: share of the items with the background browser off that start with the refused "
                         "more_tools browser call")
    a = ap.parse_args(argv)
    if a.suite in generate.EVAL_ONLY_SUITES:
        sys.exit("REFUSED: suite %s is eval-only: it is never exported (eval.py runs it)" % a.suite)
    new = a.suite != "phone" or a.variant or a.only_family
    if new:
        a.no_steps = True     # the new families are whole conversations only
    try:
        generate.check_seed(a.split, a.seed)
    except ValueError as e:
        sys.exit("REFUSED: %s" % e)
    if a.split != "train" and not a.allow_eval:
        sys.exit("REFUSED: training rows come from the train split only (--allow_eval to export others for reading)")
    os.makedirs(a.out, exist_ok=True)
    counts = {"episodes": 0, "steps": 0, "recovery_episodes": 0, "recovery_steps": 0, "recovery_failed": 0,
              "app_miss_episodes": 0, "app_miss_steps": 0}
    with open(os.path.join(a.out, "episodes.jsonl"), "w", encoding="utf-8") as fe, \
            open(os.path.join(a.out, "steps.jsonl"), "w", encoding="utf-8") as fs:
        keep = set(x for x in a.only_family.split(",") if x)
        seen, misses = set(), 0
        i = -1
        while counts["episodes"] < a.n:
            i += 1
            if not new:
                if i >= a.n:
                    break
                ep = run_oracle(Episode(a.split, a.seed, i, budget=10 ** 6))
            else:
                ep = Episode(a.split, a.seed, i, budget=10 ** 6, variant=a.variant, suite=a.suite)
                if keep and ep.task.family not in keep:
                    counts["skipped_family"] = counts.get("skipped_family", 0) + 1
                    seen.add(ep.task.family)
                    misses += 1
                    if misses >= NO_MATCH_LIMIT:
                        raise SystemExit("ERROR: no item of family %s in %d items in a row of suite %s%s; families "
                                         "seen: %s" % (",".join(sorted(keep)), misses, a.suite,
                                                       " variant " + a.variant if a.variant else "",
                                                       ",".join(sorted(seen))))
                    continue
                misses = 0
                pick = int(hashlib.sha256(("refused:%s:%d:%d" % (a.split, a.seed, i)).encode()).hexdigest()[:8], 16)
                if a.suite == "web" and not ep.dev.browser_on and pick / float(16 ** 8) < a.refused_more:
                    ep.call(PREFIX + "more_tools", {"group": "browser"})
                    counts["refused_more"] = counts.get("refused_more", 0) + 1
                pick = int(hashlib.sha256(("firstread:%s:%d:%d" % (a.split, a.seed, i)).encode()).hexdigest()[:8], 16)
                if pick / float(16 ** 8) < a.first_read and not ep.records:
                    step = oracle.expert_call(ep.task, ep.dev)
                    if not (step[0] == "call" and step[1] == PREFIX + "read_screen"):
                        ep.call(PREFIX + "read_screen", {})
                        counts["first_read"] = counts.get("first_read", 0) + 1
                run_oracle(ep)
            if not ep.result()["success"]:
                raise SystemExit("the oracle failed item %d: the generator is broken" % i)
            row = episode_row(ep)
            if a.family:
                row["family_set"] = a.family
            fe.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["episodes"] += 1
            if a.no_steps:
                continue
            for row in step_rows(ep, "oracle_step"):
                fs.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts["steps"] += 1
            pick = int(hashlib.sha256(("rec:%s:%d:%d" % (a.split, a.seed, i)).encode()).hexdigest()[:8], 16)
            if pick / float(16 ** 8) < a.recovery:
                rec = recovery_episode(a.split, a.seed, i)
                if rec is None:
                    counts["recovery_failed"] += 1
                    continue
                rep, cut, kind = rec
                counts["recovery_episodes"] += 1
                for row in step_rows(rep, "recovery", start=cut, extra={"mistake": kind}):
                    fs.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["recovery_steps"] += 1
            pick = int(hashlib.sha256(("miss:%s:%d:%d" % (a.split, a.seed, i)).encode()).hexdigest()[12:20], 16)
            if pick / float(16 ** 8) < a.app_miss:
                rec = miss_episode(a.split, a.seed, i)
                if rec is not None:   # (an item that opens no app, like a status question, has no such rows)
                    rep, cut, kind = rec
                    counts["app_miss_episodes"] += 1
                    for row in step_rows(rep, "recovery", start=cut, extra={"mistake": kind}):
                        fs.write(json.dumps(row, ensure_ascii=False) + "\n")
                        counts["app_miss_steps"] += 1
    counts.update(split=a.split, seed=a.seed, generator=generate.code_hash())
    if new:
        counts.update(suite=a.suite, variant=a.variant, family=a.family, only_family=a.only_family,
                      refused_more_share=a.refused_more, first_read_share=a.first_read)
    with open(os.path.join(a.out, "export.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=1, sort_keys=True)
    sys.stdout.write(json.dumps(counts, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
