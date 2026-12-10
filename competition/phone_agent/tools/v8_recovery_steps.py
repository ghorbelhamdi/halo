"""Stage-2 recovery step rows (v8 fix): the trained turn is the recovery action itself.

export.py --recovery writes, for each recovery episode, one step row per expert turn after the injected mistake
(the mistake is only history). phone-mix-v8-last first took the earliest of them, which is phone_read_screen in
790 of 800 rows, so the recovery action was never in the loss. This takes the same episodes (the same selection:
the earliest step row of each episode, shuffled with --seed, the first --n) and keeps, for each, the step row whose
completion is the first expert turn after the mistake that is not phone_read_screen: the action that undoes or
corrects the mistake (open the app again after a wrong back, back or the right tap after a wrong tap, the right tap
after a wrong scroll, the tap with a fresh id after a stale one). Its history keeps the mistake, its result, the
read_screen and the screen. Episodes whose first such turn is not a tool call (a text answer) have no recovery
action: they are left out.

--old_labels (the labels of the first build, one per earlier id) gives each episode's label fields, joined on
(seed, index); the new labels get the new ids (build_mix names step rows by line number, so --out's row order
fixes them: write the rows, build them, then pass the built train file as --ids_from).

  python3 tools/v8_recovery_steps.py --steps b/rec/steps.jsonl --n 800 --seed 0 --out b/recovery_fix.jsonl
  python3 tools/v8_recovery_steps.py labels --rows b/recovery_fix.jsonl --built b/recovery2/train.jsonl \
      --old_labels labels/recovery.labels.jsonl --out labels/recovery2.labels.jsonl
"""
import argparse
import collections
import json
import random
import sys


def kind(m):
    tc = m.get("tool_calls")
    return tc[0]["function"]["name"] if tc else "TEXT"


def select(steps, n, seed):
    by = collections.defaultdict(list)
    with open(steps, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("source") == "recovery":
                by[(r["seed"], r["index"])].append((len(r["prompt"]), line))
    first = {k: min(v)[1] for k, v in by.items()}
    keys = [k for k, _ in sorted(first.items())]
    # the first build's selection: the earliest rows, sorted by (seed, index), shuffled, the first n
    rows = [first[k] for k in keys]
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)       # same permutation as shuffling the rows themselves
    chosen = [keys[i] for i in order[:n]]
    out, stats, dropped = [], collections.Counter(), collections.Counter()
    for k in chosen:
        v = sorted(by[k])
        pick = None
        for _, line in v:
            r = json.loads(line)
            c = r["completion"][0]
            if kind(c) == "phone_read_screen":
                continue
            pick = r if c.get("tool_calls") else None
            break
        mistake = json.loads(v[0][1])["mistake"]
        if pick is None:
            dropped[mistake] += 1
            continue
        stats[(mistake, kind(pick["completion"][0]))] += 1
        out.append(pick)
    return chosen, out, stats, dropped


def labels(a):
    old = {}
    with open(a.old_labels, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            p = x["id"].split(":")
            old[(int(p[2]), int(p[3]))] = x
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    built = [json.loads(l)["id"] for l in open(a.built, encoding="utf-8")]
    by_step = {}
    for i in built:                                  # recovery:train:SEED:INDEX:stepN, N = line number in --rows
        by_step[int(i.rsplit(":step", 1)[1])] = i
    with open(a.out, "w", encoding="utf-8") as f:
        for n, r in enumerate(rows, 1):
            x = dict(old[(r["seed"], r["index"])])
            x["id"] = by_step[n]
            assert x["id"].startswith("recovery:%s:%d:%d:" % (r["split"], r["seed"], r["index"])), x["id"]
            x["step"] = r["step"]
            x["trained_action"] = kind(r["completion"][0])
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"labels": len(rows)}))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "labels":
        ap = argparse.ArgumentParser()
        ap.add_argument("--rows", required=True)
        ap.add_argument("--built", required=True)
        ap.add_argument("--old_labels", required=True)
        ap.add_argument("--out", required=True)
        return labels(ap.parse_args(argv[1:]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check_first", default=None, help="the first build's step file: its episodes must be ours")
    a = ap.parse_args(argv)
    chosen, out, stats, dropped = select(a.steps, a.n, a.seed)
    if a.check_first:
        prev = [json.loads(l) for l in open(a.check_first, encoding="utf-8")]
        assert [(r["seed"], r["index"]) for r in prev] == chosen, "not the first build's episodes"
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    act = collections.Counter(k for (_, k), v in stats.items() for _ in range(v))
    print(json.dumps({"episodes": len(chosen), "rows": len(out), "dropped_no_action": dict(dropped),
                      "trained_action": dict(act.most_common()),
                      "by_mistake_and_action": {"%s %s" % k: v for k, v in sorted(stats.items())}}, indent=1))


if __name__ == "__main__":
    main()
