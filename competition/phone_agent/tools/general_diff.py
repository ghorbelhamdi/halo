#!/usr/bin/env python3
"""Step 0 of phone-mix-v8 family (d): where does a trained model lose against the base on IFEval and BFCL?
Reads two step-0 folders (train/modal_general8.py::step0: lm-eval's IFEval samples file and tools/bfcl_ast.py's
per-item output) and prints counts only, never an item's text.

  python3 tools/general_diff.py --base DIR/base8 --other DIR/v7-4161 [--weights W.json] [--min_loss 2]

Per IFEval instruction kind: instructions followed by the base, by the other model, lost (base yes, other no) and
won; prompt-level strict for both. Per BFCL set: accuracy, items lost and won, and for simple/multiple the lost
items' shape (a call with an argument the gold doesn't accept or name, a wrong function, a text answer, several
calls). --weights writes the build's weights: every IFEval kind gets 1 + its net loss (lost - won, at least 0) and
the F9b split follows the BFCL shape (tools/build_general8.py select --weights).
"""
import argparse
import collections
import glob
import json
import os


def ifeval(d):
    f = sorted(glob.glob(os.path.join(d, "lm", "*", "samples_ifeval_*.jsonl")))
    assert f, "no IFEval samples under " + d
    out = {}
    with open(f[-1], encoding="utf-8") as fh:
        lines = list(fh)
    for l in lines:
        r = json.loads(l)
        ids = r["doc"]["instruction_id_list"]
        inst = r.get("inst_level_strict_acc")
        inst = inst if isinstance(inst, list) else [inst]
        out[r["doc"]["key"]] = {"ids": ids, "inst": [bool(x) for x in inst],
                                "prompt": bool(r.get("prompt_level_strict_acc"))}
    return out


def bfcl(d):
    with open(os.path.join(d, "bfcl.json")) as f:
        return json.load(f)


def shape(item):
    calls = item.get("calls") or []
    if not calls:
        return "text_answer"
    if len(calls) > 1:
        return "several_calls"
    return "one_call_not_matching"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--other", required=True)
    ap.add_argument("--min_loss", type=int, default=2)
    ap.add_argument("--weights", default="")
    a = ap.parse_args()
    b, o = ifeval(a.base), ifeval(a.other)
    kinds = collections.defaultdict(lambda: [0, 0, 0, 0, 0])   # n, base, other, lost, won
    for k in b:
        for i, iid in enumerate(b[k]["ids"]):
            x = kinds[iid]
            bb, oo = b[k]["inst"][i], o[k]["inst"][i]
            x[0] += 1
            x[1] += bb
            x[2] += oo
            x[3] += bb and not oo
            x[4] += oo and not bb
    pb = sum(v["prompt"] for v in b.values())
    po = sum(v["prompt"] for v in o.values())
    pl = sum(1 for k in b if b[k]["prompt"] and not o[k]["prompt"])
    pw = sum(1 for k in b if o[k]["prompt"] and not b[k]["prompt"])
    print("IFEval prompt-strict: base %d / other %d of %d (lost %d, won %d)" % (pb, po, len(b), pl, pw))
    print("%-48s %4s %5s %5s %5s %4s" % ("kind", "n", "base", "other", "lost", "won"))
    for iid, x in sorted(kinds.items(), key=lambda kv: -(kv[1][3] - kv[1][4])):
        flag = " <" if x[3] - x[4] >= a.min_loss else ""
        print("%-48s %4d %5d %5d %5d %4d%s" % (iid, x[0], x[1], x[2], x[3], x[4], flag))
    bb, bo = bfcl(a.base), bfcl(a.other)
    shapes = {}
    for s in bb:
        ib = {r["id"]: r for r in bb[s]["items"]}
        io = {r["id"]: r for r in bo[s]["items"]}
        lost = [k for k in ib if ib[k]["ok"] and not io[k]["ok"]]
        won = [k for k in ib if io[k]["ok"] and not ib[k]["ok"]]
        shapes[s] = collections.Counter(shape(io[k]) for k in lost) if s != "irrelevance" else {}
        print("BFCL %-12s base %.3f other %.3f  lost %d won %d  %s" % (s, bb[s]["accuracy"], bo[s]["accuracy"],
                                                                       len(lost), len(won), dict(shapes[s])))
        if s != "irrelevance":
            # of the lost one-call answers: a call to the right function whose argument names differ from the base's
            extra = sum(1 for k in lost if shape(io[k]) == "one_call_not_matching" and (ib[k].get("calls") or [[None]])[0][0]
                        == io[k]["calls"][0][0] and set((io[k]["calls"][0][1] or {})) - set((ib[k]["calls"][0][1] or {})))
            fn = sum(1 for k in lost if shape(io[k]) == "one_call_not_matching" and (ib[k].get("calls") or [[None]])[0][0]
                     != io[k]["calls"][0][0])
            print("     of the lost: same function with more argument names than the base %d, another function %d"
                  % (extra, fn))
    if a.weights:
        w = {"ifeval_kind_weight": {k: 1 + max(0, x[3] - x[4]) for k, x in kinds.items()},
             "ifeval_prompt": {"base": pb, "other": po, "n": len(b)},
             "bfcl": {s: {"base": bb[s]["accuracy"], "other": bo[s]["accuracy"]} for s in bb}}
        with open(a.weights, "w") as f:
            json.dump(w, f, indent=1, sort_keys=True)
        print("weights written: " + a.weights)


if __name__ == "__main__":
    main()
