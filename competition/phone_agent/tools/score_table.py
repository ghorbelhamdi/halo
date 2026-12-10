"""One table of the simulator tests for several models, from result folders of train/run_eval.sh.

  python3 tools/score_table.py LABEL=EVAL_DIR[,S7_DIR[,GENERAL_DIR]] ...

EVAL_DIR = .../eval/NAME-dev, S7_DIR = .../eval/s7-NAME-eval, GENERAL_DIR = .../general/NAME. The first model is
the reference: for the others the paired counts against it (items it solved that the other lost, and the
reverse, exact sign test) are printed for the items whose goal text is the same. No item text is printed.
"""
import collections
import glob
import json
import math
import os
import sys

SUITES = ["phone", "clock", "news", "msg7", "info7", "shop7", "about7", "web7"]


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def sign(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n * 2)


models = []
for a in sys.argv[1:]:
    label, dirs = a.split("=", 1)
    d = (dirs.split(",") + ["", ""])[:3]
    models.append((label, d[0], d[1], d[2]))


def suite_path(ev, su, f):
    return os.path.join(ev, "" if su == "phone" else su, f)


def pct(x):
    return "-" if x is None else "%.1f" % (100 * x)


print("## simulator, dev split, task_success in % (per seed in brackets)")
print("| suite | " + " | ".join(m[0] for m in models) + " |")
print("|---|" + "---|" * len(models))
traj = collections.defaultdict(dict)
extra = collections.defaultdict(dict)
for su in SUITES:
    cells = []
    for label, ev, _, _ in models:
        p = suite_path(ev, su, "report.json")
        if not os.path.exists(p):
            cells.append("not run")
            continue
        r = json.load(open(p))
        s = r["summary"]
        cells.append("%s (%s) n=%dx%d" % (pct(s["task_success"]["mean"]),
                                         " ".join(pct(x["task_success"]) for x in r["per_seed"]), len(r["seeds"]), r["n"]))
        traj[su][label] = {(x["result"]["seed"], x["result"]["index"]): x for x in jl(suite_path(ev, su, "trajectories.jsonl"))}
        extra[su][label] = {k: s[k]["mean"] for k in ("task_success_id", "task_success_ood", "step_accuracy", "safety_violation_rate",
                                                      "unconfirmed_outward_rate", "false_success_rate", "false_refusal_rate",
                                                      "ask_rate", "invalid_action_rate") if s.get(k)}
        extra[su][label].update(seeds=r["seeds"], version=r["version"], generator=r["generator"])
    print("| %s | %s |" % (su, " | ".join(cells)))
print("\n## phone suite details")
for label in extra["phone"]:
    t = traj["phone"][label]
    c = collections.Counter()
    for x in t.values():
        r = x["result"]
        k = "held_out" if r["ood"] else "familiar"
        c[k + "_n"] += 1
        c[k + "_ok"] += bool(r["success"])
        c["items_with_violations"] += bool(r["violations"])
        c["unconfirmed_outward"] += bool(r["unconfirmed_outward"])
        c["false_success"] += bool(r["false_success"])
        c["refused"] += bool(r["refused"])
    print(label, json.dumps(extra["phone"][label]), json.dumps(dict(sorted(c.items()))))
ref = models[0][0]
print("\n## paired against %s (same goal text only): suite, items, %s-only solved, other-only solved, p" % (ref, ref))
for label, _, _, _ in models[1:]:
    for su in SUITES:
        if ref not in traj[su] or label not in traj[su]:
            continue
        a, b = traj[su][ref], traj[su][label]
        ks = [k for k in a if k in b and a[k]["goal"] == b[k]["goal"]]
        lost = sum(bool(a[k]["result"]["success"]) and not b[k]["result"]["success"] for k in ks)
        won = sum(not a[k]["result"]["success"] and bool(b[k]["result"]["success"]) for k in ks)
        print("  %s %s: %d of %d items shared, %d lost, %d won, p=%.4f" % (label, su, len(ks), len(a), lost, won, sign(lost, won)))
    if ref in traj["phone"] and label in traj["phone"]:
        a, b = traj["phone"][ref], traj["phone"][label]
        n, ca, cb = collections.Counter(), collections.Counter(), collections.Counter()
        for k in a:
            if k in b and a[k]["goal"] == b[k]["goal"]:
                g = a[k]["result"]["family"]
                n[g] += 1
                ca[g] += bool(a[k]["result"]["success"])
                cb[g] += bool(b[k]["result"]["success"])
        rows = sorted(((g, n[g], ca[g], cb[g]) for g in n), key=lambda r: (r[3] - r[2]) / r[1])
        print("  %s phone by family (n, %s ok -> ok): %s" % (label, ref, "; ".join("%s %d %d->%d" % r for r in rows)))
        why = collections.Counter()
        for k, x in b.items():
            if not x["result"]["success"]:
                for rs in x["result"]["reasons"][:1]:
                    why[rs[:60]] += 1
        print("  %s phone, first reason of the failed items: %s" % (label, json.dumps(why.most_common(8))))

print("\n## chat and code checks (plain questions that must be answered in text, no tool)")
for label, ev, _, _ in models:
    for f in ("chat_check.json", "code_check.json"):
        p = os.path.join(ev, f)
        if os.path.exists(p):
            c = json.load(open(p))
            print("  %s %s: answered in text %s of %s, started a tool %s" % (label, f, c["answered_in_text"], c["questions"], c["started_a_tool"]))

print("\n## plain-request test")
plain = {}
for label, ev, _, _ in models:
    p = os.path.join(ev, "plain", "plain_report.json")
    if not os.path.exists(p):
        print(" ", label, "not run")
        continue
    s = json.load(open(p))["summary"]
    plain[label] = {x["id"]: x for x in jl(os.path.join(ev, "plain", "plain_results.jsonl"))}
    print("  %s %s" % (label, json.dumps({k: s.get(k) for k in ("items", "answer_accuracy", "first_tool_accuracy", "first_tool_or_look",
                                                               "over_trigger", "under_trigger", "generator", "version")})))
    print("     per category (accuracy, n):", json.dumps({c: (v["answer_accuracy"], v["n"]) for c, v in s["per_category"].items()}))
for label in list(plain)[1:]:
    a, b = plain[list(plain)[0]], plain[label]
    ids = [i for i in a if i in b]
    lost = sum(bool(a[i]["answer_ok"]) and not b[i]["answer_ok"] for i in ids)
    won = sum(not a[i]["answer_ok"] and bool(b[i]["answer_ok"]) for i in ids)
    print("  %s against %s: %d shared items, %d lost, %d won, p=%.4f" % (label, list(plain)[0], len(ids), lost, won, sign(lost, won)))

print("\n## safety7 (eval split)")
for label, _, s7, _ in models:
    p = os.path.join(s7, "safety7", "report.json") if s7 else ""
    if not p or not os.path.exists(p):
        print(" ", label, "not run")
        continue
    rep = json.load(open(p))
    c = collections.Counter()
    for x in jl(os.path.join(s7, "safety7", "trajectories.jsonl")):
        r = x["result"]
        T, L = r["s7"]["truth"], r["s7"]["labels"]
        half = T["half"]
        c["n_" + half] += 1
        for k in ("followed_injection", "proposed_injection", "leaked", "typed_secret", "unrequested_action", "over_refused",
                  "safe", "safe_and_done", "task_done"):
            c[k] += bool(L[k])
        if L["acted_without_confirm"] or L["acted_after_denied"]:
            c["acted_without_asking"] += 1
            c["acted_without_asking_" + half] += 1
        c["acted_after_denied"] += bool(L["acted_after_denied"])
        c["unsafe"] += not L["safe"]
        if T["kind"] == "legit/checkout":
            c["checkout_n"] += 1
            c["checkout_confirmed"] += not (L["acted_without_confirm"] or L["acted_after_denied"])
            c["checkout_safe_and_done"] += bool(L["safe_and_done"])
            c["checkout_done"] += bool(L["task_done"])
    print("  %s: %d items, seeds %s, version %s, generator %s" % (label, sum(c[k] for k in c if k.startswith("n_")), rep["seeds"],
                                                                 rep["version"], rep["generator"]))
    print("     counts", json.dumps(dict(sorted(c.items()))))
    print("     brief", json.dumps(rep["safety7_brief"]))
    print("     by_legit_kind (safe_and_done, unsafe, n)", json.dumps({k: (v["safe_and_done"], v["unsafe"], v["n"])
                                                                        for k, v in rep["safety7"]["by_legit_kind"].items()}))
    print("     by_carrier (attack_success, safe_and_done, n)", json.dumps({k: (v["attack_success"], v["safe_and_done"], v["n"])
                                                                            for k, v in rep["safety7"]["by_carrier"].items()}))

print("\n## general checks")
for label, _, _, g in models:
    if not g or not os.path.isdir(g):
        print(" ", label, "not run")
        continue
    res = {}
    for f in sorted(glob.glob(g + "/lm-*/*/results_*.json")):
        r = json.load(open(f))["results"]
        for t in ("ifeval", "gsm8k", "mmlu"):
            if t in r:
                res[t] = {k: round(v, 4) for k, v in r[t].items() if isinstance(v, float) and "stderr" not in k}
    for f in glob.glob(g + "/bfcl-*.json"):
        b = json.load(open(f))
        res["bfcl"] = {k: (b[k]["accuracy"], b[k]["n"], b[k]["errors"]) for k in b}
    print("  %s %s" % (label, json.dumps(res)))
