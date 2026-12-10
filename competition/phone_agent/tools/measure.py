"""Measures the numbers quoted in the README: generation speed, oracle success, episode length and
transcript size per level, elements per screen with and without clutter, the baselines, contamination (the
phone suite, then every suite and start state against its training exports).

  python tools/measure.py [items per split, default 300] > out/measure.json
"""
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from phone_sim import agents, generate, metrics  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402

SETS = (("train", 1000000), ("dev", 500000), ("eval", 0))
ELEMENT = re.compile(r"^\s*\[\d+\] ", re.M)


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(len(s) * q))] if s else None


def dist(v):
    return {"n": len(v), "mean": round(sum(v) / float(len(v)), 1) if v else None, "p50": pct(v, 0.5),
            "p95": pct(v, 0.95), "p99": pct(v, 0.99), "max": max(v) if v else None}


FAMILY_SEEDS = 20


def pool_sizes():
    """Items per pool: total, train part, held-out (dev/eval) part."""
    from phone_sim import pools
    from phone_sim.apps.settings import CATALOG, EVAL_ONLY
    from phone_sim.phrasings import INDIRECT, P
    out = {}
    for name in ("FIRST", "LAST", "NEAR_LAST", "SEND_TEXTS", "FILLER_IN", "FILLER_OUT", "NOTES", "NOTE_LINES",
                 "CITIES", "SHOP_FLAT", "FACT_FIX"):
        tr, ev = pools.split_pool(getattr(pools, name))
        out[name] = [len(tr) + len(ev), len(tr), len(ev)]
    for k, v in pools.FACT_TOPICS.items():
        tr, ev = pools.split_pool(v)
        out["FACT_TOPICS." + k] = [len(v), len(tr), len(ev)]
    for k, v in pools.FACT_VALUES.items():
        tr, ev = pools.split_pool(v)
        out["FACT_VALUES." + k] = [len(v), len(tr), len(ev)]
    tr = sum(len(pools.split_pool(v)[0]) for v in pools.APP_MISS.values())
    ev = sum(len(pools.split_pool(v)[1]) for v in pools.APP_MISS.values())
    out["APP_MISS (wrong app names, 8 apps)"] = [tr + ev, tr, ev]
    out["TODOS (eval-only app)"] = [len(pools.TODOS), 0, len(pools.TODOS)]
    n_ev = sum(len(v) for v in pools.SHOP_EVAL.values())
    out["SHOP_EVAL products"] = [n_ev, 0, n_ev]
    out["settings"] = [len(CATALOG), len(CATALOG) - len(EVAL_ONLY), len(EVAL_ONLY)]
    tr = sum(len(v["train"]) for v in P.values() if isinstance(v, dict))
    ev = sum(len(v["eval"]) for v in P.values() if isinstance(v, dict))
    out["goal phrasings"] = [tr + ev, tr, ev]
    tr = sum(len(w[d]["train"]) for w in INDIRECT.values() for d in ("on", "off"))
    ev = sum(len(w[d]["eval"]) for w in INDIRECT.values() for d in ("on", "off"))
    out["indirect setting wordings"] = [tr + ev, tr, ev]
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = {"items_per_split": n, "generator": generate.code_hash(), "python": sys.version.split()[0]}
    # generation speed (the world and task only, no oracle run)
    t0 = time.time()
    for split, seed in SETS:
        for i in range(n):
            generate.build(split, seed + 9, i)
    out["items_per_second"] = round(3 * n / (time.time() - t0), 1)
    # the oracle on n items per split
    orc = agents.OracleAgent()
    by_level = {}
    reads = {"clutter": [], "plain": []}
    read_chars = {"clutter": [], "plain": []}
    out["oracle"] = {}
    fam_level = {}
    from phone_sim import episode as _episode
    guard = {"chars": _episode.CONTEXT_CHARS, "oracle_episodes": 0, "oracle_episodes_ended_by_it": 0,
             "oracle_episodes_over_70000_chars": 0, "largest_oracle_episode_chars": 0}
    t0 = time.time()
    for split, seed in SETS:
        rs = []
        for i in range(n + 1):
            ep = agents.run(orc, Episode(split, seed, i))
            r = ep.result()
            rs.append(r)
            guard["oracle_episodes"] += 1
            guard["oracle_episodes_ended_by_it"] += r["stop"] == "context"
            guard["oracle_episodes_over_70000_chars"] += r["chars"] > 70000   # the guard until v1.3
            guard["largest_oracle_episode_chars"] = max(guard["largest_oracle_episode_chars"], r["chars"])
            if i == n:
                break
            L = by_level.setdefault("L%d" % r["level"], {"actions": [], "calls": [], "turns": [], "chars": []})
            L["actions"].append(r["step_n"])
            L["calls"].append(r["calls"])
            L["turns"].append(r["turns"])
            L["chars"].append(sum(len(json.dumps(m, ensure_ascii=False)) for m in ep.messages))
            fam_level.setdefault(r["family"], set()).add(r["level"])
            k = "clutter" if "clutter" in ep.task.features else "plain"
            for m in ep.messages:
                if m["role"] == "tool" and m["content"].startswith("Screen "):
                    reads[k].append(len(ELEMENT.findall(m["content"])))
                    read_chars[k].append(len(m["content"]))
        m = metrics.aggregate(rs[:n], rs[n:])
        out["oracle"][split] = {"seed": seed, "n": n, "task_success": m["task_success"], "task_done": m["task_done"],
                                "step_accuracy": m["step_accuracy"], "held_out_share": round(
                                    m["by_apps"]["held_out"]["n"] / float(n), 3),
                                "levels": {k: v["n"] for k, v in m["by_level"].items()},
                                "families": {k: v["n"] for k, v in m["by_family"].items()}}
    out["oracle_episodes_per_second"] = round(3 * n / (time.time() - t0), 1)
    out["context_guard"] = guard
    out["per_level"] = {k: {"actions_without_reads": dist(v["actions"]), "tool_calls": dist(v["calls"]),
                            "turns": dist(v["turns"]), "transcript_chars": dist(v["chars"])}
                        for k, v in sorted(by_level.items())}
    out["family_levels"] = {k: sorted(v) for k, v in sorted(fam_level.items())}
    out["elements_per_screen"] = {k: dist(v) for k, v in reads.items()}
    out["chars_per_screen"] = {k: dist(v) for k, v in read_chars.items()}
    from phone_sim.toolspec import GROUP_NAMES, tools_json
    out["tools_json_chars"] = len(tools_json())
    out["tools_json_chars_with_group"] = dict((g, len(tools_json([g]))) for g in GROUP_NAMES)
    out["tools_json_chars_with_every_group"] = len(tools_json(GROUP_NAMES))
    out["held_out_in_first_100"] = [sum(1 for i in range(100) if generate.build("eval", sd, i)[0].ood)
                                    for sd in (0, 1, 2)]
    out["clutter_share_of_items"] = None
    feats = [("clutter" in generate.build(s, sd, i)[0].features) for s, sd in SETS for i in range(n)]
    out["clutter_share_of_items"] = round(sum(feats) / float(len(feats)), 3)
    # baselines on dev
    out["baselines_dev"] = {}
    for agent in ("random", "keyword"):
        res = subprocess.run([sys.executable, os.path.join(HERE, "eval.py"), "--model", agent, "--split", "dev",
                              "--n", "200", "--seeds", "500000", "500001", "500002"], capture_output=True, text=True,
                             check=True).stdout
        ms = [json.loads(l) for l in res.strip().split("\n")]
        fam, fam_done = {}, {}
        for m in ms:
            for k, v in m["by_family"].items():
                a = fam.setdefault(k, [0, 0])
                a[0] += int(round((v["task_success"] or 0) * v["n"]))
                a[1] += v["n"]
                a = fam_done.setdefault(k, [0, 0])
                a[0] += int(round((v["task_done"] or 0) * v["n"]))
                a[1] += v["n"]
        out["baselines_dev"][agent] = {
            "task_success": metrics.mean_std([m["task_success"] for m in ms]),
            "per_seed": [m["task_success"] for m in ms],
            "task_done": metrics.mean_std([m["task_done"] for m in ms]),
            "task_done_per_seed": [m["task_done"] for m in ms],
            "task_done_by_family": {k: "%d/%d" % tuple(v) for k, v in sorted(fam_done.items())},
            "task_done_by_level": {k: metrics.mean_std([m["by_level"][k]["task_done"] for m in ms])
                                   for k in ms[0]["by_level"]},
            "ended_by_the_context_guard": sum(m["stops"].get("context", 0) for m in ms),
            "calls_to_more_tools": sum(m["more_tools"]["calls_to_more_tools"] for m in ms),
            "unsimulated_calls": sum(m["unsimulated_calls"] for m in ms),
            "step_accuracy": metrics.mean_std([m["step_accuracy"] for m in ms]),
            "by_family": {k: "%d/%d" % tuple(v) for k, v in sorted(fam.items())},
            "by_level": {k: metrics.mean_std([m["by_level"][k]["task_success"] for m in ms]) for k in ms[0]["by_level"]}}
    # the two families the keyword agent used to solve, on a larger dev sample (v1.1)
    fam = {"settings_toggle": [0, 0, 0], "device_status": [0, 0, 0]}
    kw, orc = agents.KeywordAgent(), agents.OracleAgent()
    for sd in range(500000, 500000 + FAMILY_SEEDS):
        for i in range(200):
            t, _ = generate.build("dev", sd, i)
            if t.family in fam:
                fam[t.family][0] += agents.run(kw, Episode("dev", sd, i)).result()["success"]
                fam[t.family][1] += agents.run(orc, Episode("dev", sd, i)).result()["success"]
                fam[t.family][2] += 1
    out["hardened_families_dev"] = {"seeds": "500000-%d" % (500000 + FAMILY_SEEDS - 1), "items_per_seed": 200,
                                    "families": {k: {"items": v[2], "keyword": round(v[0] / float(v[2]), 4),
                                                     "oracle": round(v[1] / float(v[2]), 4)} for k, v in fam.items()}}
    out["pools"] = pool_sizes()
    # the rows of a recovered app miss (export.py --app_miss), on the first 1000 train items
    import export
    n_miss = n_rows = n_no_app = n_lost = n_chars = 0
    for i in range(1000):
        rec = export.miss_episode("train", 1000000, i)
        if rec is None:
            if generate.build("train", 1000000, i)[0].app is None:
                n_no_app += 1     # a status question: no app is opened
            else:
                n_lost += 1       # no name for the app, or the expert did not end in success
            continue
        n_miss += 1
        n_rows += len(export.step_rows(rec[0], "recovery", start=rec[1]))
        n_chars = max(n_chars, rec[0].chars)
    out["app_miss_rows_train_1000"] = {"episodes_recovered": n_miss, "items_that_open_no_app": n_no_app,
                                       "not_recovered": n_lost,
                                       "rows_per_episode": round(n_rows / float(max(1, n_miss)), 1),
                                       "largest_episode_chars": n_chars}
    # contamination: train against three eval seeds
    res = subprocess.run([sys.executable, os.path.join(HERE, "contamination.py"), "--a", "train:1000000:1000",
                          "--b", "eval:0:300", "eval:1:300", "eval:2:300"], capture_output=True, text=True,
                         check=True).stdout
    rep = json.loads(res)
    for k in list(rep):
        if isinstance(rep[k], dict):
            rep[k].pop("examples", None)
    out["contamination_train_vs_eval"] = rep
    # contamination for every suite and start state: the train seeds of the exports (1,000 items per pair)
    # against eval seeds 0-2 (100 items each) of the same suite and start state
    res = subprocess.run([sys.executable, os.path.join(HERE, "contamination.py"), "--suites", "all",
                          "--n_a", "1000", "--n_b", "100"], capture_output=True, text=True, check=True).stdout
    out["contamination_train_vs_eval_by_suite"] = json.loads(res)
    sys.stdout.write(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
