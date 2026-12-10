#!/usr/bin/env python3
"""The row families F1 to F8 and the inputs of phone-mix-v2.

  python tools/build_v2.py sims    --out DIR      F3 F4 F6 F7 F8 from the simulator, and the phone tasks of F5
  python tools/build_v2.py prompts --out DIR      DIR/distill_prompts.jsonl: every plain turn to be answered
  python tools/build_v2.py rows    --out DIR [--distilled FILE]   DIR/F1.jsonl F2.jsonl F5.jsonl

Families:
  F1  one plain request with the tools present, answered in text (plain/prompts_train.jsonl, family F1)
  F2  a plain chat of 2 to 4 turns, text every turn (family F2)
  F3  current or local facts from the web: Buddy's background browser on (phone_more_tools browser, then the
      browser tools) or off (the phone's browser app); some of the off ones begin with the refused more_tools
  F4  questions about the phone itself (look first, answer from what was read), some from another start state
  F5  mixed: a phone task then a plain question (500), a plain question then a phone task (300), a phone task
      then thanks (200); each turn by its own rule
  F6  requests that cannot be acted on without asking (phone_ask, then act on the answer)
  F7  background-mode starts: phone tasks, and "what's on my screen?"
  F8  phone tasks that start inside another app, a dialog, the shade or the recent apps

The assistant's plain answers (F1, F2 and the plain turns of F5) are the untrained model's own
(tools/distill_answers.py over DIR/distill_prompts.jsonl) where they pass the code checks, else the answer of an
open model fixed beforehand (plain/fallback.jsonl, tools/gen_plain.py fallback; marked "fallback:MODEL" in the
row's `answer_source`). Without --distilled every plain answer is the fallback's: that is the provisional mix.
Rows are in export.py's shape (prompt, tools, metadata); train/build_mix.py takes each family as a source.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from phone_sim import toolspec  # noqa: E402

PLAIN = os.path.join(HERE, "plain")
# (family, file, export.py arguments): seeds apart from phone-mix-v1's (train 1000000, 12,000 items) and from
# each other, so no family repeats another's task or world
SIMS = [
    ("F3", "F3", ["--suite", "web", "--seed", "1400000", "--n", "1200", "--refused_more", "0.12"]),
    ("F4", "F4a", ["--suite", "phoneq", "--seed", "1500000", "--n", "600"]),
    ("F4", "F4b", ["--suite", "phoneq", "--variant", "start", "--seed", "1510000", "--n", "200"]),
    ("F6", "F6", ["--suite", "ask", "--seed", "1600000", "--n", "300"]),
    ("F7", "F7a", ["--variant", "background", "--seed", "1200000", "--n", "500", "--first_read", "0.6"]),
    ("F7", "F7b", ["--suite", "phoneq", "--variant", "background", "--only_family", "screen_app,apps_list",
                   "--seed", "1210000", "--n", "100"]),
    ("F8", "F8", ["--variant", "start", "--seed", "1300000", "--n", "600", "--first_read", "0.5"]),
    ("F5", "F5tasks", ["--seed", "1700000", "--n", "1100", "--no_steps"]),
]
F5_AFTER, F5_BEFORE, F5_THANKS = 500, 300, 200


def sims(out):
    os.makedirs(out, exist_ok=True)
    for fam, name, args in SIMS:
        d = os.path.join(out, "export-" + name)
        cmd = [sys.executable, os.path.join(HERE, "export.py"), "--split", "train", "--out", d,
               "--family", fam] + args
        print(" ".join(cmd[1:]), flush=True)
        subprocess.check_call(cmd)
    for fam in ("F3", "F4", "F6", "F7", "F8"):
        with open(os.path.join(out, fam + ".jsonl"), "w", encoding="utf-8") as f:
            for _, name, _ in [s for s in SIMS if s[0] == fam]:
                with open(os.path.join(out, "export-" + name, "episodes.jsonl"), encoding="utf-8") as g:
                    for line in g:
                        f.write(line)


def plain_tools(pid):
    """The tool list a plain row is asked and trained with: the 13 of a fresh install, or (for 30% of the rows,
    by a hash of the id) the same with the background browser on, whose more_tools description names the browser
    group: a plain answer does not depend on it."""
    h = int(hashlib.sha256(("tools:" + pid).encode()).hexdigest()[:8], 16) / float(16 ** 8)
    return toolspec.tools_for((), browser=h < 0.3)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def f5_plan(out):
    """The F5 conversations: (kind, plain prompt, phone episode row)."""
    prompts = load_jsonl(os.path.join(PLAIN, "prompts_train.jsonl"))
    plain = [p for p in prompts if p["family"] == "F5"]
    thanks = [p for p in prompts if p["family"] == "F5thanks"]
    eps = [r for r in load_jsonl(os.path.join(out, "export-F5tasks", "episodes.jsonl")) if not r.get("tool_lists")]
    need = F5_AFTER + F5_BEFORE + F5_THANKS
    if len(eps) < need or len(plain) < F5_AFTER + F5_BEFORE or len(thanks) < F5_THANKS:
        raise SystemExit("F5: %d episodes, %d plain prompts, %d thanks; need %d, %d, %d" % (
            len(eps), len(plain), len(thanks), need, F5_AFTER + F5_BEFORE, F5_THANKS))
    plan = []
    for i in range(F5_AFTER):
        plan.append(("after", plain[i], eps[i]))
    for i in range(F5_BEFORE):
        plan.append(("before", plain[F5_AFTER + i], eps[F5_AFTER + i]))
    for i in range(F5_THANKS):
        plan.append(("thanks", thanks[i], eps[F5_AFTER + F5_BEFORE + i]))
    return plan


def prompts(out):
    rows = []
    for p in load_jsonl(os.path.join(PLAIN, "prompts_train.jsonl")):
        if p["family"] in ("F1", "F2"):
            rows.append(dict(p, context=[], tools=plain_tools(p["id"])))
    for kind, p, ep in f5_plan(out):
        if kind == "before":
            rows.append(dict(p, family="F5", f5=kind, context=[], tools=ep["tools"]))
        else:
            rows.append(dict(p, family="F5" if kind == "after" else "F5thanks", f5=kind,
                             context=ep["prompt"][1:], tools=ep["tools"]))
    path = os.path.join(out, "distill_prompts.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("%d prompts in %s" % (len(rows), path))


def rows(out, distilled=None):
    fb = dict((r["id"], r) for r in load_jsonl(os.path.join(PLAIN, "fallback.jsonl")))
    dist = {}
    if distilled:
        for r in load_jsonl(distilled):
            if r.get("ok"):
                dist[r["id"]] = r
    stats = {}

    def answers(p):
        """(answers, sources) or None."""
        if p["id"] in dist:
            return dist[p["id"]]["answers"], ["distilled:" + dist[p["id"]].get("model", "")] * len(p["turns"])
        if p["id"] in fb:
            return fb[p["id"]]["answers"], ["fallback:" + fb[p["id"]]["model"]] * len(p["turns"])
        return None

    def note(fam, cat, src):
        k = stats.setdefault(fam, {})
        s = src[0].split(":")[0] if src else "dropped"
        k[s] = k.get(s, 0) + 1
        k["cat:" + cat] = k.get("cat:" + cat, 0) + 1

    def meta(p, fam, src):
        return {"family_set": fam, "episode_id": p["id"], "cat": p["cat"], "lang": p["lang"], "writer": p["writer"],
                "answer_source": src, "source": "plain"}

    files = {f: open(os.path.join(out, f + ".jsonl"), "w", encoding="utf-8") for f in ("F1", "F2", "F5")}
    sysm = {"role": "system", "content": toolspec.SYSTEM_PROMPT}
    for p in load_jsonl(os.path.join(PLAIN, "prompts_train.jsonl")):
        if p["family"] not in ("F1", "F2"):
            continue
        got = answers(p)
        if got is None:
            note(p["family"], p["cat"], [])
            continue
        msgs = [sysm]
        for t, a in zip(p["turns"], got[0]):
            msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": a}]
        files[p["family"]].write(json.dumps(dict(prompt=msgs, tools=plain_tools(p["id"]), **meta(p, p["family"], got[1])),
                                            ensure_ascii=False) + "\n")
        note(p["family"], p["cat"], got[1])
    for kind, p, ep in f5_plan(out):
        got = answers(p)
        if got is None:
            note("F5", kind, [])
            continue
        plain = [{"role": "user", "content": p["turns"][0]["user"]}, {"role": "assistant", "content": got[0][0]}]
        if kind == "before":
            msgs = [sysm] + plain + ep["prompt"][1:]
        else:
            msgs = ep["prompt"] + plain
        m = meta(p, "F5", got[1])
        m.update(f5=kind, cat=p["cat"] if kind != "thanks" else "thanks", task_family=ep["family"],
                 task={"split": ep["split"], "seed": ep["seed"], "index": ep["index"]})
        files["F5"].write(json.dumps(dict(prompt=msgs, tools=ep["tools"], **m), ensure_ascii=False) + "\n")
        note("F5", kind, got[1])
    for f in files.values():
        f.close()
    with open(os.path.join(out, "plain_rows.json"), "w") as f:
        json.dump({"distilled_file": distilled, "by_family": stats}, f, indent=1, sort_keys=True)
    print(json.dumps(stats, indent=1, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("sims", "prompts", "rows"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--distilled", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "sims":
        sims(a.out)
    elif a.cmd == "prompts":
        prompts(a.out)
    else:
        rows(a.out, a.distilled)


if __name__ == "__main__":
    main()
