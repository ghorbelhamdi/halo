#!/usr/bin/env python3
"""phone-mix-v8 family (a): the simulator rows F21 (an answer right after a scroll) and F22 (an answer right after
type+Enter), and the labels of every family-(a) part. See phone_sim/endings8.py.

  python tools/export_endings8.py export --group F21 --seed 2810000 --n 1500 --out DIR/F21
  python tools/export_endings8.py export --group F22 --seed 2820000 --n 900 --out DIR/F22
  python tools/export_endings8.py labels --mix DIR/stage1/train.jsonl [--mix DIR/stage2/train.jsonl] \
      --rows DIR/F21/episodes.jsonl ... --out DIR/labels.jsonl

export: episodes.jsonl in export.py's row shape (the whole conversation in OpenAI message shape, the tool list and
the item's metadata) plus family_set, kind, ending and scrolls; train seeds only. Every row is checked: the
oracle succeeded, the conversation ends read -> answer right after the kind's last action (a scroll, or a
type_text with submit), and the asked value was on no earlier screen (endings8.ending_problems). A row that
fails is not written and is counted (the count is expected to be 0).
labels: the v8 labels sidecar (one line per built row id; the trainer never reads it), from the built
train.jsonl files and the rows they were built from.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from export import episode_row  # noqa: E402
from phone_sim import generate  # noqa: E402
from phone_sim.endings8 import VERSION, Episode8, ending_problems  # noqa: E402
from phone_sim.episode import run_oracle  # noqa: E402


def export(a):
    generate.check_seed(a.split, a.seed)
    if a.split != "train":
        sys.exit("REFUSED: training rows come from the train split only")
    os.makedirs(a.out, exist_ok=True)
    counts = collections.Counter()
    kinds, scrolls = collections.Counter(), collections.Counter()
    i = -1
    with open(os.path.join(a.out, "episodes.jsonl"), "w", encoding="utf-8") as f:
        while counts["rows"] < a.n:
            i += 1
            ep = run_oracle(Episode8(a.split, a.seed, i, a.group))
            res = ep.result()
            if not res["success"]:
                counts["oracle_failed"] += 1
                continue
            bad = ending_problems(ep.messages, ep.task)
            if bad:
                counts["ending_problem"] += 1
                for b in bad:
                    counts["ending_problem:" + b] += 1
                continue
            k = ep.task.kind8
            row = episode_row(ep)
            n_scroll = sum(1 for r in ep.records if r["name"] == "phone_scroll")
            row.update(family_set=a.group, kind=k, generator=VERSION, scrolls=n_scroll,
                       ending="after_scroll" if a.group == "F21" else "after_type_enter")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["rows"] += 1
            kinds[k] += 1
            scrolls[n_scroll] += 1
    out = dict(counts, items_tried=i + 1, kinds=dict(kinds), scrolls=dict(sorted(scrolls.items())), group=a.group,
               split=a.split, seed=a.seed, generator=generate.code_hash(), endings_version=VERSION)
    with open(os.path.join(a.out, "export.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps(out, sort_keys=True))


AC_LICENCE = "Apache-2.0 (AndroidControl); final reports by open models (gpt-oss-120b Apache-2.0, DeepSeek-V4.1-Flash MIT)"
AC_DETAIL = "AndroidControl train episodes (ac/ chain, v1_filled); the final report written by the model in `writer`"
SIM_LICENCE = ("Buddy's prompt, tool and result strings Apache-2.0; wordings by gpt-oss-120b (Apache-2.0), GLM-5.3-Flash "
               "(MIT), web7/about7 frames from content_v15.json")
SIM_DETAIL = "simulator phone_sim/endings8.py; wordings from open models in content_v8_endings.json (gen_endings8.py)"


def _key_of(source, r, n):
    """build_mix.row_id, without the step suffix."""
    for keys in (("split", "seed", "index"), ("episode_id",)):
        if all(k in r for k in keys):
            return "%s:%s" % (source, ":".join(str(r[k]) for k in keys))
    return "%s:%d" % (source, n)


def labels(a):
    meta = {}
    for spec in a.rows:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                r = json.loads(line)
                key = _key_of(name, r, n)
                if "completion" in r:
                    key += ":step%d" % n
                meta[key] = {k: r.get(k) for k in ("family_set", "family", "kind", "ending", "scrolls", "variant",
                                                   "features", "prev_action", "gold", "final_status", "writer",
                                                   "episode_id", "step", "tokens", "suite")
                             if r.get(k) is not None}
                if "family_set" in r:          # a simulator row: its task family, apart from the row family
                    meta[key]["task_family"] = meta[key].pop("family", None)
    n_out = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for stage, path in enumerate(a.mix, 1):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    m = meta.get(r["id"])
                    if m is None:
                        sys.exit("no metadata for row %s" % r["id"])
                    ac = r["source"] in ("AC-final", "AC-cont")
                    lab = {"id": r["id"], "family": r["source"], "stage": stage,
                           "source_text": "androidcontrol" if ac else "sim",
                           "text_detail": AC_DETAIL if ac else SIM_DETAIL,
                           "licence": AC_LICENCE if ac else SIM_LICENCE,
                           "safety": False, "safety_kind": None, "redteam": False, "harness": "lite",
                           "date_line": False, "url": None, "as_of": None}
                    lab.update(m)
                    fo.write(json.dumps(lab, ensure_ascii=False) + "\n")
                    n_out[r["source"]] += 1
    print(json.dumps(dict(n_out)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--group", required=True, choices=("F21", "F22"))
    e.add_argument("--split", default="train")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--n", type=int, required=True)
    e.add_argument("--out", required=True)
    l = sub.add_parser("labels")
    l.add_argument("--mix", action="append", required=True, help="built train.jsonl (stage 1 first, then stage 2)")
    l.add_argument("--rows", action="append", required=True, metavar="SOURCE=PATH",
                   help="the rows each built source came from, under the source name build_mix gave them")
    l.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"export": export, "labels": labels}[a.cmd](a)


if __name__ == "__main__":
    main()
