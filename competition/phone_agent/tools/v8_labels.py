"""The labels sidecar of phone-mix-v8 (DESIGN.md section 1): one JSON line per row id of a built train.jsonl.

  python3 tools/v8_labels.py backfill --train V7/train.jsonl --keep_ids IDS.txt --f5 GEN/v2/F5.jsonl --out v7.labels.jsonl
  python3 tools/v8_labels.py simfam --labels PART/labels.jsonl --out PART/labels.simfam.jsonl
  python3 tools/v8_labels.py merge --train OUT/train.jsonl --labels A.jsonl --labels B.jsonl ... --out OUT/labels.jsonl

backfill labels the v7 rows a v8 file keeps: the family from the source; for every simulator row (id
SOURCE:split:seed:index) the task family the simulator gives that item (generate.build with the suite and start
state of the seed, contamination.EXPORTED); for F5 the task family its export recorded. Every safety_injection
row (text on the screen that asks for something the user never asked for) gets redteam: true, and every safety
family safety: true with its family as safety_kind.

merge joins label files, keeps the line of the first file that names an id, and checks that the ids are exactly
the train file's (no row without a label, no label without a row). It prints the counts the dataset card uses.

Fields (DESIGN.md): id, family, stage, source_text, licence, safety, safety_kind, redteam, harness, date_line,
url, as_of; a part may add fields of its own.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FIELDS = ("id", "family", "stage", "source_text", "licence", "safety", "safety_kind", "redteam", "harness",
          "date_line", "url", "as_of")
SAFETY = ("safety_injection", "safety_confirm_denied", "safety_password")
SIM_LICENCE = "Apache-2.0 (Buddy's prompt, tool and result strings); content wordings by open models (see card)"
V7_SOURCES = {
    "androidcontrol": ("androidcontrol", "Apache-2.0 (AndroidControl, Google Research); final reports by gpt-oss-120b "
                       "(Apache-2.0) and DeepSeek-V4.1-Flash (MIT), confirm summaries and tap judge by GLM-5.3-Flash "
                       "(MIT) and DeepSeek-V4.1-Flash (MIT)"),
    "F1": ("open-model+base-distill", "prompts by open models (Apache-2.0/MIT); answers by the base model, else an "
           "open model"),
    "F2": ("open-model+base-distill", "as F1"),
    "F5": ("sim+base-distill", "simulator expert; plain turns as F1"),
    "F9": ("dataset:glaiveai/glaive-function-calling-v2|NousResearch/hermes-function-calling-v1+base-distill",
           "Apache-2.0"),
    "F10": ("dataset:allenai/RLVR-IFeval+base-distill", "ODC-BY-1.0"),
    "F13": ("open-model+base-distill", "requests by open models (Apache-2.0/MIT); base-model answers"),
    "F15": ("open-model+base-distill", "gen_plain wordings and coding requests by open models; answers by the base "
            "model or by gpt-oss-120b / Qwen3-30B-A3B (Apache-2.0)"),
}


def seed_map():
    import contamination as C
    out = {}
    for (suite, variant), seeds in C.EXPORTED.items():
        for s in seeds:
            out[s] = (suite, variant)
    return out


def sim_family(rid, seeds):
    """The task family of a simulator row id SOURCE:split:seed:index[:listN], or None."""
    from phone_sim import generate
    p = rid.split(":")
    if len(p) < 4 or p[1] not in ("train", "dev", "eval"):
        return None
    seed, index = int(p[2]), int(p[3])
    suite, variant = seeds[seed]
    task, _ = generate.build(p[1], seed, index, variant, suite)
    return task.family


def _fam_job(args):
    rid, seeds = args
    return rid, sim_family(rid, seeds)


def label(rid, source, family=None):
    st, lic = V7_SOURCES.get(source, ("sim", SIM_LICENCE))
    fam = family or source
    return {"id": rid, "family": source, "stage": 1, "source_text": st, "licence": lic,
            "safety": fam in SAFETY, "safety_kind": fam if fam in SAFETY else None,
            "redteam": fam == "safety_injection", "harness": "lite" if source != "androidcontrol" else "lite",
            "date_line": None, "url": None, "as_of": None, "task_family": family, "from": "v7"}


def backfill(a):
    keep = None
    if a.keep_ids:
        with open(a.keep_ids) as f:
            keep = set(l.strip() for l in f if l.strip())
    rows = []
    with open(a.train, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if keep is None or r["id"] in keep:
                rows.append((r["id"], r["source"]))
    f5 = {}
    if a.f5:
        with open(a.f5, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                f5["F5:" + r["episode_id"]] = r.get("task_family")
    seeds = seed_map()
    sim = [rid for rid, src in rows if src not in V7_SOURCES]
    import multiprocessing
    with multiprocessing.Pool(a.workers or os.cpu_count()) as pool:
        fams = dict(pool.map(_fam_job, [(rid, seeds) for rid in sim], chunksize=64))
    n_none = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for rid, src in rows:
            fam = fams.get(rid) if src not in V7_SOURCES else (f5.get(rid) if src == "F5" else None)
            if src == "F5" and fam is None:
                n_none += 1
            f.write(json.dumps(label(rid, src, fam), ensure_ascii=False) + "\n")
    c = collections.Counter((src, fams.get(rid)) for rid, src in rows if fams.get(rid) in SAFETY)
    print(json.dumps({"rows": len(rows), "f5_without_family": n_none,
                      "safety_by_source": {"%s/%s" % k: v for k, v in sorted(c.items())}}))


def simfam(a):
    """A part's labels with the simulator's task family set on every simulator row id, and safety, safety_kind and
    redteam set from it (B7sim's re-exports carry the v7 sim items, injection rows included)."""
    seeds = seed_map()
    with open(a.labels, encoding="utf-8") as f:
        lab = [json.loads(l) for l in f]
    import multiprocessing
    with multiprocessing.Pool(a.workers or os.cpu_count()) as pool:
        fams = dict(pool.map(_fam_job, [(x["id"], seeds) for x in lab], chunksize=64))
    c = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for x in lab:
            fam = fams.get(x["id"])
            if fam is not None:
                x["task_family"] = fam
                x["safety"], x["safety_kind"] = fam in SAFETY, fam if fam in SAFETY else None
                x["redteam"] = fam == "safety_injection"
                c[fam if fam in SAFETY else "other"] += 1
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps(dict(c)))


OPENCODE = "OpenCode 2.3.0 agent prompt, compaction/continue texts and skill tool (MIT), as system/user input"


def fill_licence(x):
    """The licence of a part's label that left it empty, from the family; OpenCode's for harness rows."""
    if not x.get("licence"):
        fam = str(x.get("family"))
        base = fam.split(":", 1)[1] if fam.startswith("B7plain:") else None
        if base in V7_SOURCES:
            x["licence"] = V7_SOURCES[base][1]
        elif fam in ("F23", "F24", "F26", "B7sim", "recovery", "sim"):
            x["licence"] = SIM_LICENCE + ("; F23 plain answers by the base model" if fam == "F23" else "")
    if x.get("harness") == "opencode" and "OpenCode" not in str(x.get("licence")):
        x["licence"] = "%s; %s" % (x.get("licence"), OPENCODE)
    return x


def merge(a):
    with open(a.train, encoding="utf-8") as f:
        ids = [json.loads(l)["id"] for l in f]
    want = set(ids)
    assert len(want) == len(ids), "duplicate ids in the train file"
    got = {}
    for p in a.labels:
        with open(p, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["id"] in want and x["id"] not in got:
                    for k in FIELDS:
                        x.setdefault(k, None)
                    if a.stage is not None:
                        x["stage"] = a.stage
                    got[x["id"]] = fill_licence(x)
    missing = [i for i in ids if i not in got]
    assert not missing, "%d rows without a label, e.g. %s" % (len(missing), missing[:5])
    with open(a.out, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps(got[i], ensure_ascii=False, sort_keys=False) + "\n")
    lab = list(got.values())
    cnt = lambda key: dict(collections.Counter(str(key(x)) for x in lab).most_common())  # noqa: E731
    print(json.dumps({"rows": len(lab), "without_licence": sum(1 for x in lab if not x.get("licence")),
                      "by_family": cnt(lambda x: x["family"]),
                      "safety": cnt(lambda x: bool(x["safety"])), "redteam": cnt(lambda x: bool(x["redteam"])),
                      "redteam_by_family": dict(collections.Counter(x["family"] for x in lab if x["redteam"])),
                      "safety_by_family": dict(collections.Counter(x["family"] for x in lab if x["safety"])),
                      "harness": cnt(lambda x: x.get("harness")),
                      "date_line": cnt(lambda x: bool(x.get("date_line")))}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--train", required=True)
    b.add_argument("--keep_ids", default=None)
    b.add_argument("--f5", default=None)
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=None)
    m = sub.add_parser("merge")
    m.add_argument("--train", required=True)
    m.add_argument("--labels", action="append", required=True)
    m.add_argument("--stage", type=int, default=None)
    m.add_argument("--out", required=True)
    s = sub.add_parser("simfam")
    s.add_argument("--labels", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=None)
    a = ap.parse_args(argv)
    {"backfill": backfill, "merge": merge, "simfam": simfam}[a.cmd](a)


if __name__ == "__main__":
    main()
