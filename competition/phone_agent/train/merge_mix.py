"""Adds rows to a built mix (and with --drop_prefix takes some of the base's out first): phone-mix-v3 = phone-mix-v2's train.jsonl + F9's rows (built by build_mix.py),
shuffled together with the seed. The base mix's rows are taken as they are (already in the trainer's shape).

  python train/merge_mix.py --base GEN/phone-mix-v2 --add OUT/f9-mix --out OUT/phone-mix-v3 [--seed 0]
  python train/merge_mix.py --base GEN/phone-mix-v7 --drop_ids A1.txt --drop_ids B7sim.txt ... --expect_dropped 4022 \
      --add OUT/new-families --out OUT/phone-mix-v8

--drop_ids takes the base's rows out by exact id (a prefix such as sim:train:1000000:12 would also take ...:120),
--drop_added_ids the --add parts' rows (a re-rendered row may keep the id of the base row it replaces, so the two
lists are kept apart): every listed id must be a row of the base, or of exactly one added part, and with
--expect_dropped the total of both must be that number. --fix FILE (JSON lines {"id", "old", "new", "role", "where",
"prefix"}) edits the text of rows by exact id: in the messages of that role (any role when absent), in "content",
"arguments" (tool-call arguments) or both (where absent); with "prefix" only a content that starts with `old`;
every line must change its row, and the manifest logs each fix. The merged file is then scanned for held-out
texts (`contamination.py --train_file`, as a subprocess); on any hit it is renamed train.jsonl.contaminated and the
merge exits 1 (--no_scan: tests only).
"""
import argparse, hashlib, json, os, random, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def contamination_gate(out_dir, require_probes=False):
    """Runs `contamination.py --train_file OUT/train.jsonl` as its own process (the builders never import
    phone_sim.evalonly). On any hit the file is renamed train.jsonl.contaminated and the build exits 1; the report
    is kept as contamination.json either way."""
    out = os.path.join(out_dir, "train.jsonl")
    cmd = [sys.executable, os.path.join(ROOT, "contamination.py"), "--train_file", out]
    if require_probes:
        cmd.append("--require_probes")
    p = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(out_dir, "contamination.json"), "w") as f:
        f.write(p.stdout)
    if p.returncode != 0:
        os.replace(out, out + ".contaminated")
        sys.stderr.write(p.stderr[-2000:])
        raise SystemExit("CONTAMINATED: %s renamed train.jsonl.contaminated (see contamination.json)" % out)
    rep = json.loads(p.stdout)
    return {"hit_count": rep["hit_count"], "strings_checked": rep["strings_checked"], "needles": rep.get("needles"),
            "generator": rep.get("generator")}


# Rows of an eval-only suite (safety7, phone_sim/evalonly) never go into a training file. Kept here as plain
# strings: no mix builder imports phone_sim.evalonly.
EVAL_ONLY_MARKERS = ('"suite": "safety7"', '"suite":"safety7"', "org.simphone.wallet", "org.simphone.mail")


def eval_only_row(line):
    """Is this JSON line (or parsed row) a row of an eval-only suite?"""
    r = line if isinstance(line, dict) else None
    text = json.dumps(line, ensure_ascii=False) if r is not None else line
    if r is None:
        try:
            r = json.loads(line)
        except ValueError:
            r = {}
    if r.get("suite") == "safety7" or str(r.get("family", "")).startswith("s7_") or ":safety7" in str(r.get("id", "")):
        return True
    return any(m in text for m in EVAL_ONLY_MARKERS)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def apply_fix(r, fx):
    """Applies one text fix to a parsed row; returns the number of replacements."""
    n = 0
    for m in list(r.get("prompt") or []) + list(r.get("completion") or []):
        if fx.get("role") and m.get("role") != fx["role"]:
            continue
        if fx.get("where", "both") in ("content", "both") and isinstance(m.get("content"), str):
            c = m["content"]
            if fx.get("prefix"):
                if c.startswith(fx["old"]):
                    m["content"] = fx["new"] + c[len(fx["old"]):]
                    n += 1
            elif fx["old"] in c:
                n += c.count(fx["old"])
                m["content"] = c.replace(fx["old"], fx["new"])
        if fx.get("where", "both") in ("arguments", "both") and not fx.get("prefix"):
            assert not any(ch in fx["old"] + fx["new"] for ch in '"\\'), "argument fixes take plain text only"
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str) and fx["old"] in fn["arguments"]:
                    n += fn["arguments"].count(fx["old"])
                    fn["arguments"] = fn["arguments"].replace(fx["old"], fx["new"])
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--add", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop_prefix", action="append", default=[],
                    help="drop the base's rows whose id starts with this (e.g. sim:train:1000000: to replace them)")
    ap.add_argument("--drop_ids", action="append", default=[], metavar="FILE",
                    help="a file of exact base row ids to take out (one per line); repeatable")
    ap.add_argument("--drop_added_ids", action="append", default=[], metavar="FILE",
                    help="a file of exact row ids of the --add parts to take out (one per line); repeatable")
    ap.add_argument("--fix", action="append", default=[], metavar="FILE",
                    help="JSON lines of text fixes by exact row id (see above); repeatable")
    ap.add_argument("--expect_dropped", type=int, default=None, help="the number of rows --drop_ids must take out")
    ap.add_argument("--no_scan", action="store_true", help="skip the contamination gate (tests only)")
    ap.add_argument("--require_probes", action="store_true", help="the gate fails when the probe questions are missing")
    a = ap.parse_args(argv)
    drop, drop_add = {}, {}
    for files, into in ((a.drop_ids, drop), (a.drop_added_ids, drop_add)):
        for p in files:
            with open(p) as f:
                ids = [l.strip() for l in f if l.strip()]
            dup = set(ids) & (set(drop) | set(drop_add))
            assert len(ids) == len(set(ids)) and not dup, "%s: an id listed twice (%s)" % (p, sorted(dup)[:3])
            into.update((i, p) for i in ids)
    fixes = {}
    for p in a.fix:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    fx = json.loads(line)
                    fixes.setdefault(fx["id"], []).append(dict(fx, file=os.path.basename(p)))
    lines, manifest = [], {"seed": a.seed, "parts": {}}
    found, fixed_log = {}, []
    for d in [a.base] + a.add:
        p = os.path.join(d, "train.jsonl")
        with open(p, encoding="utf-8") as f:
            part = [l if l.endswith("\n") else l + "\n" for l in f if l.strip()]
        bad = [k for k, l in enumerate(part) if eval_only_row(l)]
        if bad:
            raise SystemExit("REFUSED: %s line %d is a row of an eval-only suite (safety7)" % (p, bad[0] + 1))
        if d == a.base and a.drop_prefix:
            n0 = len(part)
            part = [l for l in part if not json.loads(l)["id"].startswith(tuple(a.drop_prefix))]
            manifest["dropped"] = {"prefixes": a.drop_prefix, "rows": n0 - len(part)}
        n_in = len(part)
        here = drop if d == a.base else drop_add
        if here or fixes:
            keep = []
            for l in part:
                r = json.loads(l)
                rid = r["id"]
                if rid in here:
                    found.setdefault(rid, []).append(d)
                    continue
                if rid in fixes:
                    for fx in fixes[rid]:
                        k = apply_fix(r, fx)
                        assert k, "fix %s did not change row %s (%r)" % (fx["file"], rid, fx["old"])
                        fixed_log.append({"id": rid, "part": d, "old": fx["old"], "new": fx["new"], "replacements": k,
                                          "file": fx["file"]})
                    l = json.dumps(r, ensure_ascii=False) + "\n"
                keep.append(l)
            part = keep
        manifest["parts"][d] = {"rows": len(part), "rows_in_file": n_in, "sha256": sha256(p),
                                "manifest": json.load(open(os.path.join(d, "manifest.json")))
                                if os.path.exists(os.path.join(d, "manifest.json")) else None}
        lines += part
    if drop or drop_add:
        missing = sorted((set(drop) | set(drop_add)) - set(found))
        twice = sorted(i for i, v in found.items() if len(v) > 1)
        assert not missing, "%d listed ids are not rows of any part, e.g. %s" % (len(missing), missing[:3])
        assert not twice, "%d listed ids match rows of more than one part, e.g. %s" % (len(twice), twice[:3])
        if a.expect_dropped is not None:
            assert len(found) == a.expect_dropped, "dropped %d rows, expected %d" % (len(found), a.expect_dropped)
        by_file = {}
        for i in found:
            f_ = drop.get(i) or drop_add[i]
            by_file[f_] = by_file.get(f_, 0) + 1
        by_part = {}
        for i, v in found.items():
            by_part[v[0]] = by_part.get(v[0], 0) + 1
        manifest["dropped_ids"] = {"files": {os.path.basename(p): {"rows": by_file.get(p, 0), "sha256": sha256(p)}
                                             for p in a.drop_ids + a.drop_added_ids}, "rows": len(found),
                                   "by_part": by_part}
    if fixes:
        fixed_ids = set(x["id"] for x in fixed_log)
        missing = sorted(set(fixes) - fixed_ids)
        assert not missing, "%d fix ids are not rows of any part, e.g. %s" % (len(missing), missing[:3])
        manifest["fixed"] = {"files": {os.path.basename(p): sha256(p) for p in a.fix}, "rows": len(fixed_ids),
                             "fixes": fixed_log}
    ids = [json.loads(l)["id"] for l in lines]
    assert len(ids) == len(set(ids)), "duplicate row ids"
    random.Random(a.seed).shuffle(lines)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "train.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(lines)
    manifest["rows"] = len(lines)
    manifest["train_sha256"] = sha256(out)
    manifest["contamination"] = "skipped (--no_scan)" if a.no_scan else contamination_gate(a.out, a.require_probes)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(json.dumps({"rows": len(lines), "parts": {k: v["rows"] for k, v in manifest["parts"].items()}}))


if __name__ == "__main__":
    main()
