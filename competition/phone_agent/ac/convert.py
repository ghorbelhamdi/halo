#!/usr/bin/env python3
"""AndroidControl pieces -> Buddy-format rows.

  python -m ac.convert --input ac_data/sample60.tfrecord.gz --split train --out out/ac
  python -m ac.convert --input ~/android-control/raw --split all --jobs 20 --out ~/android-control/out/v1

--input   TFRecord files (gzip or not) and/or folders holding ``android_control-*-of-*`` pieces.
--split   one or more of: train, val, test, test:<subsplit> (IDD, app_unseen, category_unseen,
          task_unseen), or ``all`` (= train, val and every test subsplit). Membership comes from the
          dataset's own ``splits.json`` and ``test_subsplits.json`` (--splits, --subsplits; by default
          looked for next to the input and in ac_data/). An episode whose id is in no split is written
          nowhere. Each split gets its own folder under --out, so train rows and eval rows never share a
          file; an episode of several test subsplits is written to each of them.

Per split folder (train/, val/, test_IDD/, ...):
  episodes.jsonl   one row per kept episode, complete or cut (see ac/transcript.py for the shape)
  steps.jsonl      one row per action turn (and per confirm turn and final message): history -> that turn
  log.jsonl        one line per episode of the split: status, reason and the per-step verdicts
  stats.json       every counter and distribution for the split
and in --out: manifest.json (code hash, inputs, options, per-split totals).

Output is a function of the input bytes, the options and the code: no clock, no randomness, and with
--jobs the pieces are converted in parallel but written in input order.
"""
import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ac import clean, reader, transcript  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SPLIT_KEYS = {"train": "train", "val": "validation", "test": "test"}
HASHED = ["ac/__init__.py", "ac/reader.py", "ac/render.py", "ac/actions.py", "ac/clean.py", "ac/transcript.py",
          "ac/convert.py", "phone_sim/core.py", "phone_sim/results.py", "phone_sim/toolspec.py",
          "phone_sim/guard.py", "phone_sim/assets/lite-prompt.md"]
FILES = ("episodes.jsonl", "steps.jsonl", "log.jsonl")


def code_hash():
    """sha256 over the converter and the phone_sim files its output depends on."""
    h = hashlib.sha256()
    for rel in HASHED:
        with open(os.path.join(ROOT, rel), "rb") as f:
            data = f.read()
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- splits

class Splits:
    """Episode id -> the output folders it belongs to. Fails closed: an unknown id belongs to none."""

    def __init__(self, splits_path, subsplits_path, wanted):
        with open(splits_path, encoding="utf-8") as f:
            raw = json.load(f)
        self.sets = {k: frozenset(int(x) for x in raw[v]) for k, v in SPLIT_KEYS.items()}
        names = list(self.sets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = self.sets[a] & self.sets[b]
                if both:
                    raise SystemExit("REFUSED: %d episode ids are in both %s and %s" % (len(both), a, b))
        self.sub = {}
        if subsplits_path and os.path.exists(subsplits_path):
            with open(subsplits_path, encoding="utf-8") as f:
                self.sub = {k: frozenset(int(x) for x in v) for k, v in json.load(f).items()}
            for k, v in self.sub.items():
                if v - self.sets["test"]:
                    raise SystemExit("REFUSED: test subsplit %s holds ids that are not test episodes" % k)
        self.wanted = []
        for w in wanted:
            if w == "all":
                self.wanted += ["train", "val"] + ["test:" + k for k in sorted(self.sub)]
            else:
                self.wanted.append(w)
        self.wanted = list(dict.fromkeys(self.wanted))
        self.members = {}
        for w in self.wanted:
            if w in self.sets:
                self.members[w] = self.sets[w]
            elif w.startswith("test:") and w[5:] in self.sub:
                self.members[w] = self.sub[w[5:]]
            else:
                raise SystemExit("REFUSED: unknown split %r (train, val, test, test:<%s>, all)"
                                 % (w, "|".join(sorted(self.sub))))

    def base(self, eid):
        for k, s in self.sets.items():
            if eid in s:
                return k
        return None

    def of(self, eid):
        """The wanted outputs this episode goes to."""
        return [w for w in self.wanted if eid in self.members[w]]

    def subsplits(self, eid):
        return sorted(k for k, s in self.sub.items() if eid in s)


def folder(split):
    return split.replace(":", "_")


# ---------------------------------------------------------------- stats

class Stats:
    """Counters and exact histograms; two of them add up."""

    HISTS = ("screen_elements", "screen_chars", "steps_kept_per_episode", "steps_recorded_per_episode",
             "transcript_chars", "step_row_prompt_chars")

    def __init__(self):
        self.counts = {}
        self.hists = {h: {} for h in self.HISTS}
        self.packages = {}

    def count(self, key, n=1):
        self.counts[key] = self.counts.get(key, 0) + n

    def see(self, hist, value):
        h = self.hists[hist]
        h[value] = h.get(value, 0) + 1

    def add(self, other):
        for k, v in other.counts.items():
            self.count(k, v)
        for name, h in other.hists.items():
            mine = self.hists[name]
            for k, v in h.items():
                mine[k] = mine.get(k, 0) + v
        for k, v in other.packages.items():
            self.packages[k] = self.packages.get(k, 0) + v

    @staticmethod
    def summary(h):
        n = sum(h.values())
        if not n:
            return {"n": 0}
        vals = sorted(h.items())

        def q(p):
            want, seen = p * (n - 1), 0
            for v, c in vals:
                seen += c
                if seen > want:
                    return v
            return vals[-1][0]
        total = sum(v * c for v, c in vals)
        return {"n": n, "mean": round(total / n, 2), "min": vals[0][0], "p50": q(0.5), "p90": q(0.9),
                "p95": q(0.95), "p99": q(0.99), "max": vals[-1][0]}

    def report(self):
        c = self.counts
        groups = {}
        for k in sorted(c):
            head, _, tail = k.partition(":")
            if tail:
                groups.setdefault(head, {})[tail] = c[k]
        flat = {k: c[k] for k in sorted(c) if ":" not in k}
        out = {"totals": flat}
        out.update({k: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))) for k, v in sorted(groups.items())})
        out["distributions"] = {name: self.summary(h) for name, h in self.hists.items()}
        out["steps_kept_per_episode_histogram"] = {str(k): v for k, v in sorted(self.hists["steps_kept_per_episode"].items())}
        pk = sorted(self.packages.items(), key=lambda kv: (-kv[1], kv[0]))
        out["packages"] = {"distinct": len(pk), "episodes_by_package": dict(pk)}
        return out


# ---------------------------------------------------------------- one input file

def convert_file(job):
    """Converts one piece. Writes part files per split and returns the stats (as plain dicts)."""
    (k, path, out, splits_path, subsplits_path, wanted, keep_coords, no_steps, read_rows, reasons, limit) = job
    splits = Splits(splits_path, subsplits_path, wanted)
    stats = {w: Stats() for w in splits.wanted}
    files = {}
    for w in splits.wanted:
        d = os.path.join(out, folder(w))
        os.makedirs(d, exist_ok=True)
        files[w] = [open(os.path.join(d, ".part-%05d-%s" % (k, name)), "w", encoding="utf-8", newline="\n")
                    for name in FILES]
    info = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "records": 0, "truncated": None,
            "in_no_wanted_split": 0, "in_no_split": 0}

    def truncated(msg):
        info["truncated"] = msg
    try:
        for ep in reader.episodes(path, on_truncated=truncated):
            info["records"] += 1
            if limit and info["records"] > limit:
                info["records"] -= 1
                break
            eid = ep.episode_id
            base = splits.base(eid)
            if base is None:
                info["in_no_split"] += 1
                continue
            outs = splits.of(eid)
            if not outs:
                info["in_no_wanted_split"] += 1
                continue
            c = clean.clean_episode(ep, keep_coords=keep_coords)
            row = transcript.episode_row(c, split=base, subsplits=splits.subsplits(eid), reasons=reasons)
            log_line = json.dumps({"episode_id": eid, "status": c.status, "reason": c.reason,
                                   "steps_kept": len(c.steps), "steps_recorded": len(ep.actions), "log": c.log},
                                  ensure_ascii=False) + "\n"
            ep_line = st_lines = None
            local = Stats()
            for key, v in c.counts.items():
                local.count(key, v)
            local.see("steps_recorded_per_episode", len(ep.actions))
            if row is not None:
                pub = transcript.public(row)
                ep_line = json.dumps(pub, ensure_ascii=False) + "\n"
                local.count("rows_episode")
                local.count("rows_episode:%s" % ("complete" if row["complete"] else "cut"))
                local.see("steps_kept_per_episode", row["steps"])
                local.see("transcript_chars", row["chars"])
                for v in row["_screens_elements"]:
                    local.see("screen_elements", v)
                for v in row["_screens_chars"]:
                    local.see("screen_chars", v)
                local.count("screens_read", len(row["_screens_chars"]))
                local.count("screens_truncated_at_350", sum(1 for v in row["_screens_elements"] if v >= 350))
                for p in row["packages"]:
                    local.packages[p] = local.packages.get(p, 0) + 1
                for m in row["needs"]:
                    local.count("episode_marks:%s" % m["mark"])
                    if m["mark"] == "needs_confirm":
                        local.count("confirm_kind:%s" % m["kind"])
                        local.count("confirm_risk:%s" % m["risk"])
                if any(m["mark"] == "needs_confirm" for m in row["needs"]):
                    local.count("rows_episode_with:needs_confirm")
                if row["complete"]:
                    local.count("rows_episode_with:needs_final_report")
                if not no_steps:
                    st_lines = []
                    for r in transcript.step_rows(row, reads=read_rows):
                        st_lines.append(json.dumps(r, ensure_ascii=False) + "\n")
                        local.count("rows_step")
                        local.count("rows_step:%s" % r["turn"])
                        local.see("step_row_prompt_chars", sum(len(m["content"]) for m in r["prompt"]))
                        own = [m["mark"] for m in r["needs"] if m["message"] == len(r["prompt"])]
                        for mk in own:
                            local.count("step_marks_own:%s" % mk)
                        if any(m["message"] < len(r["prompt"]) for m in r["needs"]):
                            local.count("rows_step_with:confirm_placeholder_in_history")
            for w in outs:
                if w == "train" and base != "train":       # cannot happen; refuse rather than leak
                    raise SystemExit("REFUSED: episode %d is not a train episode" % eid)
                fe, fs, fl = files[w]
                fl.write(log_line)
                if ep_line is not None:
                    fe.write(ep_line)
                if st_lines:
                    fs.writelines(st_lines)
                stats[w].add(local)
    finally:
        for fs3 in files.values():
            for f in fs3:
                f.close()
    return k, info, {w: (s.counts, {h: list(v.items()) for h, v in s.hists.items()}, s.packages)
                     for w, s in stats.items()}


# ---------------------------------------------------------------- the command

def find_inputs(paths):
    out = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.startswith("android_control-") and "-of-" in f)
        else:
            out.append(p)
    if not out:
        raise SystemExit("no input files")
    return out


def find_beside(name, inputs, given):
    if given:
        return os.path.expanduser(given)
    for d in [os.path.dirname(os.path.abspath(inputs[0])), os.path.join(ROOT, "ac_data")]:
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise SystemExit("%s not found: give its path" % name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--split", nargs="+", default=["train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", help="splits.json")
    ap.add_argument("--subsplits", help="test_subsplits.json")
    ap.add_argument("--jobs", type=int, default=1, help="pieces converted at the same time")
    ap.add_argument("--keep_coords", action="store_true", help="keep taps no element stands for, as x/y taps")
    ap.add_argument("--no_steps", action="store_true", help="write no steps.jsonl rows")
    ap.add_argument("--read_rows", action="store_true", help="step rows for read_screen turns as well")
    ap.add_argument("--no_reasons", action="store_true", help="no needs_reason marks")
    ap.add_argument("--limit", type=int, default=0, help="at most this many records per input file (for a look)")
    a = ap.parse_args(argv)

    inputs = find_inputs(a.input)
    splits_path = find_beside("splits.json", inputs, a.splits)
    subsplits_path = find_beside("test_subsplits.json", inputs, a.subsplits)
    splits = Splits(splits_path, subsplits_path, a.split)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    jobs = [(k, p, out, splits_path, subsplits_path, splits.wanted, a.keep_coords, a.no_steps, a.read_rows,
             not a.no_reasons, a.limit) for k, p in enumerate(inputs)]
    if a.jobs > 1 and len(jobs) > 1:
        with multiprocessing.Pool(min(a.jobs, len(jobs))) as pool:
            results = pool.map(convert_file, jobs, chunksize=1)
    else:
        results = [convert_file(j) for j in jobs]
    results.sort(key=lambda r: r[0])

    totals = {}
    for w in splits.wanted:
        d = os.path.join(out, folder(w))
        st = Stats()
        for k, info, per in results:
            counts, hists, packages = per[w]
            other = Stats()
            other.counts, other.packages = counts, packages
            other.hists = {h: dict((kk, vv) for kk, vv in v) for h, v in hists.items()}
            st.add(other)
        for name in FILES:
            with open(os.path.join(d, name), "wb") as dst:
                for k, info, per in results:
                    part = os.path.join(d, ".part-%05d-%s" % (k, name))
                    with open(part, "rb") as src:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    os.remove(part)
        rep = st.report()
        rep["split"] = w
        rep["code_hash"] = code_hash()
        with open(os.path.join(d, "stats.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
            f.write("\n")
        t = rep["totals"]
        totals[w] = {k: t.get(k, 0) for k in ("episodes_in", "episodes_complete", "episodes_cut", "episodes_dropped",
                                              "steps_in", "steps_kept", "rows_episode", "rows_step")}
    manifest = {
        "code_hash": code_hash(), "hashed_files": HASHED,
        "options": {"split": splits.wanted, "keep_coords": a.keep_coords, "no_steps": a.no_steps,
                    "read_rows": a.read_rows, "reasons": not a.no_reasons, "limit": a.limit},
        "splits_file": {"name": os.path.basename(splits_path), "sha256": _sha(splits_path)},
        "subsplits_file": {"name": os.path.basename(subsplits_path), "sha256": _sha(subsplits_path)},
        "inputs": [info for k, info, per in results],
        "totals": totals,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    sys.stdout.write(json.dumps({"code_hash": manifest["code_hash"], "totals": totals,
                                 "records": sum(i["records"] for i in manifest["inputs"]),
                                 "truncated_inputs": [i["file"] for i in manifest["inputs"] if i["truncated"]]},
                                sort_keys=True) + "\n")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    main()
