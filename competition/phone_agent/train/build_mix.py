"""Build the training file from conversation rows of several sources.

  python train/build_mix.py --out out/phone-mix \
      --source sim=out/sft/episodes.jsonl \
      --source androidcontrol=/path/to/v1_filled/train/episodes.jsonl [--only_complete androidcontrol] \
      [--limit androidcontrol=8000] [--seed 0]

  python train/build_mix.py --out out/phone-recovery --steps sim=out/sft/steps.jsonl --only_source recovery

The built file is then scanned for held-out texts (`contamination.py --train_file`, as a subprocess): on any hit
it is renamed train.jsonl.contaminated and the build exits 1. --no_scan is for tests only.

With --steps the inputs are step rows (`prompt` = the history, `completion` = the one assistant turn to
learn): each becomes a conversation that ends with that turn, for a run with `train_on_last_assistant_only`
(the mistake in the history is then never in the loss). --only_source keeps the rows with that `source`.

Each input row has `prompt` (the whole conversation in OpenAI message shape) and `tools`. The output rows
all have the same four columns, so sources with different metadata can be mixed by the trainer:
`prompt`, `tools` (JSON text: a per-row list of differently shaped schemas would otherwise be padded with
nulls by the Arrow loader), `source`, `id`. Rows are shuffled with the seed; `manifest.json` records the
inputs (path, size, SHA-256), the counts per source and the options.

A conversation whose tool list changed on the way (`tool_lists`: phone_more_tools loaded a group, as in the web
rows of phone-mix-v2) gives one row per list (the tool list in force at each step): the conversation up to
the last assistant turn made with that list, with that list as `tools`; the last of them is the whole
conversation. The turns before a change are then in the loss of more than one row (the more_tools call itself
twice: once with the list it was made with, once as history of the longer list). The rows of phone-mix-v1 have
no such changes. `--one_list` keeps the old behaviour (one row, the first list).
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


def clean_message(m):
    """Keeps the fields a chat template reads; drops per-message metadata."""
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"id": c.get("id"), "type": "function",
                              "function": {"name": c["function"]["name"],
                                           "arguments": c["function"]["arguments"]
                                           if isinstance(c["function"]["arguments"], str)
                                           else json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                             for c in m["tool_calls"]]
    if m["role"] == "tool":
        out["tool_call_id"] = m.get("tool_call_id")
    return out


def row_id(source, r, n):
    for keys in (("split", "seed", "index"), ("episode_id",)):
        if all(k in r for k in keys):
            return "%s:%s" % (source, ":".join(str(r[k]) for k in keys))
    return "%s:%d" % (source, n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--steps", action="append", default=[], metavar="NAME=PATH", help="step rows (see above)")
    ap.add_argument("--only_source", default="", help="with --steps: keep rows whose `source` is this")
    ap.add_argument("--only_complete", action="append", default=[], metavar="NAME",
                    help="keep only rows whose `complete` is true (conversations that end with a report)")
    ap.add_argument("--limit", action="append", default=[], metavar="NAME=N", help="at most N rows of a source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--one_list", action="store_true", help="a row whose tool list changed stays one row (first list)")
    ap.add_argument("--tool_keys", choices=["sorted", "natural"], default="sorted",
                    help="key order inside each tool of the `tools` text. `natural` keeps the order of the source "
                         "(type, function: name, description, parameters), which is what a client sends; a chat "
                         "template that prints the tool list as JSON (Qwen) then renders training rows and served "
                         "requests alike. `sorted` is what phone-mix-v1 was built with.")
    ap.add_argument("--no_scan", action="store_true", help="skip the contamination gate (tests only)")
    ap.add_argument("--require_probes", action="store_true", help="the gate fails when the probe questions are missing")
    a = ap.parse_args(argv)
    limits = dict((x.split("=")[0], int(x.split("=")[1])) for x in a.limit)
    rng = random.Random(a.seed)
    rows, manifest = [], {"seed": a.seed, "tool_keys": a.tool_keys, "sources": {}}
    assert a.source or a.steps, "give --source or --steps"
    for spec, is_steps in [(x, False) for x in a.source] + [(x, True) for x in a.steps]:
        name, path = spec.split("=", 1)
        kept, seen, incomplete, bad, trimmed, other, segs = [], 0, 0, 0, 0, 0, 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                seen += 1
                if eval_only_row(line):
                    raise SystemExit("REFUSED: %s line %d is a row of an eval-only suite (safety7)" % (path, seen))
                if name in a.only_complete and not r.get("complete", True):
                    incomplete += 1
                    continue
                if is_steps and a.only_source and r.get("source") != a.only_source:
                    other += 1
                    continue
                msgs = [clean_message(m) for m in list(r["prompt"]) + (list(r["completion"]) if is_steps else [])]
                parts = [(len(msgs), r["tools"], "")]
                if r.get("tool_lists") and not is_steps and not a.one_list:
                    # one row per tool list: up to the next change, with the list in force there
                    lists = [(0, r["tools"])] + [(c["from_message"], c["tools"]) for c in r["tool_lists"]]
                    parts = [(lists[k + 1][0] if k + 1 < len(lists) else len(msgs), t, ":list%d" % k if k else "")
                             for k, (_, t) in enumerate(lists)]
                    segs += len(parts) - 1
                for end, tools, tag in parts:
                    seg = msgs[:end]
                    trimmed_here = False
                    while seg and seg[-1]["role"] != "assistant":
                        seg.pop()        # a cut conversation ends on a tool result: nothing after the last call trains
                        trimmed_here = True
                    if not any(m["role"] == "assistant" for m in seg):
                        bad += 1
                        continue
                    trimmed += trimmed_here and end == len(msgs)
                    kept.append({"prompt": seg, "tools": json.dumps(tools, ensure_ascii=False, sort_keys=a.tool_keys == "sorted"),
                                 "source": name, "id": row_id(name, r, seen) + (":step%d" % seen if is_steps else "") + tag})
        if name in limits and len(kept) > limits[name]:
            random.Random("%d:%s" % (a.seed, name)).shuffle(kept)
            kept = kept[:limits[name]]
        manifest["sources"][name] = {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path),
                                     "rows_in_file": seen, "rows_kept": len(kept), "dropped_incomplete": incomplete,
                                     "dropped_without_assistant_turn": bad, "trailing_messages_trimmed": trimmed,
                                     "only_complete": name in a.only_complete, "limit": limits.get(name),
                                     "step_rows": is_steps, "dropped_other_source": other,
                                     "rows_added_for_tool_list_changes": segs}
        rows.extend(kept)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate row ids"
    rng.shuffle(rows)
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "train.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    manifest["rows"] = len(rows)
    manifest["train_sha256"] = sha256(out)
    manifest["contamination"] = "skipped (--no_scan)" if a.no_scan else contamination_gate(a.out, a.require_probes)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(json.dumps({"rows": len(rows), "by_source": {k: v["rows_kept"] for k, v in manifest["sources"].items()}}))


if __name__ == "__main__":
    main()
