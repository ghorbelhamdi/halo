"""A built mix with sorted tool keys, written again with the tools' natural key order (what
`train/build_mix.py --tool_keys natural` writes), without building the whole chain of mixes again.

Why: Qwen's chat template prints the tool list as JSON, so the key order in the rows has to be the one a client
sends (see train/sft-qwen3.5.yaml). The mixes since v3 were built with sorted keys only, and a sorted list has
lost the order. It is taken back from the sources:

  python3 tools/natural_keys.py collect --out lists.json SOURCE.jsonl ...       # episode files (tools, tool_lists)
  python3 tools/natural_keys.py apply --mix MIX/train.jsonl --lists lists.json [--lists more.json] \
      --f9_prompts plain/f9_prompts.jsonl --out MIXn [--check_against OTHERn/train.jsonl]

collect: every tool list of the source rows (`tools` and the lists in `tool_lists`), as
{sorted text: natural text}, both written with build_mix.py's own json.dumps call. Two sources that give one
sorted text two natural orders stop the run.
apply: each row's `tools` text is replaced by the natural text of the same list; F9's rows (other people's
functions, a list per row) take theirs from the request file through build_f9.py's own tools_of(), matched by
the user's text and the sorted list. Nothing else of a row is touched and the rows keep their order. Checked
for every row: the old line is what json.dumps gives for the parsed row (so only `tools` differs in the new
line), and the new list equals the old one as parsed JSON. --check_against: rows with the same id in a mix that
build_mix.py itself built with --tool_keys natural must have the same `tools` text.
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def dumps(tools, sort):
    return json.dumps(tools, ensure_ascii=False, sort_keys=sort)     # build_mix.py's call


def add(m, tools, where):
    k, v = dumps(tools, True), dumps(tools, False)
    if m.setdefault(k, v) != v:
        raise SystemExit("TWO NATURAL ORDERS for one tool list (%s)" % where)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(a):
    m = {}
    for p in a.sources:
        n = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                n += 1
                add(m, r["tools"], p)
                for c in r.get("tool_lists") or []:
                    add(m, c["tools"], p)
        print("%s: %d rows, %d lists so far" % (p, n, len(m)))
    json.dump(m, open(a.out, "w"), ensure_ascii=False)


def apply(a):
    m = {}
    for p in a.lists:
        for k, v in json.load(open(p)).items():
            assert dumps(json.loads(v), True) == k
            if m.setdefault(k, v) != v:
                raise SystemExit("TWO NATURAL ORDERS for one tool list (%s)" % p)
    f9 = {}
    if a.f9_prompts:
        sys.path.insert(0, HERE)
        from build_f9 import tools_of
        for line in open(a.f9_prompts, encoding="utf-8"):
            it = json.loads(line)
            t = tools_of(it["functions"])
            k = (it["user"], dumps(t, True))
            if f9.setdefault(k, dumps(t, False)) != dumps(t, False):
                raise SystemExit("F9: one request and list with two natural orders (%s)" % it["id"])
    other = {}
    if a.check_against:
        for line in open(a.check_against, encoding="utf-8"):
            r = json.loads(line)
            other[r["id"]] = r["tools"]
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "train.jsonl")
    rows = changed = same = checked = 0
    by = {}
    ids_in, ids_out = hashlib.sha256(), hashlib.sha256()
    with open(a.mix, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            assert json.dumps(r, ensure_ascii=False) + "\n" == line, "row %s is not in json.dumps form" % r["id"]
            old = r["tools"]
            if r["source"] == "F9":
                new = f9.get((r["prompt"][0]["content"], old))
            elif old == "[]":
                new = old
            else:
                new = m.get(old)
            if new is None:
                raise SystemExit("NO NATURAL ORDER KNOWN for the tool list of row %s" % r["id"])
            assert json.loads(new) == json.loads(old) and dumps(json.loads(new), True) == old, r["id"]
            if r["id"] in other:
                assert other[r["id"]] == new, "row %s differs from --check_against" % r["id"]
                checked += 1
            ids_in.update((r["id"] + "\n").encode())
            r["tools"] = new
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
            ids_out.update((r["id"] + "\n").encode())
            rows += 1
            changed += new != old
            same += new == old
            s = by.setdefault(r["source"], [0, 0])
            s[0] += 1
            s[1] += new != old
    manifest = {"made_by": "tools/natural_keys.py", "tool_keys": "natural", "from": a.mix, "from_sha256": sha256(a.mix),
                "rows": rows, "rows_with_other_tools_text": changed, "rows_with_the_same_tools_text": same,
                "rows_equal_to_check_against": checked, "check_against": a.check_against or None,
                "ids_in_order_sha256": ids_out.hexdigest(), "ids_same_and_same_order": ids_in.hexdigest() == ids_out.hexdigest(),
                "by_source_rows_changed": by, "train_sha256": sha256(out)}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("sources", nargs="+")
    p = sub.add_parser("apply")
    p.add_argument("--mix", required=True)
    p.add_argument("--lists", action="append", required=True)
    p.add_argument("--f9_prompts", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--check_against", default="")
    a = ap.parse_args()
    {"collect": collect, "apply": apply}[a.cmd](a)
