"""F25 rows with OpenCode's harness (v8, DESIGN.md B7 (i) and section 4: 50% of F25 with the harness).

tools/gen_f25.py writes every row with the lite prompt and the date line appended, and marks half of them
`harness_target: opencode`. This renders those rows as OpenCode sends them (tools/render_opencode.py): the lite
prompt without the appended date line goes into the harness, which carries the same date line in its own place;
the tool lists become OpenCode's (with `skill`, sorted by name). The synthetic parts are drawn from a hash of the
row's episode id, so the output is the same on every run. Labels of the rendered rows get harness: opencode.

  python3 tools/f25_harness.py --rows F25.jsonl --labels labels.jsonl --out_rows F25.h.jsonl --out_labels labels.h.jsonl
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import render_opencode as OC  # noqa: E402


def render(row):
    today = datetime.date.fromisoformat(row["today"])
    sys_msg = row["prompt"][0]["content"]
    suffix = "\n\n" + row["date_line"]
    assert row["date_line"] == OC.date_line(today), row["episode_id"]
    assert sys_msg.endswith(suffix), row["episode_id"]
    base = dict(row, prompt=[dict(row["prompt"][0], content=sys_msg[:-len(suffix)])] + row["prompt"][1:])
    rng = random.Random(int(hashlib.sha256(("f25-harness:" + row["episode_id"]).encode()).hexdigest()[:16], 16))
    out = OC.render_row(base, rng, today)
    assert out["prompt"][0]["content"].count(row["date_line"]) == 1
    out["harness"] = "opencode"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out_rows", required=True)
    ap.add_argument("--out_labels", required=True)
    a = ap.parse_args(argv)
    done = set()
    n = 0
    with open(a.rows, encoding="utf-8") as f, open(a.out_rows, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            if r.get("harness_target") == "opencode":
                r = render(r)
                done.add("F25:%s:%d:%d" % (r["split"], r["seed"], r["index"]))
                n += 1
            else:
                r["harness"] = "lite"
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    m = 0
    with open(a.labels, encoding="utf-8") as f, open(a.out_labels, "w", encoding="utf-8") as g:
        for line in f:
            x = json.loads(line)
            if x["id"].split(":list")[0] in done:
                x["harness"] = "opencode"
                m += 1
            g.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(json.dumps({"rendered_rows": n, "labels_set_opencode": m}))


if __name__ == "__main__":
    main()
