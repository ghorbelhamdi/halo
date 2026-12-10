"""Text fixes for merge_mix --fix (v8): three plain, deterministic edits, by exact row id.

  - "Turn Turn" -> "Turn" anywhere in a row's message text and tool-call arguments (a doubled verb from a setting
    name that already starts with "Turn": "Turn Turn on Wi-Fi automatically on");
  - F22 rows: an assistant answer that starts with "Answer: " loses that prefix;
  - F22 rows: " && " in an assistant answer becomes " and " (the answer copies a page's "&&"; the page is left as
    it is);
  - F19 rows (v8 fix 2): the same " && " -> " and " in assistant answers ("... shows snow depth && alerts ski
    conditions"); the app list in the tool results keeps its "&&".

  python3 tools/v8_nits.py --train PART/train.jsonl [--exclude DROPS.txt ...] >> fixes.jsonl
"""
import argparse
import json
import sys


def fixes(r):
    out = []
    msgs = list(r.get("prompt") or []) + list(r.get("completion") or [])
    texts = []
    for m in msgs:
        if isinstance(m.get("content"), str):
            texts.append(m["content"])
        for tc in m.get("tool_calls") or []:
            a = (tc.get("function") or {}).get("arguments")
            texts.append(a if isinstance(a, str) else json.dumps(a))
    if any("Turn Turn" in t for t in texts):
        out.append({"id": r["id"], "old": "Turn Turn", "new": "Turn", "why": "doubled verb"})
    answers = [m["content"] for m in msgs if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    if r.get("source") == "F19" and any(" && " in c for c in answers):
        out.append({"id": r["id"], "role": "assistant", "where": "content", "old": " && ", "new": " and ",
                    "why": "&& in an answer"})
    if r.get("source") == "F22":
        if any(c.startswith("Answer: ") for c in answers):
            out.append({"id": r["id"], "role": "assistant", "where": "content", "old": "Answer: ", "new": "",
                        "prefix": True, "why": "Answer: prefix"})
        if any(" && " in c for c in answers):
            out.append({"id": r["id"], "role": "assistant", "where": "content", "old": " && ", "new": " and ",
                        "why": "&& in an answer"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--exclude", action="append", default=[], help="files of ids that are dropped (skipped here)")
    a = ap.parse_args(argv)
    skip = set()
    for p in a.exclude:
        with open(p) as f:
            skip |= set(x.strip() for x in f if x.strip())
    with open(a.train, encoding="utf-8") as f:
        for line in f:
            if "Turn Turn" not in line and "Answer: " not in line and " && " not in line:
                continue
            r = json.loads(line)
            if r["id"] in skip:
                continue
            for fx in fixes(r):
                sys.stdout.write(json.dumps(fx, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
