"""Hashed needles for held-out texts that must not be written down anywhere public (v8, DESIGN.md section 8).

The investigation replayed real phone turns (D). Their user questions may not go into git or onto another machine
as text, but no training file may hold them either. This writes, from a private JSON file of strings (or of
sessions with `turns`), only hashes: the hash of each normalised question (exact user-turn matches) and the hashes
of its word 3-grams (near-duplicates, Jaccard >= 0.8), as contamination.py reads them.

  python3 tools/v8_private_needles.py --src PRIVATE.json --out plain/heldout_private.hashes.json [--min_words 4]

Questions under --min_words words ("yes", "try again") are left out: as a whole turn they are ordinary chat.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import contamination as C  # noqa: E402


def questions(src):
    with open(src, encoding="utf-8") as f:
        d = json.load(f)
    out = []
    for x in d if isinstance(d, list) else d.get("questions", []):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict) and "turns" in x:
            out += [t.get("text") or "" for t in x["turns"] if t.get("role") == "user"]
    return [q for q in out if q and q.strip()]


def hashes(qs, min_words=4):
    import hashlib
    exact, near = set(), []
    for q in qs:
        if len(C.toks(q)) < min_words:
            continue
        exact.add(hashlib.sha256(("v8-needle:" + C.turn_norm(q)).encode()).hexdigest())
        if len(C.toks(q)) >= 5:
            near.append(sorted(set(C.gram_hash(g) for g in C.grams(C.toks(q), 3))))
    return {"exact": sorted(exact), "near": near, "note": "hashes only (tools/v8_private_needles.py)"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_words", type=int, default=4)
    a = ap.parse_args(argv)
    h = hashes(questions(a.src), a.min_words)
    with open(a.out, "w") as f:
        json.dump(h, f)
    print(json.dumps({"exact": len(h["exact"]), "near": len(h["near"])}))


if __name__ == "__main__":
    main()
