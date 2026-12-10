#!/usr/bin/env python3
"""A digest of generated items and their expert episodes, to show that a code change left them as they were.

  python tools/golden_items.py            # prints the current digests

For each (split, seed, n) below: the first n items' specs (goal, gold, family, level, features), and the whole
expert conversation of each (every tool call, every tool result, the final answer, the tool list at each
step), hashed. tests/golden_v130.json holds the digests the tests compare against, and is edited by hand:
  - "eval:1:60@v170" and "train:1000000:120@v170": the digests of the current simulator (tests/test_v14.py)
  - "eval:1:60": the digest of v1.3.0, which the current code gives with the Device line of device_status left
    out (tests/test_v17.py)
This script prints the first two under those names. It does not write the file: as it runs, it cannot give the
v1.3.0 digest, which only comes back with the Device line patched out."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from phone_sim import generate  # noqa: E402
from phone_sim.episode import Episode, run_oracle  # noqa: E402

SETS = [("eval", 1, 60), ("train", 1000000, 120)]
TAG = "@v170"   # the simulator version of the digests in tests/golden_v130.json


def digest(split, seed, n):
    h = hashlib.sha256()
    for i in range(n):
        task, _ = generate.build(split, seed, i)
        s = generate.spec(task)
        s.pop("version", None)
        h.update(json.dumps(s, sort_keys=True, ensure_ascii=False).encode())
        ep = run_oracle(Episode(split, seed, i, budget=10 ** 6))
        h.update(json.dumps(ep.messages, sort_keys=True, ensure_ascii=False).encode())
        h.update(json.dumps(ep.groups_by_turn()).encode())
        r = ep.result()
        h.update(json.dumps([r["success"], r["done"], r["calls"]]).encode())
    return h.hexdigest()


def main():
    out = {"%s:%d:%d" % s + TAG: digest(*s) for s in SETS}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
