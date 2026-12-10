#!/usr/bin/env python3
"""Hashes of existing items, to show that a change to the simulator leaves them byte-identical.

  python3 tools/regress_hashes.py --n 12 > tests/regress_items.json        # before the change
  python3 -m unittest tests.test_safety7.Regression                        # after it

For each suite of generate.SUITES and each start state (none, background, start) it builds items 0..n-1 of
eval seed 0, dev seed 500000 and train seed 1000000 and hashes the spec, the first screen (read_screen at the
start) and the expert's whole conversation (messages and the scored result)."""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_sim import generate  # noqa: E402
from phone_sim.episode import Episode, run_oracle  # noqa: E402

SEEDS = (("eval", 0), ("dev", 500000), ("train", 1000000))
VARIANTS = (None, "background", "start")


def item_hash(split, seed, index, suite, variant):
    task, dev = generate.build(split, seed, index, variant, suite)
    first = dev.read_screen()
    ep = run_oracle(Episode(split, seed, index, budget=10 ** 6, variant=variant, suite=suite))
    res = ep.result()
    blob = json.dumps([generate.spec(task), first, ep.messages, res], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def all_hashes(n, suites=None):
    out = {}
    for suite in suites or generate.SUITES:
        for variant in VARIANTS:
            for split, seed in SEEDS:
                key = "%s:%s:%s:%d" % (suite, variant or "-", split, seed)
                out[key] = [item_hash(split, seed, i, suite, variant) for i in range(n)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    print(json.dumps({"n": a.n, "hashes": all_hashes(a.n)}, indent=0, sort_keys=True))


if __name__ == "__main__":
    main()
