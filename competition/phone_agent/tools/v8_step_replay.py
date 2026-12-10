"""Step rows replayed from a built stage-1 file into stage 2 (v8, DESIGN.md section 7: "sim step replay"), so the
last-assistant-only run also sees ordinary steps of the new phone families and of the simulator rows.

  python3 tools/v8_step_replay.py --train OUT/phone-mix-v8/train.jsonl --labels OUT/phone-mix-v8/labels.jsonl \
      --sources F21,F22,F23,F24,F25,F26,F27,sim --n 600 --seed 0 --out OUT/replay_steps.jsonl

For each source an equal share of rows is drawn (seed), and in each row one assistant message at random: the row
becomes a step row (prompt = the history before that message, completion = the message, tools = the row's list),
in build_mix --steps shape, with an episode_id naming the row and the message. Only rows whose id has no ":list"
part are used: every assistant turn of such a row was made with the row's own tool list.
"""
import argparse
import json
import random


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    srcs = a.sources.split(",")
    pool = {s: [] for s in srcs}
    with open(a.train, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] in pool and ":list" not in r["id"]:
                pool[r["source"]].append(line)
    rng = random.Random(a.seed)
    per = [a.n // len(srcs) + (k < a.n % len(srcs)) for k in range(len(srcs))]
    n = 0
    with open(a.out, "w", encoding="utf-8") as g:
        for s, m in zip(srcs, per):
            lines = sorted(pool[s])
            rng.shuffle(lines)
            for line in lines[:m]:
                r = json.loads(line)
                msgs = r["prompt"]
                idx = [i for i, x in enumerate(msgs) if x["role"] == "assistant"]
                k = rng.choice(idx)
                g.write(json.dumps({"prompt": msgs[:k], "completion": [msgs[k]], "tools": json.loads(r["tools"]),
                                    "episode_id": "%s:m%d" % (r["id"], k), "replay_of": r["id"], "source": s},
                                   ensure_ascii=False) + "\n")
                n += 1
    print(json.dumps({"rows": n, "per_source": dict(zip(srcs, per)),
                      "pool": {s: len(v) for s, v in pool.items()}}))


if __name__ == "__main__":
    main()
