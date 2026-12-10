"""Token gate of the v8 build (DESIGN.md section 8): every row of a built train.jsonl (four columns) rendered with
the model's chat template and its tool list, counted, and the rows over the limit listed.

  python3 tools/v8_tokens.py --model google/gemma-4-E2B-it --train OUT/train.jsonl --limit 15500 --out tokens.json

Writes {"rows", "over": [ids], "by_source": {source: {n, mean, p50, p99, max, over}}}. Tool-call arguments stored
as JSON text are parsed to mappings first (tools/token_lengths.py).
"""
import argparse
import json
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from token_lengths import as_mappings  # noqa: E402

_TOK = None


def _init(model):
    global _TOK
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(model)


def _count(line):
    r = json.loads(line)
    ids = _TOK.apply_chat_template(as_mappings(r["prompt"]), tools=json.loads(r["tools"]) or None, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return r["id"], r["source"], len(ids)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--train", required=True)
    ap.add_argument("--limit", type=int, default=15500)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with open(a.train, encoding="utf-8") as f:
        lines = f.readlines()
    with multiprocessing.Pool(a.workers or os.cpu_count(), initializer=_init, initargs=(a.model,)) as pool:
        res = pool.map(_count, lines, chunksize=16)
    by = {}
    for rid, src, n in res:
        by.setdefault(src, []).append(n)
    stats = {}
    for src, v in sorted(by.items()):
        s = sorted(v)
        stats[src] = {"n": len(s), "mean": round(sum(s) / len(s)), "p50": s[len(s) // 2],
                      "p99": s[min(len(s) - 1, int(len(s) * 0.99))], "max": s[-1],
                      "over": sum(1 for x in s if x > a.limit)}
    rep = {"rows": len(res), "limit": a.limit, "model": a.model, "total_tokens": sum(n for _, _, n in res),
           "over": [rid for rid, _, n in res if n > a.limit], "by_source": stats}
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({"rows": rep["rows"], "over": len(rep["over"]), "total_tokens": rep["total_tokens"],
                      "by_source": stats}))


if __name__ == "__main__":
    main()
