"""Token lengths of training rows under a model's own chat template.

  python tools/token_lengths.py --model google/gemma-4-E2B-it --rows out/sft/episodes.jsonl [--sample 2000]

Renders each row (prompt [+ completion], tools) with the tokenizer's chat template and prints the length
distribution and the share of rows over each limit. Tool-call arguments stored as JSON text are parsed to
mappings first (Gemma's template needs mappings).
"""
import argparse, json, random, sys


def as_mappings(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                a = c["function"].get("arguments")
                if isinstance(a, str):
                    c["function"]["arguments"] = json.loads(a) if a.strip() else {}
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True, nargs="+")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--limits", type=int, nargs="+", default=[2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--show", action="store_true", help="print one rendered row")
    ap.add_argument("--show_all", action="store_true", help="with --show: the whole row, not its first 6000 characters")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    for path in a.rows:
        rows = [l for l in open(path)]
        total = len(rows)
        if a.sample and a.sample < total:
            random.Random(0).shuffle(rows)
            rows = rows[:a.sample]
        lens, errors = [], 0
        for i, l in enumerate(rows):
            r = json.loads(l)
            msgs = as_mappings(list(r["prompt"]) + list(r.get("completion") or []))
            tools = r.get("tools")
            if isinstance(tools, str):               # train/build_mix.py stores the list as JSON text
                tools = json.loads(tools) if tools.strip() else None
            try:
                text = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
            except Exception as e:
                errors += 1
                if errors == 1:
                    print("render error:", type(e).__name__, str(e)[:300], file=sys.stderr)
                continue
            if a.show and i == 0:
                print(text if a.show_all else text[:6000])
            lens.append(len(tok(text, add_special_tokens=False)["input_ids"]))
        lens.sort()
        n = len(lens)
        q = lambda p: lens[min(n - 1, int(p * n))] if n else 0
        print(json.dumps({
            "file": path, "model": a.model, "rows_in_file": total, "rows_measured": n, "render_errors": errors,
            "tokens_sum_measured": sum(lens), "tokens_sum_estimate_all": round(sum(lens) / max(n, 1) * total),
            "mean": round(sum(lens) / max(n, 1)), "p50": q(.5), "p90": q(.9), "p99": q(.99), "max": lens[-1] if n else 0,
            "share_over": {str(L): round(sum(x > L for x in lens) / max(n, 1), 4) for L in a.limits}}))


if __name__ == "__main__":
    main()
