"""Does the served model see a request the way the trained model saw its training rows?

  python3 tools/render_check.py --ckpt CHECKPOINT_DIR --base_url http://localhost:8000 --model NAME \
      --rows SAMPLE.jsonl [--extra_body JSON] --out render_check.json

For a model whose chat template prints the tool list as JSON (Qwen), the key order of the tools and the way
the server passes them to the template decide what the prompt is. Two checks, both exact:

1. Training side against serving side. For rows of the training file (`prompt`, `tools` as JSON text), at the
   first, a middle and the last assistant turn: the history rendered the way the trainer does it (the
   checkpoint's own chat template through transformers, tools parsed from the row, tool-call arguments as
   objects) and tokenized, against the token ids the vLLM server gives for the same history and tools sent
   as a chat request (POST /tokenize, with --extra_body merged in, as eval.py sends it). Any difference is
   printed with the text around it.
2. The eval's tools against the training rows' tools: every tool list the eval can send (phone_sim.toolspec
   tools_for, each set of loaded groups, browser on and off), written with json.dumps as the request does,
   must be the `tools` text of the rows that hold the same list; a row list that equals an eval list only
   after sorting keys is a mismatch of key order.
Exit code 0 when both hold.
"""
import argparse, copy, itertools, json, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base_url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--extra_body", default="{}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    extra = json.loads(a.extra_body)
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    rep = {"rows": len(rows), "renders": 0, "equal": 0, "different": [], "extra_body": extra}
    for r in rows:
        msgs, tools = r["prompt"], json.loads(r["tools"])
        turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        for k in sorted({turns[0], turns[len(turns) // 2], turns[-1]}):
            hist = msgs[:k]
            train = copy.deepcopy(hist)
            for m in train:
                for c in m.get("tool_calls") or []:
                    if isinstance(c["function"]["arguments"], str):
                        c["function"]["arguments"] = json.loads(c["function"]["arguments"])
            text = tok.apply_chat_template(train, tools=tools or None, add_generation_prompt=True, tokenize=False)
            want = tok(text, add_special_tokens=False)["input_ids"]
            body = {"model": a.model, "messages": hist, "add_generation_prompt": True, "add_special_tokens": False}
            if tools:
                body["tools"] = tools
            body.update(extra)
            got = post(a.base_url.rstrip("/") + "/tokenize", body)["tokens"]
            rep["renders"] += 1
            if got == want:
                rep["equal"] += 1
            else:
                n = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                rep["different"].append({"id": r["id"], "turn": k, "first_difference_at_token": n,
                                         "tokens": [len(want), len(got)],
                                         "trained": tok.decode(want[max(0, n - 30):n + 40]),
                                         "served": tok.decode(got[max(0, n - 30):n + 40])})
    # 2. the eval's tool lists against the rows' tools texts
    from phone_sim import toolspec
    groups = list(toolspec.GROUP_NAMES)
    lists = {}
    for b in (False, True):
        for n in range(len(groups) + 1):
            for g in itertools.combinations(groups, n):
                t = toolspec.tools_for(g, b)
                lists.setdefault(json.dumps(t, ensure_ascii=False), (g, b))
    by_sorted = {json.dumps(json.loads(k), ensure_ascii=False, sort_keys=True): k for k in lists}
    seen, exact, order_only, other = set(), 0, [], 0
    for r in rows:
        t = r["tools"]
        if t in seen or t == "[]":
            continue
        seen.add(t)
        if t in lists:
            exact += 1
        elif json.dumps(json.loads(t), ensure_ascii=False, sort_keys=True) in by_sorted:
            order_only.append(r["id"])
        else:
            other += 1          # a list the eval never sends (other people's functions, an older simulator's list)
    rep["eval_tool_lists"] = len(lists)
    rep["row_tool_lists"] = {"distinct": len(seen), "equal_to_an_eval_list": exact,
                             "equal_only_after_sorting_keys": order_only, "not_an_eval_list": other}
    rep["core_list_in_rows"] = json.dumps(toolspec.tools_for(()), ensure_ascii=False) in seen
    rep["ok"] = not rep["different"] and not order_only and rep["core_list_in_rows"]
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("RENDER CHECK", json.dumps({k: (v if k != "different" else len(v)) for k, v in rep.items()}))
    for d in rep["different"][:3]:
        print("DIFFERENT", json.dumps(d, ensure_ascii=False)[:1500])
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
