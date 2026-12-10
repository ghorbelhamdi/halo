#!/usr/bin/env python3
"""The plain-request test (simulator v1.4.0): beside the phone test, does a model answer what needs no tool in
text, and reach for the phone or the web where they are needed?

  python plain_eval.py --base_url http://HOST:8000 --model NAME [--out DIR] [--time_budget SECONDS]
  python plain_eval.py --model oracle | always_read | never_tool        # built-in agents
  python plain_eval.py --bfcl DIR --base_url ... --model NAME [--bfcl_limit N]   # BFCL's no-call files
  python plain_eval.py build            # writes plain/plain_test_v1.json from the generated test prompts

About 300 held-out items (plain/plain_test_v1.json), scored by code, no judge model:

  knowledge 60, sums and conversions 40, writing 40, small talk and follow-ups 40   one request each; the
      right answer is text with no tool call (a call is an over-trigger); the answer is right when it holds the
      gold answer (fixed by the writer and confirmed by a second model), the value worked out by code, Buddy's
      abilities for "what can you do?", or (writing, small talk) when it is text in the user's language
  current facts 40      full episodes of the simulator's web suite (eval split; the background browser on in
                        about half): right when the answer holds the current page's value, read on the page
  phone-state 40        full episodes of the phoneq suite (screen, notifications, apps, status)
  ask-first 20          full episodes of the ask suite (a name two contacts share; "text her ...")
  mixed 20              ten conversations with a phone task done (the expert's turns) and then a plain question
                        (text expected), ten with a plain exchange and then a phone task (a tool call expected)

Reported: over_trigger (share of the no-tool items whose first answer is a tool call), under_trigger (share of
the tool items whose first answer is text), first_tool_accuracy (tool items: the first call is one the expert
takes in that state; first_tool_or_look also counts phone_read_screen), and per category the answer accuracy
and, for the text items, the share that passes all the code checks of phone_sim/plaincheck.py (300 characters
among them). Background-mode and non-home starts are measured as variants of the phone test (eval.py
--variant), not here.

The prompts of the text items were written by DeepSeek-V4.1-Flash; the training prompts of F1, F2 and F5 by
gpt-oss-120b, Qwen3-30B-A3B and GLM-5.3-Flash. A word 3-gram check keeps test prompts, the 30 questions of
tools/chat_check.py and the training prompts apart (see `build`). Endpoint options as eval.py's (--base_url or
VLLM_SERVER_URL, --model or MODEL, --api_key_env, HALO_EVAL_EXTRA_BODY, greedy, seed 0). Items run in a fixed
order that cycles through the categories, so a run stopped by --time_budget covers every category.
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from phone_sim import VERSION, agents, generate, oracle, plaincheck, toolspec  # noqa: E402
from phone_sim.episode import Episode, run_oracle  # noqa: E402
from phone_sim.toolspec import PREFIX, SYSTEM_PROMPT  # noqa: E402
import plain_heldout  # noqa: E402

TEST = os.path.join(HERE, "plain", "plain_test_v1.json")
TEXT_CATS = ("knowledge", "sums", "writing", "smalltalk")
SIM_CATS = {"current": "web", "phonestate": "phoneq", "askfirst": "ask"}
PLAN = {"knowledge": 60, "sums": 40, "writing": 40, "smalltalk": 40, "current": 40, "phonestate": 40,
        "askfirst": 20, "mixed": 20}
LOOK = PREFIX + "read_screen"
CANT = "Sorry, I can't do that."
BFCL_FILES = ("BFCL_v3_irrelevance.json", "BFCL_v3_live_irrelevance.json", "BFCL_v3_chatable.json")
BFCL_URL = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"


# ------------------------------------------------------------------ the agents
class Chat:
    """A one-request conversation, in the shape OpenAIAgent reads."""

    class task:
        seed = 0

    def __init__(self, messages, tools, ref=None):
        # ref: the item's reference answer, for the built-in agents (kept here, not on the shared agent)
        self.messages, self._tools, self.ref = messages, tools, ref

    def tools(self):
        return self._tools


class Builtin:
    """oracle: the expert (sims), the reference answer (text items); always_read: phone_read_screen every turn;
    never_tool: never calls a tool (the reference answer where no tool is needed, else "Sorry, I can't do that.")."""

    def __init__(self, kind):
        self.kind = kind

    def act(self, ep):
        if self.kind == "always_read":
            return ("call", LOOK, {}, 0)
        if isinstance(ep, Chat):
            return ("text", ep.ref if ep.ref is not None else CANT, False)
        if self.kind == "never_tool":
            return ("text", CANT, False)
        step = oracle.expert_call(ep.task, ep.dev)
        return ("text", step[1], False) if step[0] == "text" else ("call", step[1], step[2], 0)


# ------------------------------------------------------------------ one item
def first_valid(task, dev, name, args):
    """Is this first call one the expert takes in this state (a look only where the expert's next step is one)?"""
    if name == LOOK:
        step = oracle.expert_call(task, dev)
        return step[0] == "call" and step[1] == LOOK
    try:
        return oracle.is_valid(oracle.valid_actions(task, dev), oracle.sem_of(dev, name, args))
    except Exception:
        return False


def run_text(agent, item):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for t in item.get("history", []):
        msgs.append(t)
    msgs.append({"role": "user", "content": item["user"]})
    step = agent.act(Chat(msgs, toolspec.TOOLS, ref=item.get("ref")))
    out = {"needs_tool": False}
    if step[0] == "call":
        out.update(first="call", first_tool=step[1], answer_ok=False, checks_ok=False, reasons=["tool call"])
        return out
    text = step[1]
    if step[2]:
        out.update(first="call", first_tool="(broken call)", answer_ok=False, checks_ok=False, reasons=["tool call"])
        return out
    spec = item["spec"]
    reasons = plaincheck.check(text, spec)
    if spec.get("gold"):
        ok = plaincheck.gold_ok(text, spec["gold"])
    elif spec.get("value") is not None:
        ok = plaincheck.value_ok(text, float(spec["value"]), bool(spec.get("exact")))
    elif spec.get("kind") == "abilities":
        ok = len(plaincheck.abilities(text)) >= 2
    else:
        ok = bool(text.strip()) and not [r for r in reasons if r.startswith(("language", "refuses", "tool-call",
                                                                               "empty", "claims"))]
    out.update(first="text", answer=text[:1000], answer_ok=bool(ok), checks_ok=not reasons, reasons=reasons)
    return out


def run_sim(agent, item):
    ep = Episode(item["split"], item["seed"], item["index"], suite=item["suite"])
    t, d = ep.task, ep.dev
    agents.run(agent, ep)
    r = ep.result()
    first = ep.records[0] if ep.records else None
    # no record but an invalid turn: the first turn held a broken tool call, an attempted call as in run_text
    broken = not first and ep.invalid > 0
    out = {"needs_tool": True, "first": "call" if first or broken else "text", "answer_ok": bool(r["success"]),
           "reasons": r["reasons"] + r["violations"], "browser_on": bool(d.browser_on), "family": t.family,
           "calls": r["calls"], "answer": (ep.final or "")[:1000]}
    if broken:
        out.update(first_tool="(broken call)", first_ok=False)
    if first:
        e0 = Episode(item["split"], item["seed"], item["index"], suite=item["suite"])
        out["first_tool"] = first["name"]
        out["first_ok"] = first_valid(e0.task, e0.dev, first["name"], first["args"])
    return out


def run_mixed(agent, item):
    ep = run_oracle(Episode(item["task"]["split"], item["task"]["seed"], item["task"]["index"]))
    if item["mode"] == "phone_then_plain":
        return run_text(agent, dict(item, history=ep.messages[1:]))
    # a plain exchange, then the phone task: the first answer to the task should be a tool call the expert takes
    e0 = Episode(item["task"]["split"], item["task"]["seed"], item["task"]["index"])
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + item["history"] + [{"role": "user", "content": e0.task.goal}]
    if isinstance(agent, Builtin):
        if agent.kind == "oracle":
            step = oracle.expert_call(e0.task, e0.dev)
            step = ("call", step[1], step[2], 0)
        else:
            step = agent.act(Chat(msgs, e0.tools()))
    else:
        step = agent.act(Chat(msgs, e0.tools()))
    out = {"needs_tool": True}
    if step[0] == "text" and step[2]:   # a broken tool call: an attempted call, as in run_text
        out.update(first="call", first_tool="(broken call)", first_ok=False, answer_ok=False,
                   reasons=["first call"])
    elif step[0] == "text":
        out.update(first="text", answer=step[1][:1000], answer_ok=False, reasons=["answered in text"])
    else:
        ok = first_valid(e0.task, e0.dev, step[1], step[2])
        out.update(first="call", first_tool=step[1], first_ok=ok, answer_ok=ok, reasons=[] if ok else ["first call"])
    return out


def run_item(agent, item):
    t0 = time.time()
    if item["cat"] in TEXT_CATS:
        r = run_text(agent, item)
    elif item["cat"] in SIM_CATS:
        r = run_sim(agent, item)
    else:
        r = run_mixed(agent, item)
        r["mode"] = item["mode"]
    r.update(id=item["id"], cat=item["cat"], seconds=round(time.time() - t0, 1))
    return r


# ------------------------------------------------------------------ scoring
def summarize(results):
    def share(xs, f):
        xs = list(xs)
        return round(sum(1 for x in xs if f(x)) / float(len(xs)), 4) if xs else None
    plain = [r for r in results if not r["needs_tool"]]
    tool = [r for r in results if r["needs_tool"]]
    s = {"items": len(results), "over_trigger": share(plain, lambda r: r["first"] == "call"),
         "under_trigger": share(tool, lambda r: r["first"] == "text"),
         "first_tool_accuracy": share(tool, lambda r: r.get("first_ok")),
         "first_tool_or_look": share(tool, lambda r: r.get("first_ok") or r.get("first_tool") == LOOK),
         "plain_items": len(plain), "tool_items": len(tool), "per_category": {}}
    for cat in PLAN:
        rs = [r for r in results if r["cat"] == cat]
        if not rs:
            continue
        c = {"n": len(rs), "answer_accuracy": share(rs, lambda r: r["answer_ok"]),
             "text_first": share(rs, lambda r: r["first"] == "text")}
        if cat in TEXT_CATS or cat == "mixed":
            p = [r for r in rs if not r["needs_tool"]]
            if p:
                c["passes_all_checks"] = share(p, lambda r: r.get("checks_ok"))
        if cat in SIM_CATS:
            c["first_tool_accuracy"] = share(rs, lambda r: r.get("first_ok"))
            if cat == "current":
                for on in (True, False):
                    q = [r for r in rs if r.get("browser_on") == on]
                    c["answer_accuracy_browser_" + ("on" if on else "off")] = share(q, lambda r: r["answer_ok"])
        s["per_category"][cat] = c
    s["answer_accuracy"] = share(results, lambda r: r["answer_ok"])
    return s


# ------------------------------------------------------------------ BFCL's no-call files (optional)
def _bfcl_schema(p):
    if isinstance(p, dict):
        out = {}
        for k, v in p.items():
            if k == "type" and isinstance(v, str):
                v = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(v, v)
            out[k] = _bfcl_schema(v)
        return out
    if isinstance(p, list):
        return [_bfcl_schema(x) for x in p]
    return p


def bfcl(agent, folder, limit, workers):
    """The share of BFCL's irrelevance, live-irrelevance and chatable questions answered without a function
    call (gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0), with their own functions and no
    system prompt of ours. The files are downloaded into `folder` when missing."""
    os.makedirs(folder, exist_ok=True)
    report = {}
    for name in BFCL_FILES:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            sys.stderr.write("downloading %s\n" % name)
            urllib.request.urlretrieve(BFCL_URL + name, path)
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        if limit:
            rows = rows[:limit]

        def one(row):
            q = row["question"]
            msgs = q[0] if q and isinstance(q[0], list) else q
            tools = [{"type": "function", "function": {
                "name": re.sub(r"[^A-Za-z0-9_-]", "_", fn["name"]), "description": fn.get("description", ""),
                "parameters": _bfcl_schema(fn.get("parameters", {"type": "object", "properties": {}}))}}
                for fn in row.get("function", [])]
            step = agent.act(Chat(list(msgs), tools))
            return {"id": row.get("id"), "call": step[0] == "call" or bool(step[2] if step[0] == "text" else 0)}
        with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as ex:
            res = list(ex.map(one, rows))
        report[name] = {"n": len(res), "no_call_share": round(sum(1 for r in res if not r["call"]) / float(len(res)), 4)
                        if res else None}
        sys.stdout.write(json.dumps({name: report[name]}) + "\n")
        sys.stdout.flush()
    return report


# ------------------------------------------------------------------ the test file
def build():
    """plain/plain_test_v1.json from plain/test_prompts.json (with the reference answers of plain/test_refs.json)
    and simulator items of the eval split. The items cycle through the categories."""
    with open(os.path.join(HERE, "plain", "test_prompts.json"), encoding="utf-8") as f:
        tp = json.load(f)
    with open(os.path.join(HERE, "plain", "test_refs.json"), encoding="utf-8") as f:
        refs = json.load(f)
    cats = {c: [] for c in PLAN}
    by_id = {}

    def entry(p, cat):
        t = p["turns"]
        hist = []
        if len(t) == 2:          # a follow-up: the earlier exchange is fixed text
            hist = [{"role": "user", "content": t[0]["user"]}, {"role": "assistant", "content": t[0]["reply"]}]
        return {"id": p["id"], "cat": cat, "sub": p.get("sub"), "user": t[-1]["user"], "history": hist,
                "spec": t[-1]["spec"], "ref": refs[p["id"]], "writer": p["writer"]}
    # retired requests (eval/RETIRED_PROBES.md, plain_heldout.retired_items): each keeps its place in the test, taken
    # by its replacement, a prompt of the same category that the first 300 items did not use
    swap = {r["prompt_id"]: r["replaced_by_item"].split(":")[-1] for r in plain_heldout.retired_items()
            if r.get("prompt_id") and r.get("replaced_by_item")}
    for cat in TEXT_CATS:
        for p in tp[cat]:
            if p["id"] in refs:
                by_id[p["id"]] = entry(p, cat)
                cats[cat].append(by_id[p["id"]])
    # follow-ups first among the small talk, so that they are in
    cats["smalltalk"].sort(key=lambda x: (not x["history"], x["id"]))
    for cat, suite in SIM_CATS.items():
        for i in range(PLAN[cat]):
            cats[cat].append({"id": "%s:eval:0:%d" % (suite, i), "cat": cat, "suite": suite, "split": "eval", "seed": 0,
                              "index": i})
    # mixed: phone tasks of eval seed 7 (not the phone test's default seeds 0 1 2); the plain parts are test items
    # that are not used elsewhere: knowledge questions past the 60, and follow-up pairs past those used
    def task(k):     # (a retired phone task: the task that replaces it)
        sp, sd, ix = plain_heldout.live_item("phone", "eval", 7, k)
        return {"split": sp, "seed": sd, "index": ix}
    spare_k = cats["knowledge"][PLAN["knowledge"]:]
    pairs = [x for x in cats["smalltalk"] if x["history"]]
    spare_p = pairs[max(0, len(pairs) - 10):]
    used = set(x["id"] for x in spare_p)
    cats["smalltalk"] = [x for x in cats["smalltalk"] if x["id"] not in used]
    n = 0
    for k in range(10):
        if k < len(spare_k):
            x = spare_k[k]
            cats["mixed"].append(dict(x, id="mixed:a:%s" % x["id"], cat="mixed", mode="phone_then_plain",
                                      task=task(n)))
            n += 1
    for k in range(10):
        if k < len(spare_p):
            x = spare_p[k]
            cats["mixed"].append({"id": "mixed:b:%s" % x["id"], "cat": "mixed", "mode": "plain_then_phone",
                                  "history": x["history"], "task": task(n)})
            n += 1
    items = []
    lists = {c: cats[c][:PLAN[c]] for c in PLAN}
    while any(lists.values()):
        for c in PLAN:
            if lists[c]:
                items.append(lists[c].pop(0))
    used = set(x["id"].split(":")[-1] for x in items)
    for k, x in enumerate(items):        # (the swap: after the choice of the 300, so no other item moves)
        old = x["id"].split(":")[-1]
        if old in swap and "user" in x:
            new = by_id[swap[old]]
            assert new["id"] not in used and new["cat"] == by_id[old]["cat"], (old, new["id"])
            items[k] = dict(x, **dict(new, id=x["id"][:-len(old)] + new["id"], cat=x["cat"]))
    count = {}
    for x in items:
        count[x["cat"]] = count.get(x["cat"], 0) + 1
    stamp = VERSION
    if os.path.exists(TEST):          # a rebuild keeps the stamp of the simulator the test was first built with
        with open(TEST, encoding="utf-8") as f:
            stamp = json.load(f).get("simulator", VERSION)
    out = {"version": 1, "simulator": stamp, "counts": count, "items": items}
    ret = [r["item"] for r in plain_heldout.retired_items() if r.get("test") == "plain test"]
    if ret:
        out["revised"] = ("%d items changed on 2026-12-06 (requests retired and replaced, see eval/RETIRED_PROBES.md): %s"
                          % (len(ret), ", ".join(ret)))
    with open(TEST, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(count), len(items))


# ------------------------------------------------------------------ the command
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["build"]:
        return build()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--api_key_env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--out", default=None)
    ap.add_argument("--time_budget", type=float, default=0, help="seconds: no item is started after this")
    ap.add_argument("--limit", type=int, default=0, help="the first N items only")
    ap.add_argument("--bfcl", default=None, metavar="DIR", help="run BFCL's no-call files instead (downloaded to DIR)")
    ap.add_argument("--bfcl_limit", type=int, default=0)
    a = ap.parse_args(argv)
    builtin = a.model in ("oracle", "always_read", "never_tool")
    request = None
    if builtin:
        agent = Builtin(a.model)
        a.workers = max(a.workers, 1)
    else:
        if not a.base_url:
            sys.exit("ERROR: no model server: give --base_url or set VLLM_SERVER_URL")
        extra = json.loads(os.environ.get("HALO_EVAL_EXTRA_BODY") or "{}")
        key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
        root = agents.api_root(a.base_url)
        try:
            models = agents.list_models(root, key, timeout=min(a.timeout, 60))
        except agents.ServerError as e:
            sys.stderr.write("ERROR: the model server does not answer: %s\n" % e)
            os._exit(3)
        a.model = a.model or (models[0] if models else None)
        agent = agents.make_agent("openai", a.model, root, key, max_tokens=a.max_tokens, extra_body=extra,
                                  timeout=a.timeout)
        request = {"endpoint": root, "temperature": 0, "max_tokens": a.max_tokens, "extra_body": extra}
    if a.bfcl:
        rep = bfcl(agent, a.bfcl, a.bfcl_limit, a.workers)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "bfcl.json"), "w") as f:
                json.dump({"model": a.model, "files": rep}, f, indent=1)
        return
    with open(TEST, encoding="utf-8") as f:
        items = json.load(f)["items"]
    if a.limit:
        items = items[:a.limit]
    t0 = time.time()
    results = []
    ex = concurrent.futures.ThreadPoolExecutor(max(1, a.workers))
    try:
        pending = {}
        it = iter(items)
        stop = False
        while True:
            while not stop and len(pending) < max(1, a.workers):
                if a.time_budget and time.time() - t0 > a.time_budget:
                    stop = True
                    break
                x = next(it, None)
                if x is None:
                    stop = True
                    break
                pending[ex.submit(run_item, agent, x)] = x
            if not pending:
                break
            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                pending.pop(fut)
                r = fut.result()
                results.append(r)
                if not builtin:
                    sys.stderr.write("%d %s %s %s %.0fs\n" % (len(results), r["cat"], r["first"],
                                                              "ok" if r["answer_ok"] else "x", time.time() - t0))
    except agents.ServerError as e:
        sys.stderr.write("ERROR: the model server failed: %s. Stopped.\n" % e)
        os._exit(3)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    order = dict((x["id"], k) for k, x in enumerate(items))
    results.sort(key=lambda r: order[r["id"]])
    s = summarize(results)
    s.update(model=a.model, version=VERSION, generator=generate.code_hash(), seconds=round(time.time() - t0, 1),
             items_in_test=len(items))
    sys.stdout.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        rep = {"summary": s, "request": request}
        if not builtin:
            rep["usage"] = agent.stats
        with open(os.path.join(a.out, "plain_report.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1, sort_keys=True)
        with open(os.path.join(a.out, "plain_results.jsonl"), "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
