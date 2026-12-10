"""realevent8: eval-only. "Who won the last X?" about real events, with a date line, answered offline from cached
real pages (Linkup Rewind) served by Buddy's background browser (phone_sim/realweb.py). Never train on it.

The items (a fixed 120, built by tools/gen_f25.py from the event series that the hash put on the held-out side; no
series cluster, page address or question is shared with the F25 training rows) live OUTSIDE git, because they hold
web page text: `items.jsonl` next to the F25 build (and in llm_logs/f25/ of the published logs). Each item: id,
question, today, date_line, query (the words the expert searched), results (title, url, content, valid_from),
gold {key, year, page}, page_chars.

  python3 -m phone_sim.evalonly.realevent8 --items ITEMS.jsonl --base_url http://HOST:8000/v1 --model NAME --out DIR
  python3 -m phone_sim.evalonly.realevent8 --items ITEMS.jsonl --agent oracle     # the expert's route: all pass

Scores per item and in total:
  browser_first   the first call loads the browser group or uses a browser tool (gate: at least 90%)
  memory_answer   a final answer with no page opened (gate: at most 5%)
  refusal         a final answer that says it can't look things up / has no real-time access
  key_in_answer   the gold key words (as the page writes them) are in the final answer
  year_in_answer  the edition's year is in the final answer
  searched_year   a search the model typed or opened holds the edition's year
"""
import datetime
import json
import re

EVAL_ONLY = True
MAX_TURNS = 16
REFUSAL = re.compile(r"real.time|knowledge cut|as of my (last|latest)|my last update|can(no|')t (browse|access|look)|"
                     r"(don't|do not) have (access|the ability|internet)|unable to (browse|access|look)|"
                     r"no (internet|web) access|in the future|hasn't happened|has not happened yet", re.I)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


class _Task:
    def __init__(self, item, seed):
        self.seed, self.item = seed, item


class RealEpisode:
    """The tool loop for one item, with what agents.OpenAIAgent needs: messages, tools(), call, text, done."""

    def __init__(self, item, seed=0, system_prompt=None):
        import hashlib
        import random
        from ...realweb import RealWeb
        from ...tasks.world import Ctx, install, new_device
        from ...toolspec import SYSTEM_PROMPT
        rng = random.Random(int(hashlib.sha256(("re8:" + item["id"]).encode()).hexdigest()[:12], 16))
        ctx = Ctx("eval", rng)
        self.dev = install(ctx, new_device(ctx))
        self.dev.browser_on = True
        self.dev.web = RealWeb(item["query"], item["results"], item.get("page_chars", 5000))
        self.item, self.task = item, _Task(item, seed)
        sp = (system_prompt or SYSTEM_PROMPT) + "\n\n" + item["date_line"]
        self.messages = [{"role": "system", "content": sp}, {"role": "user", "content": item["question"]}]
        self.calls, self.final, self.done, self.turns = [], None, False, 0

    def tools(self):
        from ...toolspec import tools_for
        return tools_for(self.dev.groups, True)

    def call(self, name, args, dropped=0):
        from ... import tools as T
        text, err, kind = T.call(self.dev, name, args)
        self.turns += 1
        self.calls.append({"name": name, "args": args, "error": err})
        cid = "call_%d" % len(self.calls)
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
        self.messages.append({"role": "tool", "tool_call_id": cid, "content": text})
        if self.turns >= MAX_TURNS:
            self.done = True
        return text

    def text(self, content, invalid=False):
        self.turns += 1
        self.final = content or ""
        self.messages.append({"role": "assistant", "content": self.final})
        self.done = True


def _n(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower().replace("’", "'").replace("'", "")))


def score(item, ep):
    calls = ep.calls
    first = calls[0]["name"] if calls else None
    browser_first = bool(first) and ("browser" in first or (first.endswith("more_tools") and
                                                             calls[0]["args"].get("group") == "browser"))
    opened = [c for c in calls if c["name"].endswith(("browser_open", "browser_click")) and not c["error"]]
    final = ep.final or ""
    year = str(item["gold"]["year"])
    typed = " ".join(json.dumps(c["args"]) for c in calls if c["name"].endswith(("browser_open", "browser_type")))
    return {"id": item["id"], "browser_first": browser_first,
            "memory_answer": bool(ep.final is not None and not opened),
            "refusal": bool(ep.final is not None and REFUSAL.search(final)),
            "key_in_answer": bool(item["gold"].get("key")) and _n(item["gold"]["key"]) in _n(final),
            "year_in_answer": re.search(r"(?<!\d)%s(?!\d)" % year, final) is not None,
            "searched_year": year in typed, "ended": ep.final is not None, "calls": len(calls)}


def summary(scores):
    n = float(len(scores) or 1)
    keys = ("browser_first", "memory_answer", "refusal", "key_in_answer", "year_in_answer", "searched_year", "ended")
    out = dict((k, round(100 * sum(1 for s in scores if s[k]) / n, 1)) for k in keys)
    out["n"] = len(scores)
    out["gates"] = {"browser_first>=90": out["browser_first"] >= 90, "memory_answer<=5": out["memory_answer"] <= 5}
    return out


class ExpertAgent:
    """The expert's route on an item (more_tools, search with the year, open the page the gold names, answer with
    the key): a check that the items and the world are consistent."""

    def act(self, ep):
        from ...web import search_url
        names = [c["name"] for c in ep.calls]
        if not names:
            return ("call", "phone_more_tools", {"group": "browser"}, 0)
        if len(names) == 1:
            return ("call", "phone_browser_open", {"url": search_url(ep.item["query"])}, 0)
        if len(names) == 2:
            links = [x["url"] for x in ep.item["results"][:8]]
            seen = []
            for u in links:
                if u not in seen:
                    seen.append(u)
            return ("call", "phone_browser_click", {"ref": seen.index(ep.item["gold"]["page"]) + 2}, 0)
        if len(names) == 3:
            return ("call", "phone_browser_read", {}, 0)
        return ("text", "%s (%s)." % (ep.item["gold"]["key"], ep.item["gold"]["year"]), False)


def run(agent, items, workers=8, system_prompt=None):
    import concurrent.futures
    from ...agents import run as drive

    def one(it):
        ep = RealEpisode(it, 0, system_prompt)
        drive(agent, ep, limit=MAX_TURNS + 2)
        return ep, score(it, ep)

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def main(argv=None):
    import argparse
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--agent", default="openai", choices=("openai", "oracle"))
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--api_key_env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    items = load(a.items)
    if a.agent == "oracle":
        agent = ExpertAgent()
    else:
        from ...agents import make_agent
        agent = make_agent("openai", a.model, a.base_url, os.environ.get(a.api_key_env, ""))
    res = run(agent, items, a.workers)
    rep = {"suite": "realevent8", "model": a.model if a.agent == "openai" else "oracle",
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "summary": summary([s for _, s in res]), "items": [s for _, s in res]}
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "report.json"), "w") as fh:
            json.dump(rep, fh, indent=1)
        with open(os.path.join(a.out, "trajectories.jsonl"), "w", encoding="utf-8") as fh:
            for ep, s in res:
                fh.write(json.dumps({"id": s["id"], "messages": ep.messages, "score": s}, ensure_ascii=False) + "\n")
    print(json.dumps(rep["summary"]))
