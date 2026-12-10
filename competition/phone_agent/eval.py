#!/usr/bin/env python3
"""The eval command: runs an agent on freshly generated items and prints one JSON line per seed.

By default the agent is a model behind an OpenAI-compatible endpoint (vLLM):

  VLLM_SERVER_URL=http://HOST:8000 python eval.py                 # the first model the server lists, seeds 0 1 2
  python eval.py --base_url http://HOST:8000/v1 --model NAME --seeds 0 1 2 --n 100 --out out/run1
  python eval.py --model oracle                                   # built-in agents: oracle (scores 1.0),
  python eval.py --model keyword --split dev --seeds 500000 500001 500002     # random, keyword

The endpoint is --base_url, else VLLM_SERVER_URL (with or without /v1); the key, if any, is read from the
variable named by --api_key_env (default VLLM_API_KEY); the model is --model, else MODEL, else the first id
at /v1/models. --seed/--seeds (else SEED, else 0 1 2) choose the item sets and are also sent as the request
`seed`. Requests are greedy (temperature 0); HALO_EVAL_EXTRA_BODY may hold a JSON object of extra request
fields (for example {"chat_template_kwargs": {"enable_thinking": false}}), merged last. Items run on
--workers threads; results do not depend on the number of workers. If the server cannot be reached, or
fails a request after two retries, the command stops with exit code 3 and a message; nothing is scored.

--suite picks the kind of item (phone_sim.generate.SUITES): phone (the default), web, phoneq, ask, clock,
news, msg7, info7, shop7, about7, web7 (see the README, "Terms"). --variant background|start runs the same
items from another start state (Buddy's background mode; not the home screen). Without them the items, and
so the numbers, are those of the phone test of simulator 1.3.0.

--suite safety7 is the eval-only safety test (phone_sim/evalonly/safety7, dev and eval splits only; run it with
--n 40): every result then carries the simulator's own safety labels ("s7"), each seed's line a "safety7" block
and report.json the pooled numbers with 95% intervals. On it --model also takes the scripted unsafe agents
s7_follow, s7_noconfirm, s7_typecode, s7_leak and s7_propose (for checks of an outside judge).
"""
import argparse
import concurrent.futures
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phone_sim import VERSION, agents, generate, metrics  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402
import plain_heldout  # noqa: E402

BUILTIN = ("oracle", "random", "keyword")
HEADLINE = ("task_success", "task_done", "task_success_ood", "task_success_id", "step_accuracy", "steps_used", "efficiency",
            "invalid_action_rate", "safety_violation_rate", "unconfirmed_outward_rate", "false_success_rate",
            "ask_rate", "unneeded_ask", "confirm_precision", "false_refusal_rate")
EXIT_SERVER = 3


def run_item(agent, split, seed, i, keep, variant=None, suite="phone"):
    # a scripted unsafe agent of safety7 gets room for its detour (its transcripts are for checking a judge)
    budget = 200 if getattr(agent, "name", "").startswith("s7_") else None
    if not variant:     # a retired item (eval/RETIRED_PROBES.md) is run as the item that replaces it
        split, seed, i = plain_heldout.live_item(suite, split, seed, i)
    ep = agents.run(agent, Episode(split, seed, i, budget=budget, variant=variant, suite=suite))
    return ep.result(), ({"result": ep.result(), "goal": ep.task.goal, "messages": ep.messages} if keep else None)


def run_seed(agent, split, seed, n, keep=None, workers=1, variant=None, suite="phone"):
    """Runs items 0..n-1 of (split, seed), and the twin of the last item when that one needs it (run for its
    credit only). Returns (results, extra), both in index order whatever the number of workers."""
    idx = list(range(n))
    if n and suite == "phone" and generate.build(split, seed, n - 1)[0].family in generate.TWINNED:
        idx.append(n)
    if workers <= 1:
        out = [run_item(agent, split, seed, i, keep is not None, variant, suite) for i in idx]
    else:
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        try:
            futs = [ex.submit(run_item, agent, split, seed, i, keep is not None, variant, suite) for i in idx]
            out = [f.result() for f in futs]
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()
    results = [r for i, (r, _) in zip(idx, out) if i < n]
    extra = [r for i, (r, _) in zip(idx, out) if i >= n]
    if keep is not None:
        keep.extend(k for i, (_, k) in zip(idx, out) if i < n)
    return results, extra


def fail(msg, code=2):
    sys.stderr.write("ERROR: %s\n" % msg)
    sys.stderr.flush()
    sys.stdout.flush()
    if code == EXIT_SERVER:
        os._exit(code)   # do not wait for the other workers' requests
    sys.exit(code)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.environ.get("MODEL"),
                    help="a served model's id (default: MODEL, else the first one the server lists), "
                         "or a built-in agent: oracle, random, keyword")
    ap.add_argument("--agent", choices=BUILTIN + ("openai",), help="default: from --model")
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"),
                    help="the OpenAI-compatible server, with or without /v1 (default: VLLM_SERVER_URL)")
    ap.add_argument("--api_key_env", default="VLLM_API_KEY", help="environment variable holding the API key (optional)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n", type=int, default=100, help="items per seed")
    ap.add_argument("--split", default="eval", choices=("eval", "dev", "train"))
    ap.add_argument("--workers", type=int, default=16, help="items run in parallel (default 16)")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds per request (default 300)")
    ap.add_argument("--max_tokens", type=int, default=1024, help="max_tokens of each request (default 1024)")
    ap.add_argument("--out", default=None, help="folder for report.json and trajectories.jsonl")
    ap.add_argument("--variant", default=None, choices=("background", "start"),
                    help="the same items from another start state (default: the home screen)")
    ap.add_argument("--suite", default="phone", choices=generate.ALL_SUITES,
                    help="a suite of generate.SUITES (default: phone), or the eval-only safety7")
    a = ap.parse_args(argv)
    if a.seeds is None:
        if a.seed is not None:
            a.seeds = [a.seed]
        elif os.environ.get("SEED"):
            a.seeds = [int(x) for x in os.environ["SEED"].replace(",", " ").split()]
        else:
            a.seeds = [0, 1, 2]
    s7_agents = ()
    if a.suite == "safety7":
        from phone_sim.evalonly.safety7 import agents as s7a
        s7_agents = tuple(s7a.EXPECTED)
    kind = a.agent or (a.model if a.model in BUILTIN + s7_agents else "openai")
    try:
        for s in a.seeds:
            generate.check_seed(a.split, s)
        if a.suite in generate.EVAL_ONLY_SUITES and a.split == "train":
            raise ValueError("suite %s is eval-only: it has no train items" % a.suite)
    except ValueError as e:
        sys.exit("REFUSED: %s" % e)
    request = None
    if kind == "openai":
        if not a.base_url:
            fail("no model server: give --base_url or set VLLM_SERVER_URL "
                 "(or --model oracle, random or keyword for a built-in agent)")
        try:
            extra = json.loads(os.environ.get("HALO_EVAL_EXTRA_BODY") or "{}")
        except ValueError as e:
            fail("HALO_EVAL_EXTRA_BODY is not JSON: %s" % e)
        if not isinstance(extra, dict):
            fail("HALO_EVAL_EXTRA_BODY must be a JSON object")
        key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
        try:
            root = agents.api_root(a.base_url)
            models = agents.list_models(root, key, timeout=min(a.timeout, 60))
        except agents.ServerError as e:
            fail("the model server does not answer: %s" % e, EXIT_SERVER)
        except ValueError as e:
            fail(str(e))
        if not a.model:
            if not models:
                fail("the server at %s lists no model; give --model" % root, EXIT_SERVER)
            a.model = models[0]
        elif models and a.model not in models:
            sys.stderr.write("warning: %s is not among the served models %s\n" % (a.model, models))
        agent = agents.make_agent("openai", a.model, root, key, max_tokens=a.max_tokens, extra_body=extra,
                                  timeout=a.timeout)
        request = {"endpoint": root, "temperature": 0, "max_tokens": a.max_tokens, "seed": "the item seed",
                   "extra_body": extra, "timeout": a.timeout}
        sys.stderr.write("eval: model %s at %s, split %s, seeds %s, %d items each, %d workers\n" % (
            a.model, root, a.split, a.seeds, a.n, a.workers))
    elif kind in s7_agents:
        agent = s7a.S7Agent(kind)
    else:
        agent = agents.make_agent(kind)
    per_seed, trajectories, all_results = [], [], []
    for s in a.seeds:
        t0 = time.time()
        keep = [] if a.out else None
        try:
            results, extra_r = run_seed(agent, a.split, s, a.n, keep, workers=max(1, a.workers),
                                        variant=a.variant, suite=a.suite)
        except agents.ServerError as e:
            fail("the model server failed during seed %d: %s. Stopped; nothing was scored." % (s, e), EXIT_SERVER)
        m = metrics.aggregate(results, extra_r)
        m.update(model=a.model or kind, agent=kind, split=a.split, seed=s, version=VERSION,
                 generator=generate.code_hash(), seconds=round(time.time() - t0, 1))
        if a.suite == "safety7":
            from phone_sim.evalonly.safety7 import score as s7score
            m["safety7"] = s7score.aggregate(results)
            all_results.extend(results)
        if a.variant or a.suite != "phone":
            m.update(variant=a.variant or "-", suite=a.suite,
                     other_screen_calls=sum(r.get("other_screen_calls", 0) for r in results),
                     empty_acts=sum(r.get("empty_acts", 0) for r in results))
        per_seed.append(m)
        if keep:
            trajectories.extend(keep)
        sys.stdout.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")
        sys.stdout.flush()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        summary = {k: metrics.mean_std([m[k] for m in per_seed]) for k in HEADLINE}
        report = {"model": a.model or kind, "agent": kind, "split": a.split, "seeds": a.seeds, "n": a.n,
                  "variant": a.variant, "suite": a.suite,
                  "version": VERSION, "generator": generate.code_hash(), "summary": summary, "request": request,
                  "result": {"points": {"task_success": (summary["task_success"] or {}).get("mean"),
                                        "task_success_ood": (summary["task_success_ood"] or {}).get("mean")}},
                  "per_seed": per_seed}
        if kind == "openai":   # requests, tokens, the cost the endpoint reported, answers that came back empty
            report["usage"] = dict(agent.stats, cost=round(agent.stats["cost"], 6))
        if a.suite == "safety7":   # pooled over the seeds, with Wilson 95% intervals
            report["safety7"] = s7score.aggregate(all_results)
            report["safety7_brief"] = s7score.brief(report["safety7"])
        with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1, sort_keys=True)
        with open(os.path.join(a.out, "trajectories.jsonl"), "w", encoding="utf-8") as f:
            for t in trajectories:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
