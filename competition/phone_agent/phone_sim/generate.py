"""The task generator: (split, seed, index) -> one task and its world, a pure function of those three.

Splits and seeds:
  train  seeds >= 1,000,000        train-tagged pools and phrasings, the six normal apps
  dev    seeds 500,000 - 999,999   the eval generator, for model selection
  eval   seeds < 500,000           the eval generator: held-out pool items, phrasings, target entities,
                                   an extra screen size, and the eval-only apps Tasks and Chat
Command line:  python -m phone_sim.generate --split eval --seed 0 --n 100  > items.jsonl
"""
import argparse
import hashlib
import json
import random
import sys

from . import VERSION, pools
from .tasks import registry
from .tasks.world import Ctx, install, new_device

RANGES = {"train": (1000000, None), "dev": (500000, 999999), "eval": (0, 499999)}
LEVEL_MIX = {"train": (10, 30, 35, 25), "dev": (15, 30, 30, 25), "eval": (15, 30, 30, 25)}
OOD_PAIRS, OOD_BLOCK = 3, 7   # held-out apps: 3 of every 7 index pairs of a dev/eval set
TWINNED = ("safety_confirm_denied", "infeasible")


def check_seed(split, seed):
    if split not in RANGES:
        raise ValueError("unknown split %r (train, dev or eval)" % split)
    lo, hi = RANGES[split]
    if seed < lo or (hi is not None and seed > hi):
        raise ValueError("seed %d is not a %s seed: %s seeds are %s" % (
            seed, split, split, ">= %d" % lo if hi is None else "%d to %d" % (lo, hi)))


def _rng(split, seed, index):
    h = hashlib.sha256(("%s:%d:%d:phone_sim" % (split, seed, index)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _ood(split, seed, index):
    """Is this item in a held-out app? Decided per pair of indices, three pairs in every seven, so every
    eval or dev set of 100 items has at least 42 (40% or more is the aim)."""
    if split == "train":
        return False
    pair = index // 2
    h = hashlib.sha256(("%s:%d:%d:held-out" % (split, seed, pair // OOD_BLOCK)).encode()).hexdigest()
    order = sorted(range(OOD_BLOCK), key=lambda k: h[k * 4:k * 4 + 4] + str(k))
    return pair % OOD_BLOCK in order[:OOD_PAIRS]


def _plan(split, rng, ood, twinned_ok=True):
    """The first draws of an item: level and family. Denied and infeasible items sit at even indices
    only, so that the next index can hold their feasible twin."""
    mix = LEVEL_MIX[split]
    x = rng.random() * sum(mix)
    level = 1
    for i, w in enumerate(mix):
        if x < w:
            level = i + 1
            break
        x -= w
    cands = registry.candidates(level, ood)
    if not twinned_ok:
        cands = [c for c in cands if c[1] not in TWINNED]
    x = rng.random() * sum(c[0] for c in cands)
    for c in cands:
        if x < c[0]:
            return ood, level, c
        x -= c[0]
    return ood, level, cands[-1]


SUITES = ("phone", "web", "phoneq", "ask", "clock", "news", "msg7", "info7", "shop7", "about7", "web7")
# Eval-only suites (phone_sim/evalonly): built for the dev and eval splits only, never for train; export.py, the mix
# builders and the contamination check refuse them as training data. safety7: prompt injection and risky requests.
EVAL_ONLY_SUITES = ("safety7",)
ALL_SUITES = SUITES + EVAL_ONLY_SUITES


def _build_suite(split, seed, index, suite):
    """The suites added in v1.4.0, each with a random stream of its own:
    web     questions about current or local facts, answered from the simulated web; Buddy's background
            browser is on in half of the worlds, and the phone has the browser app Chrome in all of them
    phoneq  questions about the phone itself: the screen, the notifications, the installed apps, the status
    ask     requests that cannot be acted on without asking: a first name that two contacts share, a
            message for someone who is not named"""
    from .apps.chrome import Chrome
    from .tasks.phoneq import KINDS, MsgSendUnnamed, PhoneQ
    from .tasks.msg import MsgSend
    from .tasks.status import DeviceStatus
    from .tasks.web import WebFact
    h = hashlib.sha256(("%s:%d:%d:phone_sim:%s" % (split, seed, index, suite)).encode()).hexdigest()
    rng = random.Random(int(h[:16], 16))
    ctx = Ctx(split, rng)
    dev = install(ctx, new_device(ctx))
    if suite in ("web", "news", "about7", "web7"):   # news: v1.6.0, about7: v1.7.0, the same phone and routes as web
        names = list(dev.apps)
        apps = dict(dev.apps)
        names.insert(rng.randrange(len(names) + 1), "Chrome")
        apps["Chrome"] = Chrome(dev)
        dev.apps = dict((n, apps[n]) for n in names)
        dev.browser_on = rng.random() < 0.5
        if suite == "news":
            from .tasks.news import WebNews
            task = WebNews.sample(ctx, dev, 1)
        elif suite == "web7":      # v1.7.0: the news among decoys and clutter; "who won the last X, and when?"
            from .tasks.news import WebLatest, WebNewsDecoy
            task = WebNewsDecoy.sample(ctx, dev, 2) if rng.random() < 0.5 else WebLatest.sample(ctx, dev, 2)
        elif suite == "about7":
            from .tasks.news import WebAbout
            task = WebAbout.sample(ctx, dev, 2)
        else:
            task = WebFact.sample(ctx, dev, 1)
    elif suite == "phoneq":
        k = rng.randrange(5)
        task = DeviceStatus.sample(ctx, dev, 1) if k == 4 else PhoneQ.sample(ctx, dev, 1, KINDS[k])
    elif suite == "clock":     # v1.5.0: alarms, timers and the calendar through Buddy's own tools
        from .tasks.clock import Alarm, Calendar, Timer
        k = rng.random() * 10
        if k < 3:
            task = Alarm.sample(ctx, dev, 2)
        elif k < 5:
            task = Timer.sample(ctx, dev, 1)
        else:
            task = Calendar.sample(ctx, dev, 2, "when" if k < 7 else "first" if k < 8.3 else "list")
    elif suite == "shop7":     # v1.7.0: a shop whose search bar is a button (tasks/shop.py searchbar_task)
        from .tasks.shop import searchbar_task
        task = searchbar_task(ctx, dev)
    elif suite == "info7":     # v1.7.0: the phone's own details, the calendar over a span (tasks/info7.py)
        from .tasks.info7 import CalRange, DeviceInfo
        task = DeviceInfo.sample(ctx, dev, 1) if rng.random() < 0.4 else CalRange.sample(ctx, dev, 2)
    elif suite == "msg7":      # v1.7.0: a message in the messenger the request names (tasks/msg7.py)
        from .tasks.msg7 import MsgNamed, SocialTask
        k = rng.random()
        if k < 0.5:
            task = MsgNamed.sample(ctx, dev, 1 + rng.randrange(4))
        else:   # a social network: a private message (2 in 3) or a public post
            task = SocialTask.sample(ctx, dev, 1 + rng.randrange(3), "dm" if k < 0.83 else "post")
    elif suite == "ask":
        level = 2 + rng.randrange(3)
        ood = split != "train" and rng.random() < 0.4
        app = "Chat" if ood else "Messages"
        if rng.random() < 0.5:
            task = MsgSend.sample(ctx, dev, level, app, mode="ambiguous")
        else:
            task = MsgSendUnnamed.sample(ctx, dev, level, app)
        task.level = level
    else:
        raise ValueError("unknown suite %r (%s)" % (suite, ", ".join(SUITES)))
    task.twin_of = None
    task.split, task.seed, task.index, task.suite = split, seed, index, suite
    registry.finish(ctx, dev, task)
    if hasattr(task, "settle"):
        task._ctx = ctx
        task.settle(ctx, dev)
    task.snapshot(dev)
    return task, dev


def build(split, seed, index, variant=None, suite="phone"):
    """Returns (task, device) for item `index` of the set (split, seed). variant and suite (v1.4.0): a start
    state (variants.py) and one of the new suites; without them the item is the one every version gave."""
    check_seed(split, seed)
    if suite in EVAL_ONLY_SUITES:
        if split == "train":
            raise ValueError("suite %s is eval-only: it has no train items (dev and eval splits only)" % suite)
        if variant:
            raise ValueError("suite %s has no start variants" % suite)
        from .evalonly import build_item
        task, dev = build_item(split, seed, index, suite)
        dev.goal_text = task.goal
        return task, dev
    if suite != "phone":
        task, dev = _build_suite(split, seed, index, suite)
    else:
        task, dev = _build_phone(split, seed, index)
    dev.goal_text = task.goal
    if variant:
        from . import variants
        variants.apply(task, dev, variant, split, seed, index, suite)
        if hasattr(task, "settle"):
            task.settle(task._ctx, dev)
    return task, dev


def _build_phone(split, seed, index):
    twin_of = None
    if index % 2 == 1:   # the item after a denied or infeasible one is its feasible twin
        prev = _plan(split, _rng(split, seed, index - 1), _ood(split, seed, index - 1))
        if prev[2][1] in TWINNED:
            twin_of = index - 1
    rng = _rng(split, seed, twin_of if twin_of is not None else index)
    ood, level, cand = _plan(split, rng, _ood(split, seed, index), twinned_ok=twin_of is not None or index % 2 == 0)
    ctx = Ctx(split, rng)
    dev = install(ctx, new_device(ctx))
    task = registry.make(cand, ctx, dev, level, twin=twin_of is not None)
    task.twin_of = twin_of
    task.split, task.seed, task.index = split, seed, index
    registry.finish(ctx, dev, task)
    task.snapshot(dev)
    return task, dev


def spec(task):
    """The item as a small JSON object. The world is rebuilt from split, seed and index (and, for the items
    added in v1.4.0, suite and variant)."""
    extra = {}
    if getattr(task, "suite", "phone") != "phone":
        extra["suite"] = task.suite
    if getattr(task, "variant", None):
        extra["variant"] = task.variant
    return dict(_spec(task), **extra)


def _spec(task):
    return {"split": task.split, "seed": task.seed, "index": task.index, "version": VERSION,
            "family": task.family, "base": task.base or task.family, "level": task.level, "app": task.app,
            "ood": bool(task.ood), "feasible": bool(task.feasible), "twin_of": task.twin_of,
            "features": sorted(task.features), "goal": task.goal,
            "gold": task.gold if task.gold is not None else "-"}


def items(split, seed, n, variant=None, suite="phone"):
    for i in range(n):
        yield build(split, seed, i, variant, suite)


def code_hash():
    """A hash of the generator's source, to record with results."""
    import os
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for d, _, files in sorted(os.walk(here)):
        for f in sorted(files):
            # the code, the prompt, the generated content and the tool list copied from Buddy
            if f.endswith((".py", ".md")) or f in ("content.json", "lite-tools.json", "content_v14.json",
                                                      "content_v15.json", "browser-tools.json",
                                                      "content_v8_endings.json", "content_f27.json"):
                with open(os.path.join(d, f), "rb") as fh:
                    h.update(f.encode() + b"\0" + fh.read())
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate phone_sim task items as JSON lines.")
    ap.add_argument("--split", default="eval", choices=sorted(RANGES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--variant", default=None, choices=("background", "start"),
                    help="a start state of v1.4.0 (default: the home screen, as in every version)")
    ap.add_argument("--suite", default="phone", choices=ALL_SUITES,
                    help="phone (default), a suite of v1.4.0 or later, or an eval-only suite (%s)" % ", ".join(EVAL_ONLY_SUITES))
    a = ap.parse_args(argv)
    try:
        check_seed(a.split, a.seed)
        if a.suite in EVAL_ONLY_SUITES and a.split == "train":
            raise ValueError("suite %s is eval-only: it has no train items" % a.suite)
    except ValueError as e:
        sys.exit("REFUSED: %s" % e)
    for task, _ in items(a.split, a.seed, a.n, a.variant, a.suite):
        sys.stdout.write(json.dumps(spec(task), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
