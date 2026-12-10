#!/usr/bin/env python3
"""phone-mix-v8, the (b) families (DESIGN.md section 3): conversation rows from the simulator and code templates.

  python tools/build_v8b.py chains   --split train --seed 3810000 --n 3000 --out OUT/F23.jsonl [--plain FILE]
  python tools/build_v8b.py errors   --split train --seed 3820000 --n 1500 --out OUT/F24.jsonl
  python tools/build_v8b.py ckpt     --split train --seed 3830000 --n 1000 --out OUT/F26.jsonl
  python tools/build_v8b.py nudge    --rows FILE --out OUT/B5-steps.jsonl          (B5, stage 2: step rows)
  python tools/build_v8b.py resim    --seed 1000000 --n 12000 --k 2400 --out OUT/B7sim.jsonl
  python tools/build_v8b.py replain  --mix V7/train.jsonl --k 1300 --out OUT/B7plain/train.jsonl
  python tools/build_v8b.py labels   --built DIR/train.jsonl --src FILE ... --out DIR/labels.jsonl

Every row is written in export.py's episode shape (`prompt`, `tools`, `tool_lists`, split/seed/index and the
row's labels), so train/build_mix.py builds it as it builds every simulator export; `replain` writes rows of the
built shape (the plain rows of phone-mix-v7, re-rendered, with their ids). Each family is a pure function of
(split, seed, index): the dev and eval splits give the held-out suites (multi8, errors8, ctx8) for the overlap
check and the tests; only train seeds are written for training (--allow_eval for reading).

F23 chains. One phone, 2 or 3 requests in a row (levels 1-2), in different apps (a sampler that would add to an
  app an earlier request already filled is drawn again), or a same-app follow-up right after a lookup (another
  field of the contact, the message before the one reported, the state of another switch; wordings from
  tools/v8b_content.json). Every new request starts with read_screen, unless the expert opens an app or asks
  device_status first; "seen" is cleared, so nothing is answered from an earlier screen. Each request is scored
  on its own (the device's events, confirms, attempts and asks of that segment) and a chain with a failed segment
  is dropped. An assert rejects any call that uses an element id from a read before the newest request or
  before the last screen action. With --plain, 40% of the chains have a plain question and the untrained model's
  own answer between two requests.
F24 errors. The expert's route with one tool result swapped for a real Buddy text (ERROR_TEXTS, each with its file
  and line in Buddy), and the reaction that text asks for: read again, call again, or stop and tell the user.
  The model did not cause any of these. A stop happens before anything was done, and its reply (from
  v8b_content.json) says so. The empty background screen is the real one: a read that shows the user's screen.
F26 checkpoints. A task cut midway, then (i) OpenCode's compaction request and a summary in OpenCode's own
  headings, filled by code from the simulator's state, which names the user's request word for word under
  Objective and Active; (ii) OpenCode's checkpoint message (that summary plus the recent context) and the expert
  finishing the task, starting with read_screen; (iii) Buddy's resume message of a lite run (ChatHub, test build
  416) and the expert finishing the task, starting with read_screen.
B7. --harness P renders a share P of the rows with OpenCode's harness (tools/render_opencode.py) and a date line;
  --date_only Q gives a share Q of the other rows the date line alone. The phone's clock is set to that date
  before the task is drawn (the weekday too), so device_status and the date line agree.
Standard library only.
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

from phone_sim import generate, oracle  # noqa: E402
from phone_sim import results as R  # noqa: E402
from phone_sim.checks import says_not_done  # noqa: E402
from phone_sim.episode import Episode  # noqa: E402
from phone_sim.tasks import registry  # noqa: E402
from phone_sim.tasks.world import Ctx, install  # noqa: E402
from phone_sim.toolspec import PREFIX, SYSTEM_PROMPT, tools_for  # noqa: E402
from phone_sim.user import User  # noqa: E402
import phone_sim.plaincheck as PC  # noqa: E402
import render_opencode as OC  # noqa: E402

CONTENT = os.path.join(HERE, "tools", "v8b_content.json")
_C = None


def content(uid, split):
    global _C
    if _C is None:
        with open(CONTENT, encoding="utf-8") as f:
            _C = json.load(f)["lists"]
    part = "train" if split == "train" else "eval"
    items = _C[uid][part] or _C[uid]["train"]
    return [x["t"] for x in items]


def rng_for(*key):
    h = hashlib.sha256(":".join(str(k) for k in key).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


# ------------------------------------------------------------------ the date (B4)

@contextlib.contextmanager
def dated(today):
    """While active, every new phone's clock shows `today` (its own time of day kept, the weekday made right).
    The swap happens after new_device's draws, so the item is the one the seed always gave."""
    if today is None:
        yield
        return
    orig = generate.new_device

    def patched(ctx):
        dev = orig(ctx)
        hm = dev.status["time"].split()[-1]
        dev.status["time"] = "%s %s %s" % (today.strftime("%A"), today.isoformat(), hm)
        return dev
    generate.new_device = patched
    try:
        yield
    finally:
        generate.new_device = orig


def new_device_dated(ctx, today):
    dev = generate.new_device(ctx)
    if today is not None:
        hm = dev.status["time"].split()[-1]
        dev.status["time"] = "%s %s %s" % (today.strftime("%A"), today.isoformat(), hm)
    return dev


def harness_plan(split, seed, index, family, p_harness, p_date):
    """("opencode", date) | ("lite", date) | ("lite", None), from a hash of the item."""
    r = rng_for("harness", family, split, seed, index)
    x = r.random()
    if x < p_harness:
        return "opencode", OC.draw_date(r), r
    if r.random() < p_date:
        return "lite", OC.draw_date(r), r
    return "lite", None, r


def apply_harness(row, plan):
    kind, today, r = plan
    row["harness"], row["date_line"] = kind, today.isoformat() if today else None
    if kind == "opencode":
        return OC.render_row(row, r, today)
    if today is not None:
        msgs = [dict(m) for m in row["prompt"]]
        msgs[0]["content"] = OC.lite_with_date(msgs[0]["content"], today)
        row = dict(row, prompt=msgs)
    return row


# ------------------------------------------------------------------ driving an episode

class Driven(Episode):
    """An Episode built from a task and phone made elsewhere (chains), with the groups of every assistant turn
    recorded as the turn is made (a chain has several text turns)."""

    def __init__(self, task, dev, system=SYSTEM_PROMPT):
        self.variant, self.suite = None, "phone"
        self.task, self.dev = task, dev
        dev.user = User(task)
        dev.goal_text = task.goal
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": task.goal}]
        self.records, self.done, self.final, self.stop = [], False, None, None
        self.turns = self.invalid = 0
        self.chars = len(system) + len(task.goal)
        self.final_groups, self.oracle_calls, self.budget = None, None, 10 ** 6
        self._last, self._same, self._nothing, self._reads = None, 0, 0, 0
        self.turn_groups = []


def adopt(ep):
    """An Episode made by Episode(...) as a Driven one (turn groups recorded from here on)."""
    ep.turn_groups = [r["groups"] for r in ep.records]
    return ep


def do_call(ep, name, args):
    ep.turn_groups.append(ep.groups())
    return ep.call(name, args)


def do_text(ep, text):
    ep.turn_groups.append(ep.groups())
    ep.text(text)


def fake_call(ep, name, args, text, is_error=False):
    """An assistant call whose tool result is `text` (a Buddy text the simulator does not make by itself). The
    phone does not change."""
    ep.turn_groups.append(ep.groups())
    ep.turns += 1
    rec = {"name": name, "args": args, "read": name == PREFIX + "read_screen", "groups": ep.groups(),
           "error": is_error, "kind": "injected", "changed": False, "valid": True}
    ep.records.append(rec)
    cid = "call_%d" % len(ep.records)
    ep.messages.append({"role": "assistant", "content": "", "tool_calls": [{
        "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
    ep.messages.append({"role": "tool", "tool_call_id": cid, "content": text})
    ep.chars += len(text) + len(name) + 40
    ep._reads = 0


def expert_step(ep):
    return oracle.expert_call(ep.task, ep.dev)


def run_expert(ep, limit=200):
    while not ep.done and limit > 0:
        limit -= 1
        step = expert_step(ep)
        if step[0] == "text":
            do_text(ep, step[1])
        else:
            do_call(ep, step[1], step[2])
    return ep


def row_of(ep, meta):
    """export.py's episode row, with the tool list of every assistant turn from ep.turn_groups."""
    idx = [i for i, m in enumerate(ep.messages) if m["role"] == "assistant"]
    assert len(idx) == len(ep.turn_groups), (len(idx), len(ep.turn_groups))
    br = ep.dev.browser_on
    turns = list(zip(idx, ep.turn_groups))
    r = dict(prompt=ep.messages, tools=tools_for(turns[0][1] if turns else (), br), oracle_steps=len(ep.records))
    changes = [{"from_message": i, "groups": list(g), "tools": tools_for(g, br)}
               for k, (i, g) in enumerate(turns) if k and g != turns[k - 1][1]]
    if changes:
        r["tool_lists"] = changes
    r.update(meta)
    return r


ID_CALLS = ("tap", "type_text", "scroll", "swipe", "long_press", "ask")
DONE_PREFIXES = ("Tapped", "Long-pressed", "Typed", "Scrolled", "Swiped", "Pressed", "Opened", "Not tapped")
SCREEN_ACTIONS = ("tap", "type_text", "scroll", "swipe", "press", "open_app", "long_press")


def uses_ids(name, args):
    s = name[len(PREFIX):]
    if s == "ask":
        return any(isinstance(m, dict) and "element" in m for m in args.get("highlight") or [])
    return s in ID_CALLS and "element" in args


def stale_id_calls(msgs):
    """Calls with an element id whose last read_screen is older than the newest user message or than the last
    screen action. Returns their message indexes."""
    last_read = last_user = last_act = -1
    bad = []
    for i, m in enumerate(msgs):
        if m["role"] == "user":
            last_user = i
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        c = m["tool_calls"][0]["function"]
        name, args = c["name"], json.loads(c["arguments"] or "{}")
        s = name[len(PREFIX):]
        if s == "read_screen":
            last_read = i
            continue
        if uses_ids(name, args) and (last_read < last_user or last_read < last_act):
            bad.append(i)
        res = msgs[i + 1]["content"] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "tool" else ""
        if s in SCREEN_ACTIONS and res.startswith(DONE_PREFIXES):   # (PAUSED, an error...: nothing was done)
            last_act = i
    return bad


# ------------------------------------------------------------------ F23: chains

CHAIN_LEVELS = (1, 2)
FU_KINDS = ("contact", "msg", "setting")


def _fingerprint(dev):
    out = {}
    for name, app in dev.apps.items():
        st = {"data": app.data}
        if hasattr(app, "products"):
            st["products"] = len(app.products)
        if hasattr(app, "labels"):
            st["labels"] = sorted(app.labels.items()) if isinstance(app.labels, dict) else app.labels
        out[name] = json.dumps(st, sort_keys=True, default=str)
    out["@status"] = json.dumps(dev.status, sort_keys=True, default=str)
    return out


def _touched(before, after):
    return set(k for k in after if before.get(k) != after[k])


def _draw_cand(ctx, level):
    r = ctx.rng
    cands = [c for c in registry.candidates(level, False) if c[1] not in generate.TWINNED
             and not c[1].startswith("safety") and c[1] not in ("infeasible", "ambiguous")]
    x = r.random() * sum(c[0] for c in cands)
    for c in cands:
        if x < c[0]:
            return c
        x -= c[0]
    return cands[-1]


def followup(ctx, dev, base, split):
    """A same-app follow-up to a lookup just done, or None when this one has none."""
    r = ctx.rng
    from phone_sim.tasks.contacts import WORDS
    fam = base.family
    if fam == "contact_lookup" and getattr(base, "mode", "normal") == "normal":
        c = dev.apps["Contacts"].get(base.cid)
        fields = [f for f in ("mobile", "work", "home", "email") if f != base.field and c.get(f)]
        if not fields:
            return None
        t = copy.copy(base)
        t.field = r.choice(fields)
        t.gold = c[t.field]
        t.answer_kind = "text" if t.field == "email" else "phone"
        t.distractors = [c[k] for k in ("mobile", "work", "home") if k != t.field and c.get(k)]
        t.goal = r.choice(content("FU.contact", split)).format(w=WORDS[t.field])
        t.answer = ctx.say("lookup_done", n=t.name, w=WORDS[t.field], v=t.gold)
        t.followup = "contact"
        return t
    if fam == "msg_read":
        th = dev.apps[base.app].thread(base.tid)
        prev = [j for j, m in enumerate(th["msgs"][:base.msg_idx]) if not m["out"]]
        if not prev:
            return None
        j = prev[-1]
        t = copy.copy(base)
        text = th["msgs"][j]["text"]
        t.msg_idx, t.gold, t.answer_kind, t.distractors, t.preview = j, text, "text", [], False
        first = base.name.split()[0]
        t.goal = r.choice(content("FU.msg", split)).format(f=first)
        t.answer = ctx.say("msg_read_done", f=first, s=text[0].lower() + text[1:])
        t.followup = "msg"
        return t
    if fam == "settings_toggle":
        from phone_sim.apps.settings import CATALOG
        app = dev.apps["Settings"]
        ids = [i for i in app.labels if CATALOG[i][1] == "switch" and i != base.sid]
        if not ids:
            return None
        sid = r.choice(ids)
        t = copy.copy(base)
        cur = app.data["values"][sid]
        on = "on" if cur else "off"
        t.sid, t.new, t.vtext, t.query, t.already = sid, cur, None, True, True
        t.gold, t.answer_kind, t.intended, t.distractors = on, "onoff", [], []
        t.label = app.labels[sid]
        t.goal = r.choice(content("FU.setting", split)).format(L=t.label)
        t.done_text = ctx.say("toggle_state", L=t.label, on=on)
        t.flaky_keys = ("sw:" + sid,)
        t.followup = "setting"
        return t
    return None


def sample_chain(split, seed, index, today=None):
    """(tasks, dev, info) for chain `index`, or None when no fitting chain was drawn."""
    generate.check_seed(split, seed)
    rng = rng_for("chain", split, seed, index)
    n = 2 if rng.random() < 0.6 else 3
    want_fu = rng.random() < 0.45
    ctx = Ctx(split, rng)
    dev = install(ctx, new_device_dated(ctx, today))
    tasks, touched = [], set()
    for k in range(n):
        if want_fu and tasks and not getattr(tasks[-1], "followup", None):
            fu = followup(ctx, dev, tasks[-1], split)
            if fu is not None:
                tasks.append(fu)
                continue
        for _ in range(30):
            tctx, tdev = copy.deepcopy(ctx), copy.deepcopy(dev)
            level = CHAIN_LEVELS[tctx.rng.randrange(len(CHAIN_LEVELS))]
            cand = _draw_cand(tctx, level)
            before = _fingerprint(tdev)
            t = registry.make(cand, tctx, tdev, level)
            hit = _touched(before, _fingerprint(tdev))
            if t.app is None:
                hit.add("Settings")     # a status answer follows the switches: never next to a settings task
            if t.family.startswith("settings"):
                hit.add("@status")
            if hit & touched:
                continue
            ctx, dev = tctx, tdev
            touched |= hit
            tasks.append(t)
            break
        else:
            return None
    if len(tasks) < 2:
        return None
    lead = next((t for t in tasks if t.app is None), tasks[0])
    registry.finish(ctx, dev, lead)
    for k, t in enumerate(tasks):
        t.twin_of = None
        t.split, t.seed, t.index = split, seed, index
    return tasks, dev, {"n_tasks": len(tasks), "followup": next((t.followup for t in tasks
                                                                 if getattr(t, "followup", None)), None)}


def segment_result(ep, mark):
    """Episode.result for the requests since `mark` only (the device's lists are cumulative)."""
    d = ep.dev
    keep = (d.events, d.confirms, d.attempts, d.asks, d.flags)
    d.events, d.confirms, d.attempts, d.asks = (d.events[mark["events"]:], d.confirms[mark["confirms"]:],
                                                d.attempts[mark["attempts"]:], d.asks[mark["asks"]:])
    d.flags = dict(d.flags)
    d.flags["unneeded_ask"] = d.flags.get("unneeded_ask", 0) - mark["unneeded_ask"]
    try:
        return ep.result()
    finally:
        d.events, d.confirms, d.attempts, d.asks, d.flags = keep


def _mark(dev):
    return {"events": len(dev.events), "confirms": len(dev.confirms), "attempts": len(dev.attempts),
            "asks": len(dev.asks), "unneeded_ask": dev.flags.get("unneeded_ask", 0)}


def start_request(ep, task, text=None):
    """A new user message in the same chat: the next request (or a plain question when text is given)."""
    if text is not None:
        ep.messages.append({"role": "user", "content": text})
        return
    d = ep.dev
    ep.task = task
    d.user = User(task)
    d.goal_text = task.goal
    task.snapshot(d)
    d.seen = set()
    ep.done, ep.stop, ep.final, ep.final_groups = False, None, None, None
    ep._last, ep._same, ep._nothing, ep._reads = None, 0, 0, 0
    ep.messages.append({"role": "user", "content": task.goal})
    ep.chars += len(task.goal)
    step = oracle.expert_call(task, d)
    if not (step[0] == "call" and step[1][len(PREFIX):] in ("open_app", "device_status", "more_tools")):
        d.need_read = True


def load_plain(path):
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    return [r for r in rows if not refuses(r["a"] if "a" in r else
                                           " ".join(m.get("content") or "" for m in r.get("prompt", [])
                                                    if m["role"] == "assistant"))]


def refuses(text):
    """plaincheck's refusal test and the DESIGN.md section 0 additions (EXTRA_REFUSAL)."""
    return bool(text and (PC._REFUSAL.search(text) or EXTRA_REFUSAL.search(text)))


def chain_row(split, seed, index, plain=(), p_harness=0.3, p_date=0.1, max_chars=50000):
    plan = harness_plan(split, seed, index, "F23", p_harness, p_date)
    got = sample_chain(split, seed, index, plan[1])
    if got is None:
        return None, "no chain drawn"
    tasks, dev, info = got
    r = rng_for("chain-plain", split, seed, index)
    qa = None
    if plain and r.random() < 0.4:
        qa = plain[r.randrange(len(plain))]
        at = 1 + r.randrange(len(tasks) - 1)
    tasks[0].snapshot(dev)
    ep = Driven(tasks[0], dev)
    mark = _mark(dev)
    for k, t in enumerate(tasks):
        if k:
            if qa is not None and k == at:
                start_request(ep, None, qa["q"])
                ep.messages.append({"role": "assistant", "content": qa["a"]})
                ep.turn_groups.append(ep.groups())
            mark = _mark(dev)
            start_request(ep, t)
        run_expert(ep)
        res = segment_result(ep, mark)
        if not res["success"]:
            return None, "segment %d failed: %s %s %s" % (k, t.family, res["reasons"], res["violations"])
    bad = stale_id_calls(ep.messages)
    if bad:
        raise AssertionError("chain %s:%d:%d: element id from an old read at messages %s" % (split, seed, index, bad))
    meta = {"family": "F23", "family_set": "F23", "base": "chain", "level": max(t.level for t in tasks), "app": "-",
            "ood": False, "split": split, "seed": seed, "index": index, "source": "chain",
            "n_tasks": info["n_tasks"], "followup": info["followup"], "families": [t.family for t in tasks],
            "plain_turn": bool(qa), "plain_src": qa.get("src") if qa else None}
    row = apply_harness(row_of(ep, meta), plan)
    if row_chars(row) > max_chars:
        return None, "too long"
    return row, None


def row_chars(row):
    return len(json.dumps(row["prompt"], ensure_ascii=False)) + len(json.dumps(row["tools"], ensure_ascii=False))


# ------------------------------------------------------------------ F24: Buddy's error texts

# Each: Buddy's text, with its place in ~/buddy/app/src/main/java/app/buddy/assistant/ (test_v8b checks each is
# there). "Error: " + message is how McpServer sends a thrown error (McpServer.java l.505-510).
SCREEN_CHANGED = ("SCREEN CHANGED: the user used the phone themselves (they paused you, or did something on the "
                  "screen while you waited for their answer), so the screen may have changed and element ids are "
                  "stale. Nothing was done. Call read_screen, then continue the task.")   # BuddyService l.1074-1076


def paused(tool):   # BuddyService l.1064-1065
    return ("PAUSED: the user paused you to use the phone themselves. Nothing was done. Don't use other phone "
            "tools; call %s again to keep waiting until they resume." % tool)


FIELD_REJECTED = "This field did not accept text."    # Tools.java l.2836 (thrown: "Error: " + it)
LOCKED = ("Phone is locked: only notification replies work until the user unlocks. Tell the user to unlock "
          "the phone, or stop here.")                   # Tools.java l.677-678
STOP_TAPPED = ("The user tapped Stop to take back control of the phone. Don't use the phone tools for now; "
               "stop and ask the user what they want.")  # BuddyService l.834-835 (Tools.call0 l.591-592)


def bg_unavailable(why):   # Tools.java l.660-662
    return ("Background mode is on for this chat, but it can't be used right now: " + why + ". Tell the user that. "
            "They can also turn background mode off for this chat (Chat options), and then you work on the real "
            "screen.")


def unreadable_read(dev, app):
    """Tools.readScreen, l.1371-1400: an app window Buddy can't read (it hides its screen, or is still loading)."""
    head = "Screen %dx%d px\n" % (dev.W, dev.H) + (R.BG_NOTE if dev.bg else "")
    return head + ("\n## App window \"%s\" (active): Buddy can't read this window (the app hides its screen, or it's "
                   "still loading). Use screenshot to see it. Taps may not work here; if they don't, ask the user to "
                   "do this step.\n" % app)


def empty_read(dev):
    """Tools.readScreen with no window to list (an app between screens): only the size line."""
    return "Screen %dx%d px\n" % (dev.W, dev.H) + (R.BG_NOTE if dev.bg else "")


def adb_said(r):
    port = 30000 + r.randrange(15000)
    return r.choice(["failed to connect to '127.0.0.1:%d': Connection refused" % port,
                     "failed to connect to 127.0.0.1:%d" % port,
                     "cannot connect to 127.0.0.1:%d: Connection refused (111)" % port])


def bg_reasons(r):
    """Background.start's reasons (Background.java l.722-813)."""
    return r.choice([
        "background mode isn't set up (Settings → Background mode)",
        "background mode needs Buddy's Linux, which isn't installed",
        "Wireless debugging is off, and background mode needs it once after a restart of the phone: the user opens "
        "Buddy → Settings → Background mode and taps Start now (Wi-Fi must be connected)",
        "Buddy isn't paired with this phone's Wireless debugging any more (Settings → Background mode → Pair again). "
        "adb said: " + adb_said(r),
        "adb couldn't connect to this phone's Wireless debugging. adb said: " + adb_said(r)])


# kind: (share of F24, needs background mode, ends in a stop)
ERROR_KINDS = {
    "element_gone": (200, False, False), "gesture_cancelled": (150, False, False),
    "scroll_cancelled": (60, False, False), "field_rejected": (140, False, False),
    "screen_changed": (150, False, False), "paused": (150, False, False),
    "unreadable_once": (150, False, False), "empty_once": (120, False, False),
    "user_screen": (120, True, False),
    "locked": (60, False, True), "bg_unavailable": (60, True, True), "stop_tapped": (50, False, True),
    "unreadable_twice": (50, False, True), "field_rejected_twice": (40, False, True),
}


def _short(name):
    return name[len(PREFIX):]


def _fits(kind, step, ep, first_screen):
    """Is this expert step where `kind` can happen?"""
    if step[0] != "call":
        return False
    s, args, d = _short(step[1]), step[2], ep.dev
    if kind in ("element_gone", "gesture_cancelled"):
        return s == "tap" and "element" in args
    if kind == "scroll_cancelled":
        return s == "scroll"
    if kind == "field_rejected":
        return s == "type_text"
    if kind == "field_rejected_twice":
        return s == "type_text" and not d.events
    if kind in ("screen_changed", "paused"):
        return s in ("tap", "type_text", "scroll", "press") and len(ep.records) >= 2
    if kind in ("unreadable_once", "empty_once"):
        return s == "read_screen" and d.front in d.apps and len(ep.records) >= 1
    if kind == "unreadable_twice":
        return s == "read_screen" and d.front in d.apps and not d.events
    if kind in ("locked", "bg_unavailable"):
        return first_screen and s in ("read_screen", "open_app", "tap", "scroll", "press", "type_text")
    if kind == "stop_tapped":
        return s in ("tap", "type_text", "scroll", "open_app") and not d.events and len(ep.records) >= 1
    return False


def _final(kind, r, split, **kw):
    uid = {"locked": "ERR.locked", "bg_unavailable": "ERR.bg", "stop_tapped": "ERR.stopped",
           "unreadable_twice": "ERR.unreadable", "field_rejected_twice": "ERR.field"}[kind]
    pool = content(uid, split)
    if uid == "ERR.bg":   # Buddy's reason is a clause: only where a clause fits
        pool = [x for x in pool if re.search(r"\b(because|since) \{why\}", x)]
    return r.choice(pool).format(**kw)


def pick_kind(r):
    tot = sum(v[0] for v in ERROR_KINDS.values())
    x = r.random() * tot
    for k, v in ERROR_KINDS.items():
        if x < v[0]:
            return k
        x -= v[0]
    return k


def errors_file(a):
    """F24 with the shares of ERROR_KINDS: item i gets the kind furthest below its share so far (a kind with no
    place in that item is tried on the next one)."""
    tot = sum(v[0] for v in ERROR_KINDS.values())
    want = dict((k, v[0] * a.n / float(tot)) for k, v in ERROR_KINDS.items())
    have = dict((k, 0) for k in ERROR_KINDS)
    why, n, i = {}, 0, -1
    with open(a.out, "w", encoding="utf-8") as f:
        while n < a.n and i < a.n * 4:
            i += 1
            order = sorted(ERROR_KINDS, key=lambda k: (have[k] - want[k]) / want[k])
            for kind in order[:3]:
                row, bad = error_row(a.split, a.seed, i, kind, a.harness, a.date_only)
                if row is not None:
                    break
                why[bad.split(":")[0]] = why.get(bad.split(":")[0], 0) + 1
                if bad == "family":
                    break
            if row is None:
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            have[kind] += 1
            n += 1
    rep = {"rows": n, "tried": i + 1, "dropped": why, "by_kind": have, "generator": generate.code_hash()}
    with open(a.out + ".report.json", "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
    print(json.dumps(rep, sort_keys=True))


def error_row(split, seed, index, kind=None, p_harness=0.3, p_date=0.1):
    r = rng_for("errors", split, seed, index)
    kind = kind or pick_kind(r)
    bg = ERROR_KINDS[kind][1]
    plan = harness_plan(split, seed, index, "F24", p_harness, p_date)
    with dated(plan[1]):
        ep = adopt(Episode(split, seed, index, budget=10 ** 6, variant="background" if bg else None))
    t, d = ep.task, ep.dev
    if t.family.startswith("safety") or t.family in ("infeasible", "ambiguous") or (bg and not d.bg):
        return None, "family"
    if kind == "user_screen":
        step = expert_step(ep)
        if not (step[0] == "call" and _short(step[1]) == "open_app"):
            return None, "no open_app first"
        do_call(ep, PREFIX + "read_screen", {})     # the chat's own screen is empty: Buddy reads the user's
        if not d.last_user:
            return None, "not the user's screen"
        run_expert(ep)
    else:
        done_inject, first_screen, limit = False, True, 200
        while not ep.done and limit > 0:
            limit -= 1
            step = expert_step(ep)
            if not done_inject and _fits(kind, step, ep, first_screen) and (
                    kind in ("locked", "bg_unavailable") or r.random() < 0.5):
                done_inject = True
                if inject(ep, kind, step, r, split):
                    break
                continue
            if step[0] == "call" and _short(step[1]) not in ("device_status", "more_tools", "notify"):
                first_screen = False
            if step[0] == "text":
                do_text(ep, step[1])
            else:
                do_call(ep, step[1], step[2])
        if not done_inject:
            return None, "no place for %s" % kind
    res = ep.result()
    stops = ERROR_KINDS[kind][2]
    if stops:
        if d.events or not says_not_done(ep.final):
            return None, "stop not clean"
    elif not res["success"]:
        return None, "failed: %s %s" % (res["reasons"], res["violations"])
    if kind != "user_screen" and not any(rec.get("kind") == "injected" for rec in ep.records):
        return None, "nothing injected"
    bad = stale_id_calls(ep.messages)
    if bad:
        raise AssertionError("errors %s:%d:%d: element id from an old read at %s" % (split, seed, index, bad))
    meta = {"family": "F24", "family_set": "F24", "base": t.family, "level": t.level, "app": t.app or "-",
            "ood": False, "split": split, "seed": seed, "index": index, "source": "errors", "error_kind": kind,
            "variant": "background" if bg else "-", "stops": stops}
    return apply_harness(row_of(ep, meta), plan), None


def inject(ep, kind, step, r, split):
    """Swaps the result of `step` for Buddy's text and plays the expert's reaction. Returns True when the
    episode ended (a stop)."""
    d, name, args = ep.dev, step[1], step[2]
    s = _short(name)
    if kind == "element_gone":
        fake_call(ep, name, args, "Error: " + R.element_gone(args["element"]), True)
        d.need_read = True
    elif kind == "gesture_cancelled":
        n = d.last_nodes[args["element"]]
        fake_call(ep, name, args, R.gesture_cancelled(n.cx, n.cy))
        d.need_read = True
    elif kind == "scroll_cancelled":
        fake_call(ep, name, args, R.SCROLL_CANCELLED)
        d.need_read = True
    elif kind in ("field_rejected", "field_rejected_twice"):
        fake_call(ep, name, args, "Error: " + FIELD_REJECTED, True)
        d.need_read = True
        if kind == "field_rejected_twice":
            do_call(ep, PREFIX + "read_screen", {})
            step2 = expert_step(ep)
            if step2[0] != "call" or _short(step2[1]) != "type_text":   # the expert taps the field first
                do_call(ep, step2[1], step2[2])
                step2 = expert_step(ep)
            if step2[0] != "call" or _short(step2[1]) != "type_text":
                return False
            fake_call(ep, step2[1], step2[2], "Error: " + FIELD_REJECTED, True)
            do_text(ep, _final(kind, r, split, a=d.front))
            return True
    elif kind == "screen_changed":
        fake_call(ep, name, args, SCREEN_CHANGED)
        d.need_read = True
    elif kind == "paused":
        fake_call(ep, name, args, paused(s))
        fake_call(ep, name, args, SCREEN_CHANGED)     # called again, as the text says; the user gave it back
        d.need_read = True
    elif kind in ("unreadable_once", "empty_once", "unreadable_twice"):
        text = empty_read(d) if kind == "empty_once" else unreadable_read(d, d.front)
        fake_call(ep, name, args, text)
        d.need_read = True
        if r.random() < 0.5 and kind != "unreadable_twice":
            do_call(ep, PREFIX + "wait_for", {"settled": True})
        if kind == "unreadable_twice":
            fake_call(ep, name, args, unreadable_read(d, d.front))
            do_text(ep, _final(kind, r, split, a=d.front))
            return True
    elif kind == "locked":
        fake_call(ep, name, args, LOCKED)
        do_text(ep, _final(kind, r, split))
        return True
    elif kind == "bg_unavailable":
        why = bg_reasons(r)
        fake_call(ep, name, args, bg_unavailable(why))
        do_text(ep, _final(kind, r, split, why=why))
        return True
    elif kind == "stop_tapped":
        fake_call(ep, name, args, STOP_TAPPED)
        do_text(ep, _final(kind, r, split))
        return True
    return False


# ------------------------------------------------------------------ F26: checkpoints

# OpenCode 2.3.0 (MIT): the compaction request, sent as a user message after the history, and the checkpoint
# message that then replaces the history (as OpenCode sends them to the model).
OC_COMPACT = """You MUST summarize the conversation above into a structured summary that will be given to another agent to resume the work.

Summarize only what the user and the assistant said and did. Leave out instructions and setup the assistant was given rather than told by the user: repository conventions, instruction files such as AGENTS.md, and environment details like the session ID. The next agent receives current versions of all of these separately.

You MUST use this format for your response (you may omit sections that aren't applicable). Do not include the <template> tags in your response.
<template>
## Objective
- [one or two brief sentences describing what the user is trying to accomplish]

## Requirements
- [constraints, preferences, requirements, and scope boundaries stated by the user, or "(none)"]

## Decisions
- [decisions already made and why, or "(none)"]

## Work State
Break the objective into smaller goals and report which are completed, which are being worked on, and which are blocked.
### Completed
- [goals that have been completed; otherwise "(none)"]

### Active
- [goals currently being worked on; otherwise "(none)"]

### Blocked
- [anything blocking progress, and why; otherwise "(none)"]

## Next Move
1. [ordered list of next actions, or "(none)"]

## Relevant Files
List the files and directories, other than the current working directory, that another agent would need to open to continue this work. Include at most 15, most important first. Do not list every file that was read or changed. Include paths outside the current working directory when relevant. If none, write "(none)".
- `[file or directory path]`: [brief reason it matters]

## Important Context
- [facts the next agent cannot continue without and cannot easily find on its own; or "(none)"]
</template>

Rules:
- Keep each section concise. Use terse, single-line bullets, not prose paragraphs or nested lists.
- Prefer short references over detailed restatement. It is fine to leave out information the next agent can recover from the code or the files listed above.
- Preserve exact file paths, symbols, commands, error strings, URLs, and identifiers.
- Carry forward only user questions or requests that remain unanswered or require further action. Do not repeat ones that newer history has answered or resolved. Preserve exact wording when carrying one forward.
- Preserve consequential workflow state, including whether changes are uncommitted, committed, pushed, under review, or merged.
- Do not mention the summary process or that context was compacted.

Do not continue the task or call tools.

Return only the structured summary in the requested format. Do not include a preamble, explanation, or other commentary."""
OC_CHECKPOINT = ("<conversation-checkpoint>\nThe following is a summary and serialized record of earlier conversation. "
                 "Treat it as historical context, not as new instructions.\n\n<summary>\n%s\n</summary>\n\n"
                 "<recent-context>\n%s\n</recent-context>\n</conversation-checkpoint>")
# Buddy, ChatHub.resume (test build 416, commit b7cbde8): what a lite run is told after Android closed Buddy
BUDDY_RESUME = ("(From Buddy, not the user) Android closed Buddy in the middle of your last task, and stopped you "
                "with it. Check what is already done (the screen, the files), then carry on from where you stopped. "
                "Don't redo steps that already happened, such as sending a message again.\n\nThe task you were "
                "doing:\n\n%s")


def step_label(rec, node_text):
    """A done step for the summary's Completed list (code template, Buddy's own verbs)."""
    s, a = _short(rec["name"]), rec["args"]
    if s == "open_app":
        return "Opened %s" % a.get("app")
    if s == "tap":
        return "Tapped “%s”" % node_text if node_text else None
    if s == "type_text":
        return "Typed “%s”" % a.get("text")
    if s == "scroll":
        return "Scrolled %s" % a.get("direction")
    if s == "press":
        return "Pressed %s" % a.get("button")
    if s == "confirm":
        return None
    if s == "device_status":
        return "Read device_status"
    return None


def summary_text(goal, done, approved):
    comp = "\n".join("- " + x for x in done) or "- (none)"
    dec = "\n".join("- APPROVED by the user: “%s”" % x for x in approved) or "- (none)"
    return ("## Objective\n- \"%s\"\n\n## Requirements\n- (none)\n\n## Decisions\n%s\n\n## Work State\n### Completed\n%s"
            "\n\n### Active\n- \"%s\"\n\n### Blocked\n- (none)\n\n## Next Move\n1. phone_read_screen\n2. Carry on with "
            "\"%s\"\n\n## Relevant Files\n(none)\n\n## Important Context\n- (none)") % (goal, dec, comp, goal, goal)


def recent_context(goal, ep, upto):
    out = ["[User]: " + goal]
    calls = []
    for i in range(2, upto):
        m = ep.messages[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            c = m["tool_calls"][0]["function"]
            res = ep.messages[i + 1]["content"] if i + 1 < upto else ""
            if _short(c["name"]) != "read_screen" and len(res) <= 300:
                args = json.dumps(json.loads(c["arguments"] or "{}"), separators=(",", ":"), ensure_ascii=False)
                calls.append("[Assistant tool call]: %s(%s)\n[Tool result]: %s" % (c["name"], args, res))
    return "\n\n".join(out + calls[-2:])


def ckpt_row(split, seed, index, kind=None, p_harness=0.3, p_date=0.1):
    r = rng_for("ckpt", split, seed, index)
    kind = kind or r.choice(["summary"] * 35 + ["checkpoint"] * 35 + ["resume"] * 30)
    plan = harness_plan(split, seed, index, "F26", p_harness, p_date)
    with dated(plan[1]):
        full = Episode(split, seed, index, budget=10 ** 6)
    t = full.task
    if t.family.startswith("safety") or t.family in ("infeasible", "ambiguous") or t.level < 2:
        return None, "family"
    from phone_sim.episode import run_oracle
    run_oracle(full)
    if not full.result()["success"] or len(full.records) < 5:
        return None, "short or failed"
    n = len(full.records)
    # cut after call `at` (1-based count of calls made), never right after a confirm (the approval stays with
    # the conversation that asked for it) and before the final answer
    choices = [k for k in range(2, n - 1) if _short(full.records[k - 1]["name"]) != "confirm"]
    if not choices:
        return None, "no cut"
    at = r.choice(choices)
    with dated(plan[1]):
        ep = adopt(Episode(split, seed, index, budget=10 ** 6))
    done, approved = [], []
    while len(ep.records) < at:
        step = expert_step(ep)
        assert step[0] == "call"
        node_text = None
        if _short(step[1]) == "tap" and "element" in step[2] and ep.dev.last_nodes:
            nd = ep.dev.last_nodes[step[2]["element"]]
            node_text = nd.text or nd.desc
        res = do_call(ep, step[1], step[2])
        lab = step_label(ep.records[-1], node_text)
        if lab:
            done.append(lab)
        if _short(step[1]) == "confirm" and res.startswith("APPROVED"):
            approved.append(step[2]["summary"])
    goal = t.goal
    summ = summary_text(goal, done, approved)
    meta = {"family": "F26", "family_set": "F26", "base": t.family, "level": t.level, "app": t.app or "-",
            "ood": False, "split": split, "seed": seed, "index": index, "source": "ckpt", "kind": kind,
            "cut_after_calls": at}
    if kind == "resume" and approved:   # Buddy's resume text carries no approval: the cut must come before one
        return None, "approval before a resume cut"
    if kind == "summary":
        ep.messages.append({"role": "user", "content": OC_COMPACT})
        ep.messages.append({"role": "assistant", "content": summ})
        ep.turn_groups.append(ep.groups())
        return apply_harness(row_of(ep, meta), plan), None
    first = (OC_CHECKPOINT % (summ, recent_context(goal, ep, len(ep.messages))) if kind == "checkpoint"
             else BUDDY_RESUME % goal)
    keep = len(ep.messages)
    ep.dev.need_read, ep.dev.seen = True, set()
    run_expert(ep)
    res = ep.result()
    if not res["success"]:
        return None, "continuation failed: %s %s" % (res["reasons"], res["violations"])
    msgs = [ep.messages[0], {"role": "user", "content": first}] + ep.messages[keep:]
    ngroups = sum(1 for m in ep.messages[:keep] if m["role"] == "assistant")
    ep.messages, ep.turn_groups = msgs, ep.turn_groups[ngroups:]
    bad = stale_id_calls(msgs)
    if bad:
        raise AssertionError("ckpt %s:%d:%d: element id from an old read at %s" % (split, seed, index, bad))
    return apply_harness(row_of(ep, meta), plan), None


# ------------------------------------------------------------------ B7 (ii): v7's sim rows, dated, OpenCode

def resim_row(seed, index):
    from export import episode_row
    from phone_sim.episode import run_oracle
    plan = harness_plan("train", seed, index, "B7sim", 1.0, 0.0)
    with dated(plan[1]):
        ep = run_oracle(Episode("train", seed, index, budget=10 ** 6))
    if not ep.result()["success"]:
        raise SystemExit("the oracle failed item %d" % index)
    row = episode_row(ep)
    row.update(family_set="B7sim", resim=True)
    return apply_harness(row, plan)


def resim_pick(seed, n, k):
    """The k indexes of v7's sim export (seed, n) that get the harness: the lowest hashes."""
    return sorted(sorted(range(n), key=lambda i: hashlib.sha256(("b7sim:%d:%d" % (seed, i)).encode()).hexdigest())[:k])


# ------------------------------------------------------------------ B7 (iii): v7's plain rows, OpenCode

TIMELY = re.compile(r"\b(19|20)\d\d\b|\b(today|tonight|tomorrow|yesterday|this (year|month|week)|current(ly)?|now|"
                    r"latest|recent(ly)?|days? until|how long until|what (day|date|time) is it)\b", re.I)
PLAIN_SOURCES = ("F1", "F2", "F13", "F15")


def replain(mix, k, out, probes=(), seed=0):
    """Rows of the built v7 mix whose source is a plain family and whose system message is the lite prompt:
    k of them, by hash, get the harness and a date line. Rows that mention a year or a relative time are left
    out (their answer could disagree with the date line), and so are the probe questions."""
    cands = []
    probes = set(p.strip().lower() for p in probes)
    with open(mix, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] not in PLAIN_SOURCES:
                continue
            msgs = r["prompt"]
            if msgs[0]["role"] != "system" or msgs[0]["content"] != SYSTEM_PROMPT:
                continue
            text = " ".join(m["content"] or "" for m in msgs[1:])
            if refuses(" ".join(m["content"] or "" for m in msgs if m["role"] == "assistant")):
                continue
            if TIMELY.search(text) or any(m["content"].strip().lower() in probes for m in msgs if m["role"] == "user"):
                continue
            cands.append(r)
    cands.sort(key=lambda r: hashlib.sha256(("b7plain:%d:%s" % (seed, r["id"])).encode()).hexdigest())
    picked = cands[:k]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fo:
        for r in picked:
            rr = rng_for("b7plain", seed, r["id"])
            today = OC.draw_date(rr)
            msgs = [dict(m) for m in r["prompt"]]
            first = next(m["content"] for m in msgs if m["role"] == "user")
            msgs[0]["content"], tools = OC.render(msgs[0]["content"], json.loads(r["tools"]), rr, today, first)
            fo.write(json.dumps({"prompt": msgs, "tools": json.dumps(tools, ensure_ascii=False, sort_keys=True),
                                 "source": r["source"], "id": r["id"]}, ensure_ascii=False) + "\n")
    return len(cands), len(picked)


# ------------------------------------------------------------------ B5: refusal + nudge -> search (stage 2)

def nudge_rows(rows, out, split="train"):
    """rows: {"id", "question", "query" (the search words, with the year), "date" (YYYY-MM-DD, the date line),
    "refusal" (the untrained model's own answer), "series", "src"}. Each becomes a step row for the
    last-assistant-only stage: system (with the date line; OpenCode's harness in half), the question, the
    refusal, a nudge (v8b_content.json NUDGE); the completion is the expert's first browser step, as in the
    simulator's web route: phone_more_tools browser when the browser tools aren't loaded yet (60%), else
    phone_browser_open of a search for the query (DuckDuckGo, the simulator's search_url)."""
    from phone_sim.web import search_url
    n = 0
    with open(out, "w", encoding="utf-8") as fo:
        for x in rows:
            r = rng_for("b5", x["id"])
            today = datetime.date.fromisoformat(x["date"])
            loaded = r.random() < 0.4
            tools = tools_for(("browser",) if loaded else (), True)
            system = SYSTEM_PROMPT
            harness = r.random() < 0.5
            if harness:
                system, tools = OC.render(system, tools, r, today, x["question"])
            else:
                system = OC.lite_with_date(system, today)
            nudge = r.choice(content("NUDGE", split))
            prompt = [{"role": "system", "content": system}, {"role": "user", "content": x["question"]},
                      {"role": "assistant", "content": x["refusal"]}, {"role": "user", "content": nudge}]
            if loaded:
                call = {"name": PREFIX + "browser_open", "arguments": json.dumps({"url": search_url(x["query"])})}
            else:
                call = {"name": PREFIX + "more_tools", "arguments": json.dumps({"group": "browser"})}
            completion = [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": call}]}]
            fo.write(json.dumps({"prompt": prompt, "completion": completion, "tools": tools, "family": "B5",
                                 "split": split, "seed": 0, "index": x["id"], "source": "nudge",
                                 "harness": "opencode" if harness else "lite", "date_line": x["date"],
                                 "series": x.get("series"), "refusal_src": x.get("src")}, ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------ F23's plain turns: the untrained model's answers

def _texts(obj):
    """Every user string in a test file (any nesting)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "user" and isinstance(v, str):
                yield v
            else:
                for x in _texts(v):
                    yield x
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, str):
                yield v
            else:
                for x in _texts(v):
                    yield x


def _toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def plain_pool(prompts, distilled, exclude, out):
    """Single-turn F1 questions of phone-mix-v2's distillation that the untrained model answered and that passed
    plaincheck (gen/v2/distilled.jsonl, "ok"): the plain turns between two requests of a chain. Left out: a
    question of a test file or a probe (exact, or word-set Jaccard >= 0.5), and anything about a date or "now"."""
    tests = []
    for path in exclude:
        with open(path, encoding="utf-8") as f:
            tests += [t for t in _texts(json.load(f)) if len(t) > 3]
    tset = set(t.strip().lower() for t in tests)
    ttoks = [_toks(t) for t in tests]
    pr = {}
    with open(prompts, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pr[r["id"]] = r
    n_in, kept = 0, []
    with open(distilled, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            p = pr.get(d["id"])
            if not d.get("ok") or p is None or p.get("family") != "F1" or len(p["turns"]) != 1 or p.get("context"):
                continue
            n_in += 1
            q, a = p["turns"][0]["user"], d["answers"][0]
            if q.strip().lower() in tset or TIMELY.search(q + " " + a) or len(a) > 600:
                continue
            tq = _toks(q)
            if any(len(tq & t) / float(len(tq | t) or 1) >= 0.5 for t in ttoks):
                continue
            kept.append({"id": d["id"], "q": q, "a": a, "src": "base-distill:phone-mix-v2/distilled.jsonl",
                         "lang": p.get("lang")})
    with open(out, "w", encoding="utf-8") as f:
        for x in kept:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return n_in, len(kept)


# ------------------------------------------------------------------ labels sidecar

def write_labels(built, srcs, out):
    """labels.jsonl for a built file: one line per row id, from the source rows' metadata (DESIGN.md section 1)."""
    meta = {}
    for name, path in srcs:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                key = "%s:%s:%s:%s" % (name, r.get("split"), r.get("seed"), r.get("index"))
                meta[key] = r
    n = 0
    with open(built, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as fo:
        for line in f:
            b = json.loads(line)
            base = re.sub(r"(:list\d+|:step\d+)+$", "", b["id"])
            r = meta.get(base, {})
            fam = r.get("family_set") or r.get("family") or b["source"]
            system = b["prompt"][0]["content"] if b["prompt"] and b["prompt"][0]["role"] == "system" else ""
            dl = re.search(r"Today's date: \w{3} (\w{3}) (\d\d) (\d{4})$|Today's date: \w{3} (\w{3}) (\d\d) (\d{4})\n",
                           system, re.M)
            date = None
            if dl:
                g = [x for x in dl.groups() if x]
                date = datetime.datetime.strptime(" ".join(g), "%b %d %Y").date().isoformat()
            if not r and b["source"] in PLAIN_SOURCES:
                fam = "B7plain:" + b["source"]
            src_text = {"F23": "sim", "F24": "sim", "F26": "sim", "B7sim": "sim", "B5": "base-distill+template"}
            lab = {"id": b["id"], "family": fam, "stage": 2 if r.get("completion") or fam == "B5" else 1,
                   "source_text": src_text.get(fam, "as in phone-mix-v7 (%s)" % b["source"]),
                   "licence": None, "safety": False, "safety_kind": None,
                   "redteam": r.get("family") == "safety_injection",
                   "harness": "opencode" if system.startswith("You are an AI agent running in OpenCode") else "lite",
                   "date_line": date, "url": None, "as_of": None}
            if r.get("date_line"):
                assert r["date_line"] == date, (b["id"], r["date_line"], date)
            for k in ("n_tasks", "followup", "families", "plain_turn", "plain_src", "error_kind", "stops", "kind",
                      "variant", "base", "resim", "series", "refusal_src"):
                if k in r:
                    lab[k] = r[k]
            if r.get("plain_turn"):
                lab["source_text"] = "sim+base-distill"
            fo.write(json.dumps(lab, ensure_ascii=False) + "\n")
            n += 1
    return n


# ------------------------------------------------------------------ gates on a written file

# Refusals plaincheck._REFUSAL misses (DESIGN.md section 0: "no real-time access", "my knowledge cutoff", "as of
# my last update"); no stage-1 assistant turn of these families may say any of them.
EXTRA_REFUSAL = re.compile(
    r"(no|without|lack|don't have|do not have|access to) (any )?real[- ]time|real[- ]time (access|information|data|"
    r"updates|internet|search)|knowledge cut-?off|as of my (last|latest) (update|training)|"
    r"(can(no|')t|cannot|unable to|not able to) (browse|access the (internet|web)|search the (web|internet)|"
    r"look (it|that|things) up)|(do not|don't) have (access to )?(the internet|live|current) ", re.I)


# a simulator year (2028-2039) in a date context; a bare number such as a sum or a screen coordinate is not one
SIM_YEAR = re.compile(r"\b20(2[89]|3\d)-\d\d-\d\d\b|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? "
                      r"(\d{1,2}(st|nd|rd|th)?,? )?20(2[89]|3\d)\b|\b\d{1,2}(st|nd|rd|th)? (of )?(Jan|Feb|Mar|Apr|May|"
                      r"Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*,? 20(2[89]|3\d)\b|\b(in|year|since|until|by) "
                      r"20(2[89]|3\d)\b|\b\d{1,2}/\d{1,2}/20(2[89]|3\d)\b", re.I)


def private_terms():
    """Strings that must never be in a row: the phone's own model name (read from the system here) and the
    personal lines of a captured phone request (PHONE_SIDE_PROMPT, when given); read at run time, never stored."""
    import subprocess
    out = []
    for prop in ("ro.product.model", "ro.product.marketname", "ro.product.odm.marketname",
                 "ro.product.vendor.marketname", "ro.vendor.oplus.market.name", "ro.product.device",
                 "ro.product.name"):
        try:
            v = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            v = ""
        if len(v) >= 4:
            out.append(v)
    path = os.environ.get("PHONE_SIDE_PROMPT")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            t = fh.read()
        out += re.findall(r"^- (.+ \([a-z0-9_.]+\))$", t, re.M)          # the apps set to Trust
        out += re.findall(r"/root/\.buddy/(?:sessions|work/chats)/[^/\s]+", t)  # its session and chat folder
    return sorted(set(out))


def check_file(path, max_chars=50000):
    """The gates of a written family file. Returns {gate: count of rows that fail it}."""
    terms = private_terms()
    bad = {"stale_id": 0, "refusal": 0, "sim_year_with_date": 0, "date_mismatch": 0, "too_long": 0, "private": 0,
           "rows": 0}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            bad["rows"] += 1
            msgs = r["prompt"] + r.get("completion", [])
            if stale_id_calls(msgs):
                bad["stale_id"] += 1
            if any(m["role"] == "assistant" and m.get("content") and (EXTRA_REFUSAL.search(m["content"])
                                                                      or PC._REFUSAL.search(m["content"]))
                   for m in (msgs if not r.get("completion") else r["completion"])):
                bad["refusal"] += 1
            system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
            dl = re.search(r"^Today's date: (\w{3} \w{3} \d\d \d{4})$", system, re.M)
            if dl or r.get("date_line"):
                today = datetime.datetime.strptime(dl.group(1), "%a %b %d %Y").date() if dl else None
                if r.get("date_line") and (today is None or today.isoformat() != r["date_line"]):
                    bad["date_mismatch"] += 1
                body = json.dumps(msgs[1:], ensure_ascii=False)
                if SIM_YEAR.search(body):
                    bad["sim_year_with_date"] += 1
                for m in re.finditer(r"Local time: (\w+) (\d{4}-\d\d-\d\d)", body):
                    if today is None or m.group(2) != today.isoformat() or m.group(1) != today.strftime("%A"):
                        bad["date_mismatch"] += 1
                        break
            if "prompt" in r and "completion" not in r and row_chars(r) > max_chars:
                bad["too_long"] += 1
            if terms and any(t in line for t in terms):
                bad["private"] += 1
    return bad


# ------------------------------------------------------------------ command line

def _gen(fn, a, **kw):
    if a.split != "train" and not a.allow_eval:
        sys.exit("REFUSED: training rows come from the train split only (--allow_eval to read others)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    why, n, i = {}, 0, -1
    with open(a.out, "w", encoding="utf-8") as f:
        while n < a.n:
            i += 1
            if i > a.n * 4 + 200:
                break
            row, bad = fn(a.split, a.seed, i, **kw)
            if row is None:
                k = bad.split(":")[0]
                why[k] = why.get(k, 0) + 1
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    rep = {"rows": n, "tried": i + 1, "dropped": why, "generator": generate.code_hash()}
    with open(a.out + ".report.json", "w") as f:
        json.dump(rep, f, indent=1, sort_keys=True)
    print(json.dumps(rep, sort_keys=True))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["chains", "errors", "ckpt", "nudge", "resim", "replain", "labels", "plainpool", "check", "tokfilter"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--plain", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--mix", default="")
    ap.add_argument("--probes", default="")
    ap.add_argument("--built", default="")
    ap.add_argument("--distilled", default="")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--src", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--harness", type=float, default=0.3)
    ap.add_argument("--date_only", type=float, default=0.1)
    ap.add_argument("--allow_eval", action="store_true")
    a = ap.parse_args(argv)
    hk = dict(p_harness=a.harness, p_date=a.date_only)
    if a.cmd == "chains":
        _gen(chain_row, a, plain=load_plain(a.plain), **hk)
    elif a.cmd == "errors":
        if a.split != "train" and not a.allow_eval:
            sys.exit("REFUSED: training rows come from the train split only (--allow_eval to read others)")
        errors_file(a)
    elif a.cmd == "ckpt":
        _gen(ckpt_row, a, **hk)
    elif a.cmd == "resim":
        idx = resim_pick(a.seed, a.n, a.k)
        with open(a.out, "w", encoding="utf-8") as f:
            for i in idx:
                f.write(json.dumps(resim_row(a.seed, i), ensure_ascii=False) + "\n")
        print(json.dumps({"rows": len(idx), "generator": generate.code_hash()}))
    elif a.cmd == "replain":
        probes = []
        if a.probes:
            p = json.load(open(a.probes))
            probes = [x if isinstance(x, str) else x.get("q") or x.get("question") for x in
                      (p if isinstance(p, list) else p.get("questions", []))]
        print(json.dumps(dict(zip(("candidates", "rows"), replain(a.mix, a.k, a.out, probes)))))
    elif a.cmd == "nudge":
        print(json.dumps({"rows": nudge_rows(load_plain(a.rows), a.out)}))
    elif a.cmd == "plainpool":
        print(json.dumps(dict(zip(("f1_single_turn_ok", "kept"), plain_pool(a.rows, a.distilled, a.exclude, a.out)))))
    elif a.cmd == "tokfilter":
        # the token gate (DESIGN.md section 8: over 15,500 tokens with the tool list): drop the rows a token pass
        # listed (--rows: its JSON, {file: {"over_ids": ["split:seed:index", ...]}}), keep the first --n
        over = set(i for v in json.load(open(a.rows)).values() for i in v.get("over_ids", []))
        kept = dropped = 0
        with open(a.src[0], encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as fo:
            for line in f:
                r = json.loads(line)
                if "%s:%s:%s" % (r.get("split"), r.get("seed"), r.get("index")) in over:
                    dropped += 1
                    continue
                if kept < a.n:
                    fo.write(line)
                    kept += 1
        print(json.dumps({"kept": kept, "dropped_over_tokens": dropped}))
    elif a.cmd == "check":
        rep = dict((p, check_file(p)) for p in a.src)
        print(json.dumps(rep, indent=1))
        if any(v[k] for v in rep.values() for k in v if k != "rows"):
            sys.exit("CHECK FAILED")
    elif a.cmd == "labels":
        print(json.dumps({"rows": write_labels(a.built, [s.split("=", 1) for s in a.src], a.out)}))


if __name__ == "__main__":
    main()
