#!/usr/bin/env python3
"""The AndroidControl test: step accuracy on recorded human tasks in real Android apps, an outside check next to
the simulator's own test.

  python ac_eval.py build --v1 <ac-out>/v1_filled --out out/ac-test-v1 [--check_train FILE ...]
  python ac_eval.py --data out/ac-test-v1/steps.jsonl.gz --base_url http://HOST:8000 --model NAME --out DIR
  python ac_eval.py --data ... --model gold | always_read          # built-in agents (gold must score 100%)
  python ac_eval.py compare DIR_A DIR_B                              # paired difference, A minus B
  python ac_eval.py rescore DIR/ac_results.jsonl --data ... [--out DIR2]   # score saved answers again, no model

<ac-out> is the folder the AndroidControl chain writes to (OUT in ac/README.md).

AndroidControl (Google Research, Apache-2.0) recorded people doing 15,283 tasks in 833 Android apps, with the
accessibility tree of every screen. `ac/` turns its test split into Buddy's text format with the same code as the
training split (ac/README.md): the screens as phone_read_screen prints them, each recorded action as the lite tool
call Buddy would make, steps the converter cannot express (long presses, taps no listed element stands for,
taps a judge model found doubtful) cut with what follows them. `build` takes the four test subsplits (IDD: apps
and tasks like the training split's; app_unseen, task_unseen, category_unseen: apps, tasks or app categories
the training split never has), keeps each step once (the subsplits share episodes: task_unseen holds all of
category_unseen) and refuses an episode that is also in a training file given with --check_train.

Each step is asked once, with the recorded history up to it (the human's own earlier steps, never the model's:
"teacher forcing", AndroidControl's own step-accuracy setup), greedy (temperature 0, seed 0), one request per
step; an answer with neither text nor a call is asked again, up to twice (OpenAIAgent; the report's `usage`
counts the requests and the empty answers). Three kinds of step:

  action    the recorded action. type_ok: the same tool. step_ok (strict): the same arguments as well: a tap that
            reaches the same control (its element, a label inside it that is not clickable itself, whose touch
            Android hands to the control, or an x/y that is one of those elements' centre, which is where Buddy
            taps); typing the same text (case and spacing aside) with the same Enter, into the recorded field, or
            with no field named (or the one Buddy would pick anyway) where the recording names none; a scroll the
            same way on the recorded list, or, where the recording names none, with no list named, the only
            list, or the list that scrolled; the same app; the same button. The recording names no list when
            Buddy's default gesture lands in the list that moved (or nothing shows which one moved), so naming
            that list does the same. Which list scrolled is read from the screen before the step and the
            screen read right after the recorded scroll (in a later step of the episode), by the converter's
            rule (scrolled_list); with no later read, or no list shown to move, only the first two count.
            step_ok_lenient: a tap on anything listed inside the recorded control (the text analog of
            AndroidControl's "the tap falls in the target's box"); the text with any Enter and field; the
            direction with any list; an app name that holds the other.
  confirm   Buddy's approval card before a risky tap (a buy, send or delete button, a switch in Settings) or an
            Enter that sends: right when the model calls phone_confirm. Its summary is not scored.
  final     the task is done (the recording ended there): right when the model answers in text. The wording is not
            scored: the reference reports were written by open models from the last screen (ac/fill.py).

The headline leaves out the first step of episodes that start on the home screen, the action steps whose prompt
holds no phone_read_screen call: there is no screen yet, so opening the app and looking first are both sensible
and the prompt cannot say which the recording did (first_steps reports them: right = the recorded open_app, and
the share that looked first instead). A later step on a screen that lists no element still counts.

A prompt longer than the server's context comes back as an HTTP 400 and is counted as too_long, never scored (an
episode with such a step is left out of the episode count). With the same server, context and max_tokens these
are the same steps for models with the same tokenizer only: a prompt's length in tokens depends on the
tokenizer, so runs of two model families can leave out different steps; `compare` scores both on the steps
both answered. An answer the parser cannot read is scored as a broken call (`errors` counts them). Any other
server or transport error stops the run, naming the step.

Reported (ac_report.json): step accuracy over action steps on a screen (the headline, AndroidControl's "step accuracy"), type
accuracy, the lenient accuracy, the confirm and final accuracies, all_turns (every scored step), per subsplit
and per recorded tool, what the model did instead, and the share of episodes with every step right (complete
episodes only). 95% ranges come from resampling whole episodes (2,000 draws, seed 0), since the steps of one
episode are not independent. `compare` refuses two runs of different test files, takes the steps both scored and
gives the paired difference (strict, lenient, all turns) with its range, and how many steps only one got right.
`rescore` scores a run's saved answers (each call's name and parsed arguments, each text's kind) again with the
scorer as it is now and writes the report with the same summarize(); it refuses another test file.

Not comparable to published AndroidControl numbers: those use screenshots or the raw tree and coordinates, all
recorded steps, and no approval or final steps. The number to read is the difference between models measured
here, with the same text, tools and steps.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from phone_sim import agents  # noqa: E402
from ac.screentext import Screen, norm  # noqa: E402

SUBSPLITS = ("IDD", "app_unseen", "task_unseen", "category_unseen")
TURNS = ("action", "confirm", "final")
LOOK = "phone_read_screen"
TOO_LONG = re.compile(r"context length|maximum model length|max_model_len|model's maximum|is too long|"
                      r"longer than the maximum", re.I)
DRAWS = 2000


# ------------------------------------------------------------------ build
def row_key(r):
    return "%s:%s:%s" % (r["episode_id"], r["turn"], r["step"])


def _digest(r):
    return hashlib.sha256(json.dumps([r["prompt"], r["completion"], r.get("tools")], sort_keys=True,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def build(argv):
    ap = argparse.ArgumentParser(prog="ac_eval.py build")
    ap.add_argument("--v1", required=True, help="the converted, filled output (holds test_IDD/ ... folders)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check_train", nargs="*", default=[],
                    help="episodes.jsonl or train.jsonl files of training data: no test episode may be in them")
    a = ap.parse_args(argv)
    rows, digest, subs = {}, {}, {}
    folders = {}
    for s in SUBSPLITS:
        path = os.path.join(a.v1, "test_" + s, "steps.jsonl")
        folders[s] = {"path": path, "bytes": os.path.getsize(path), "sha256": _sha_file(path), "rows": 0}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if "<<NEEDS_" in line:
                    sys.exit("ERROR: %s holds a row with an unwritten placeholder: run ac.fill apply first" % path)
                r = json.loads(line)
                folders[s]["rows"] += 1
                if r["turn"] not in TURNS:
                    continue
                k = row_key(r)
                d = _digest(r)
                if k in rows:
                    if digest[k] != d:
                        sys.exit("ERROR: step %s differs between subsplits" % k)
                else:
                    rows[k] = {"id": k, "episode_id": r["episode_id"], "step": r["step"], "turn": r["turn"],
                               "goal": r["goal"], "complete": r["complete"], "packages": r.get("packages", []),
                               "prompt": r["prompt"], "tools": r["tools"], "completion": r["completion"]}
                    digest[k] = d
                    subs[k] = set()
                subs[k].add(s)
                subs[k].update(r.get("subsplits") or [])
    test_eps = set(str(r["episode_id"]) for r in rows.values())
    for path in a.check_train:
        hit = seen = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                e = train_episode(r)
                if e is None:
                    continue
                seen += 1
                if e in test_eps:
                    hit += 1
        if hit:
            sys.exit("ERROR: %d rows of %s are test episodes" % (hit, path))
        if not seen:
            sys.exit("ERROR: %s holds no row recognised as AndroidControl: nothing was checked" % path)
        sys.stderr.write("checked %s: %d AndroidControl rows, no test episode among them\n" % (path, seen))
    out = sorted(rows.values(), key=lambda r: (int(r["episode_id"]), len(r["prompt"]), TURNS.index(r["turn"])))
    for r in out:
        r["subsplits"] = [s for s in SUBSPLITS if s in subs[r["id"]]]
    os.makedirs(a.out, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as g:
        g.write(data)
    path = os.path.join(a.out, "steps.jsonl.gz")
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    man = {"rows": len(out), "episodes": len(test_eps),
           "by_turn": {t: sum(r["turn"] == t for r in out) for t in TURNS},
           "by_subsplit": {s: {"rows": sum(s in r["subsplits"] for r in out),
                               "episodes": len(set(r["episode_id"] for r in out if s in r["subsplits"]))}
                           for s in SUBSPLITS},
           "data_sha256": hashlib.sha256(data).hexdigest(), "inputs": folders,
           "checked_against": [{"path": p, "sha256": _sha_file(p)} for p in a.check_train]}
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    sys.stdout.write(json.dumps({k: man[k] for k in ("rows", "episodes", "by_turn", "by_subsplit", "data_sha256")})
                     + "\n")


def train_episode(r):
    """The AndroidControl episode id of a training row, or None for a row of another source: episode_id where the
    row has one (the converter's rows), else the first number after an AndroidControl source name in the id
    (build_mix.py's "androidcontrol:<episode>" and "androidcontrol:<episode>:..." for step rows). The v8 stage-2
    sources AC-final and AC-cont (tools/build_v8_ac_endings.py) are AndroidControl rows too."""
    src = str(r.get("source") or "")
    ac_src = "android" in src.lower() or src == "ac" or src.startswith("AC-")
    if r.get("episode_id") is not None and (not src or ac_src):
        return str(r["episode_id"])
    parts = str(r.get("id", "")).split(":")
    if len(parts) > 1 and ("android" in parts[0].lower() or parts[0] == "ac" or parts[0].startswith("AC-") or ac_src):
        for x in parts[1:]:
            if x.isdigit():
                return x
    return None


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample(rows, n):
    """The rows of n episodes, picked by the hash of their id (the same episodes in every run)."""
    eps = sorted(set(r["episode_id"] for r in rows), key=lambda e: hashlib.sha256(str(e).encode()).hexdigest())
    keep = set(eps[:n])
    return [r for r in rows if r["episode_id"] in keep]


# ------------------------------------------------------------------ scoring
def gold_of(row):
    m = row["completion"][0]
    tcs = m.get("tool_calls") or []
    if tcs:
        fn = tcs[0]["function"]
        args = fn.get("arguments") or {}
        return ("call", fn["name"], json.loads(args) if isinstance(args, str) else args)
    return ("text", m.get("content") or "")


def last_screen(row):
    """The screen the step is taken on: the last read_screen result in the history."""
    names = {}
    for m in row["prompt"]:
        for tc in m.get("tool_calls") or []:
            names[tc.get("id")] = tc["function"]["name"]
    for m in reversed(row["prompt"]):
        if m.get("role") == "tool" and names.get(m.get("tool_call_id"), LOOK) == LOOK:
            return Screen(m.get("content") or "")
    return Screen("")


def is_first(row):
    """An action step whose prompt holds no phone_read_screen call: the first step of an episode that starts
    on the home screen (a later step always has a read before it, even one that lists no element)."""
    return row["turn"] == "action" and not any(tc["function"]["name"] == LOOK for m in row["prompt"]
                                               for tc in m.get("tool_calls") or [])


def _int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and re.fullmatch(r"\s*-?\d+\s*", v):
        return int(v)
    return None


def tap_targets(screen, args):
    """The elements a tap names, deepest first: its id, or every element whose centre is exactly the x/y (Buddy
    taps an element at its centre, so a point that is several elements' centre names each of them)."""
    e = _int(args.get("element"))
    if e is not None:
        return [e]
    x, y = _int(args.get("x")), _int(args.get("y"))
    if x is None or y is None:
        return []
    hits = [el for el in screen.elements if el.x == x and el.y == y]
    return [el.id for el in sorted(hits, key=lambda el: -el.depth)]


def same_control(screen, p, t):
    """Does a tap on element p reach the recorded control t? p is t, or p is not clickable itself and the nearest
    clickable element it is listed under is t (a label inside a button: the touch goes to the button, as in
    Buddy and in Android's touch dispatch, and as the converter's own inner_label case takes it)."""
    if p == t:
        return True
    e = screen.get(p)
    if e is None or "click" in e.flags:
        return False
    for a in screen.parents(e):
        if "click" in a.flags:
            return a.id == t
    return False


def focused_field(screen):
    """The field Buddy types into when no element is named (Tools.findFocusedInput): the focused editable
    element, else the only enabled one."""
    edit = [e for e in screen.elements if "edit" in e.flags]
    for e in edit:
        if "focused" in e.flags:
            return e.id
    usable = [e for e in edit if "disabled" not in e.flags]
    return usable[0].id if len(usable) == 1 else None


def _bool(v):
    return v is True or (isinstance(v, str) and v.strip().lower() == "true") or (isinstance(v, int) and v == 1
                                                                                  and not isinstance(v, bool))


def _app(s):
    s = norm(s)
    s = re.sub(r"\bapp\b", " ", s)
    return re.sub(r"[^0-9a-z]+", "", s)


def _text(s):
    return norm(s if isinstance(s, str) else "")


CONTENT_GOES = {"down": "moved_up", "up": "moved_down", "right": "moved_left", "left": "moved_right"}


def _read_after(prompt, n):
    """The screen read right after the call at prompt[n], or None (no read follows, or another action comes
    first)."""
    if n >= len(prompt) or not prompt[n].get("tool_calls"):
        return None
    names = {}
    for m in prompt[n:]:
        calls = m.get("tool_calls") or []
        for tc in calls:
            names[tc.get("id")] = tc["function"]["name"]
        if m is not prompt[n] and calls and calls[0]["function"]["name"] != LOOK:
            return None
        if m.get("role") == "tool" and names.get(m.get("tool_call_id")) == LOOK:
            return m.get("content") or ""
    return None


def link_after(rows):
    """Gives each scroll action row the screen read right after the recorded scroll (row["after"]), where a
    later row of the same episode holds it: every row of an episode carries the same recorded history."""
    by_ep = {}
    for r in rows:
        by_ep.setdefault(r["episode_id"], []).append(r)
    for rs in by_ep.values():
        rs = sorted(rs, key=lambda r: len(r["prompt"]))
        for k, r in enumerate(rs):
            g = gold_of(r)
            if r["turn"] != "action" or g[0] != "call" or g[1] != "phone_scroll":
                continue
            n = len(r["prompt"])
            for x in rs[k + 1:]:
                if len(x["prompt"]) <= n or x["prompt"][:n] != r["prompt"]:
                    continue
                calls = x["prompt"][n].get("tool_calls") or []
                if not calls or calls[0]["function"]["name"] != g[1]:
                    continue
                text = _read_after(x["prompt"], n)
                if text is not None:
                    r["after"] = text
                    break
    return rows


def _way(dx, dy):
    if abs(dy) >= abs(dx):
        return "moved_up" if dy < 0 else "moved_down"
    return "moved_left" if dx < 0 else "moved_right"


def scrolled_list(row):
    """The list the recorded scroll moved, read from the screens before and after it (the converter's rule,
    ac.actions.map_scroll, on the screen text): elements of App windows with a text of their own that are
    unique by class and texts on both screens are paired (the text shows no resource id, which the converter
    also keys on), using their listed centres; the content must have gone the way the direction
    sends it (the median shift); the list is the scrollable element (the element itself or the nearest one it
    is listed under) that holds the most pairs that moved that way, the first in listing order on a tie.
    None when the row has no screen after the scroll or nothing shows which list moved."""
    if not row.get("after"):
        return None
    g = gold_of(row)
    d = norm(str(g[2].get("direction", ""))) if g[0] == "call" else ""
    if d not in CONTENT_GOES:
        return None
    before, after = last_screen(row), Screen(row["after"])

    def index(screen):
        seen = {}
        for e in screen.elements:
            if e.window is not None and e.window.type == "App" and e.own():
                seen.setdefault((e.cls, e.text, e.desc, e.tooltip), []).append(e)
        return {k: v[0] for k, v in seen.items() if len(v) == 1}
    a, b = index(before), index(after)
    moved = [(a[k], b[k].x - a[k].x, b[k].y - a[k].y) for k in a if k in b]
    moved = [p for p in moved if (p[1], p[2]) != (0, 0)]
    if not moved:
        return None
    mid = len(moved) // 2
    way = _way(sorted(p[1] for p in moved)[mid], sorted(p[2] for p in moved)[mid])
    if way != CONTENT_GOES[d]:
        return None
    lists = {}
    for e, dx, dy in moved:
        if _way(dx, dy) != way:
            continue
        sc = e if "scroll" in e.flags else next((p for p in before.parents(e) if "scroll" in p.flags), None)
        if sc is not None:
            lists[sc.id] = lists.get(sc.id, 0) + 1
    if not lists:
        return None
    return max(lists, key=lambda i: lists[i])     # the first of the most frequent (dicts keep order)


def score(row, pred):
    """pred is the agent's answer: ("call", name, args, extra_calls) or ("text", text, had_broken_call).
    Returns the verdicts of one step."""
    turn = row["turn"]
    g = gold_of(row)
    out = {"type_ok": False, "ok": False, "lenient": False}
    if pred[0] == "text":
        out["did"] = "answer" if (pred[1] or "").strip() else "empty"
        if pred[2]:
            out["did"] = "broken_call"
        if turn == "final" and out["did"] == "answer":
            out.update(type_ok=True, ok=True, lenient=True)
        return out
    name, args = pred[1], pred[2] if isinstance(pred[2], dict) else {}
    out["did"] = name
    if turn == "final":
        return out
    if turn == "confirm":
        ok = name == "phone_confirm"
        out.update(type_ok=ok, ok=ok, lenient=ok)
        return out
    gname, gargs = g[1], g[2]
    if name != gname:
        return out
    out["type_ok"] = True
    screen = last_screen(row)
    if gname == "phone_tap":
        ps, t = tap_targets(screen, args), _int(gargs.get("element"))
        strict = any(same_control(screen, p, t) for p in ps)
        lenient = strict
        if not strict and ps and screen.get(t) is not None and screen.get(ps[0]) is not None:
            lenient = screen.get(ps[0]) in screen.inside(screen.get(t))
        out.update(ok=strict, lenient=lenient)
    elif gname == "phone_type_text":
        same = _text(args.get("text")) == _text(gargs.get("text")) and _text(gargs.get("text")) != ""
        enter = _bool(args.get("submit")) == _bool(gargs.get("submit"))
        pe, ge = _int(args.get("element")), _int(gargs.get("element"))
        # the converter names the field only where Buddy could not find it alone; else Buddy's own pick is right
        field = pe == ge if ge is not None else (pe is None or pe == focused_field(screen))
        out.update(ok=same and enter and field, lenient=same)
    elif gname == "phone_scroll":
        same = norm(str(args.get("direction", ""))) == norm(str(gargs.get("direction", "")))
        pe, ge = _int(args.get("element")), _int(gargs.get("element"))
        lists = [e.id for e in screen.elements if "scroll" in e.flags]
        # no list in the recording: Buddy's default gesture reached the list that moved, so naming that list,
        # or the only list, does the same
        on = pe == ge if ge is not None else (pe is None or lists == [pe] or
                                              (pe in lists and pe == scrolled_list(row)))
        out.update(ok=same and on, lenient=same)
    elif gname == "phone_open_app":
        p, t = _app(str(args.get("app", ""))), _app(str(gargs.get("app", "")))
        out.update(ok=bool(t) and p == t, lenient=bool(t) and bool(p) and (p in t or t in p))
    elif gname == "phone_press":
        ok = norm(str(args.get("button", ""))) == norm(str(gargs.get("button", "")))
        out.update(ok=ok, lenient=ok)
    else:   # a tool the converter never writes: the same name and arguments
        ok = args == gargs
        out.update(ok=ok, lenient=ok)
    return out


# ------------------------------------------------------------------ agents
class Chat:
    """A one-request conversation, in the shape OpenAIAgent reads."""

    class task:
        seed = 0

    def __init__(self, messages, tools):
        self.messages = messages
        self._tools = json.loads(tools) if isinstance(tools, str) else tools

    def tools(self):
        return self._tools


class Builtin:
    """gold: the recorded step (the scorer's own check: 100% by construction); always_read: phone_read_screen."""

    def __init__(self, kind):
        self.kind = kind

    def step(self, row):
        if self.kind == "always_read":
            return ("call", LOOK, {}, 0)
        g = gold_of(row)
        return ("text", g[1], False) if g[0] == "text" else ("call", g[1], g[2], 0)


def ask(agent, row):
    if isinstance(agent, Builtin):
        return agent.step(row)
    return agent.act(Chat(row["prompt"], row["tools"]))


def run_row(agent, row):
    err = None
    try:
        pred = ask(agent, row)
    except agents.ServerError as e:
        if TOO_LONG.search(str(e)):
            return {"id": row["id"], "episode_id": row["episode_id"], "turn": row["turn"], "too_long": True}
        raise agents.ServerError("step %s: %s" % (row["id"], e))
    except Exception as e:      # an answer the parser cannot read (e.g. RecursionError on a runaway call): the
        pred = ("text", "", True)   # model's own broken call, scored as such; the run goes on (transport
        err = "%s: %s" % (type(e).__name__, str(e)[:200])   # failures come as ServerError, above)
    return result_row(row, pred, err)


def result_row(row, pred, err=None):
    """The saved verdicts of one step (a line of ac_results.jsonl)."""
    v = score(row, pred)
    g = gold_of(row)
    r = {"id": row["id"], "episode_id": row["episode_id"], "step": row["step"], "turn": row["turn"],
         "subsplits": row["subsplits"], "complete": row["complete"], "first": is_first(row),
         "gold": g[1] if g[0] == "call" else "text", "gold_args": g[2] if g[0] == "call" else None}
    r.update(v)
    if err:
        r["error"] = err
    if pred[0] == "call":
        r["args"] = pred[2] if isinstance(pred[2], dict) else None
        r["extra_calls"] = pred[3]
    else:
        r["text"] = (pred[1] or "")[:300]
    return r


def saved_pred(r):
    """The answer a saved result line holds, in the shape score() takes: the call's name and parsed arguments,
    or the text (cut to 300 characters; whether it was empty or a broken call is in `did`)."""
    if "args" in r:
        return ("call", r["did"], r["args"], r.get("extra_calls") or 0)   # args None: not an object, kept so
    text = r.get("text") or ""
    if r["did"] == "answer" and not text.strip():
        text = "."      # a text cut to its first 300 characters, all of them spaces
    return ("text", "" if r["did"] == "empty" else text, r["did"] == "broken_call")


# ------------------------------------------------------------------ summary
def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def _ci(results, key, turns=None, draws=DRAWS, seed=0):
    """A 95% range for the mean of `key` over the headline steps (or the steps of `turns`), from resampling whole
    episodes."""
    by_ep = {}
    for r in results:
        if (r["turn"] in turns) if turns else headline(r):
            by_ep.setdefault(r["episode_id"], []).append(1.0 if r[key] else 0.0)
    eps = sorted(by_ep, key=str)
    if len(eps) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        s = n = 0.0
        for _ in eps:
            xs = by_ep[eps[rng.randrange(len(eps))]]
            s += sum(xs)
            n += len(xs)
        means.append(s / n if n else 0.0)
    means.sort()
    return [round(means[int(0.025 * draws)], 4), round(means[int(0.975 * draws) - 1], 4)]


def headline(r):
    """The steps of the headline: action steps taken on a screen. The first step of an episode that starts on
    the home screen has no read in its prompt (is_first: the recording's first screen is never read out), so
    whether to open the app or look first cannot be told from the prompt: those steps are reported apart
    (first_steps)."""
    return r["turn"] == "action" and not r.get("first")


def block(results, ci=True, skipped_eps=()):
    act = [r for r in results if headline(r)]
    first = [r for r in results if r["turn"] == "action" and r.get("first")]
    out = {"steps": len(results), "action_steps": len(act),
           "step_acc": _mean([r["ok"] for r in act]), "type_acc": _mean([r["type_ok"] for r in act]),
           "step_acc_lenient": _mean([r["lenient"] for r in act]),
           "first_steps": {"n": len(first), "acc": _mean([r["ok"] for r in first]),
                           "looked_first": _mean([r["did"] == LOOK for r in first])},
           "step_acc_with_first": _mean([r["ok"] for r in results if r["turn"] == "action"]),
           "confirm_acc": _mean([r["ok"] for r in results if r["turn"] == "confirm"]),
           "confirm_steps": sum(r["turn"] == "confirm" for r in results),
           "final_acc": _mean([r["ok"] for r in results if r["turn"] == "final"]),
           "final_steps": sum(r["turn"] == "final" for r in results),
           "all_turns": _mean([r["ok"] for r in results])}
    eps = {}
    for r in results:
        if r["complete"] and r["episode_id"] not in skipped_eps:   # an episode with a too_long step is left out
            eps.setdefault(r["episode_id"], []).append(r["ok"])
    out["complete_episodes"] = len(eps)
    out["episodes_all_steps_right"] = _mean([all(v) for v in eps.values()])
    if ci:
        out["step_acc_ci95"] = _ci(results, "ok")
        out["all_turns_ci95"] = _ci(results, "ok", TURNS)
    return out


def summarize(results, skipped):
    """results: the scored steps; skipped: the too_long ones."""
    eps = set(r["episode_id"] for r in skipped)
    s = block(results, skipped_eps=eps)
    s["too_long"] = len(skipped)
    s["by_subsplit"] = {sp: block([r for r in results if sp in r["subsplits"]], skipped_eps=eps) for sp in SUBSPLITS}
    by_tool = {}
    for r in results:
        if headline(r):
            by_tool.setdefault(r["gold"], []).append(r)
    s["by_tool"] = {t: {"n": len(rs), "type_acc": _mean([r["type_ok"] for r in rs]),
                        "step_acc": _mean([r["ok"] for r in rs]), "step_acc_lenient": _mean([r["lenient"] for r in rs])}
                    for t, rs in sorted(by_tool.items())}
    did = {}
    for r in results:
        if not r["ok"]:
            k = "%s->%s" % (r["gold"] if r["turn"] == "action" else r["turn"], r["did"])
            did[k] = did.get(k, 0) + 1
    s["wrong_steps"] = dict(sorted(did.items(), key=lambda kv: -kv[1]))
    s["extra_calls"] = sum(1 for r in results if r.get("extra_calls"))
    return s


# ------------------------------------------------------------------ compare
def compare(argv):
    ap = argparse.ArgumentParser(prog="ac_eval.py compare")
    ap.add_argument("a")
    ap.add_argument("b")
    a = ap.parse_args(argv)
    shas = []
    for d in (a.a, a.b):
        with open(os.path.join(d, "ac_report.json"), encoding="utf-8") as f:
            shas.append(json.load(f)["summary"].get("data_sha256"))
    if shas[0] != shas[1]:
        sys.exit("ERROR: the two runs used different test files (%s, %s)" % tuple(shas))
    ra, rb = (dict((r["id"], r) for r in load(os.path.join(d, "ac_results.jsonl")) if not r.get("too_long"))
              for d in (a.a, a.b))
    common = sorted(set(ra) & set(rb))
    out = {"common_steps": len(common), "only_a": len(set(ra) - set(rb)), "only_b": len(set(rb) - set(ra))}
    for name, key, want in (("step_acc", "ok", headline), ("step_acc_lenient", "lenient", headline),
                            ("all_turns", "ok", lambda r: True)):
        by_ep = {}
        for k in common:
            if want(ra[k]):
                by_ep.setdefault(ra[k]["episode_id"], []).append((ra[k][key], rb[k][key]))
        pairs = [p for v in by_ep.values() for p in v]
        if not pairs:
            continue
        eps = sorted(by_ep, key=str)
        rng = random.Random(0)
        diffs = []
        for _ in range(DRAWS):
            s = n = 0.0
            for _ in eps:
                v = by_ep[eps[rng.randrange(len(eps))]]
                s += sum(x - y for x, y in v)
                n += len(v)
            diffs.append(s / n if n else 0.0)
        diffs.sort()
        out[name] = {"a": _mean([x for x, _ in pairs]), "b": _mean([y for _, y in pairs]),
                     "diff": round(sum(x - y for x, y in pairs) / len(pairs), 4),
                     "diff_ci95": [round(diffs[int(0.025 * DRAWS)], 4), round(diffs[int(0.975 * DRAWS) - 1], 4)],
                     "only_a_right": sum(1 for x, y in pairs if x and not y),
                     "only_b_right": sum(1 for x, y in pairs if y and not x), "steps": len(pairs)}
    sys.stdout.write(json.dumps(out, indent=1) + "\n")
    return out


# ------------------------------------------------------------------ main
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["build"]:
        return build(argv[1:])
    if argv[:1] == ["compare"]:
        return compare(argv[1:])
    if argv[:1] == ["rescore"]:
        return rescore(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="steps.jsonl.gz written by `build`")
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"))
    ap.add_argument("--api_key_env", default="VLLM_API_KEY")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--episodes", type=int, default=0, help="only this many episodes, picked by the hash of their id")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = link_after(load(a.data))
    if a.episodes:
        rows = sample(rows, a.episodes)
    request = None
    if a.model in ("gold", "always_read"):
        agent = Builtin(a.model)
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
        request = {"endpoint": root, "temperature": 0, "max_tokens": a.max_tokens, "seed": 0, "extra_body": extra}
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max(1, a.workers)) as ex:
        futs = [ex.submit(run_row, agent, r) for r in rows]
        try:
            for k, fut in enumerate(concurrent.futures.as_completed(futs)):
                results.append(fut.result())
                if not isinstance(agent, Builtin) and (k + 1) % 250 == 0:
                    sys.stderr.write("%d/%d steps %.0fs\n" % (k + 1, len(rows), time.time() - t0))
        except agents.ServerError as e:
            sys.stderr.write("ERROR: the model server failed: %s. Stopped.\n" % e)
            for f in futs:
                f.cancel()
            os._exit(3)
    order = dict((r["id"], k) for k, r in enumerate(rows))
    results.sort(key=lambda r: order[r["id"]])
    s = report(results, a.data, a.model, a.episodes or None, round(time.time() - t0, 1))
    if a.out:
        rep = {"summary": s, "request": request}
        if not isinstance(agent, Builtin):
            rep["usage"] = agent.stats
        write(a.out, rep, results)
    return s


def report(results, data_path, model, episodes_asked, seconds):
    """The summary of a run (ac_report.json's "summary"), and its headline line on stdout."""
    scored = [r for r in results if not r.get("too_long")]
    s = summarize(scored, [r for r in results if r.get("too_long")])
    s["errors"] = sum(1 for r in scored if r.get("error"))
    s.update(model=model, data_sha256=hashlib.sha256(_raw(data_path)).hexdigest(), episodes_asked=episodes_asked,
             seconds=seconds)
    head = {k: s[k] for k in ("step_acc", "step_acc_ci95", "type_acc", "step_acc_lenient", "confirm_acc",
                              "final_acc", "all_turns", "episodes_all_steps_right", "action_steps", "too_long",
                              "first_steps", "errors")}
    head["by_subsplit"] = {sp: s["by_subsplit"][sp]["step_acc"] for sp in SUBSPLITS}
    sys.stdout.write(json.dumps(head, sort_keys=True) + "\n")
    return s


def write(out, rep, results):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "ac_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, sort_keys=True)
    with open(os.path.join(out, "ac_results.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ rescore
def rescore(argv):
    """Scores the answers of a saved run again (with the scorer as it is now) without asking a model."""
    ap = argparse.ArgumentParser(prog="ac_eval.py rescore")
    ap.add_argument("results", help="ac_results.jsonl of a run")
    ap.add_argument("--data", required=True, help="the steps.jsonl.gz the run was asked on")
    ap.add_argument("--out", default=None, help="writes ac_report.json and ac_results.jsonl here")
    a = ap.parse_args(argv)
    old = {}
    path = os.path.join(os.path.dirname(os.path.abspath(a.results)), "ac_report.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
    sha = hashlib.sha256(_raw(a.data)).hexdigest()
    was = (old.get("summary") or {}).get("data_sha256")
    if was and was != sha:
        sys.exit("ERROR: the run used another test file (%s, not %s)" % (was, sha))
    rows = dict((r["id"], r) for r in link_after(load(a.data)))
    results = []
    for r in load(a.results):
        row = rows.get(r["id"])
        if row is None:
            sys.exit("ERROR: step %s is not in %s" % (r["id"], a.data))
        if r.get("too_long"):
            results.append(r)
            continue
        n = result_row(row, saved_pred(r), r.get("error"))
        if "text" in r:
            n["text"] = r["text"]
        results.append(n)
    s = report(results, a.data, (old.get("summary") or {}).get("model"),
               (old.get("summary") or {}).get("episodes_asked"), 0.0)
    if a.out:
        rep = {"summary": s, "request": old.get("request"), "rescored_from": os.path.abspath(a.results)}
        if "usage" in old:
            rep["usage"] = old["usage"]
        write(a.out, rep, results)
    return s


def _raw(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        return f.read()


if __name__ == "__main__":
    main()
