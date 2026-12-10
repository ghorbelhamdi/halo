"""A targeted judge for the taps of the converted AndroidControl episodes.

Not every tap is judged. ``select(row, log)`` takes the kept taps the converter itself is least sure of:

* ``no_shared_word``: the tapped element's texts share no content word with the step instruction (the
  converter's own measure, ``named`` in the needs_reason mark: lower case, stop words dropped);
* the weaker mapping cases ``listed_smallest``, ``clickable_named``, ``inner_label``, ``clickable_on_top``
  (the rule of the step in ``log.jsonl``);
* ``note``: the tap result carries Buddy's "not the element you aimed at" note.

For each a model is asked whether the tapped element is the one the instruction means on that screen:
``match``, ``mismatch`` or ``unclear``. A missing or unparsable answer is ``unclear``.

``control(candidates)`` builds the set the judge is measured on before it is used: taps where label and
instruction clearly agree (expected ``match``) and taps re-pointed on purpose to another labelled element
of the same screen (expected ``mismatch``). Control prompts and real prompts are built by the same function.

No model text reaches the training data from here: a verdict only cuts episodes.
"""
import hashlib
import json
import re

from . import screentext as S
from .actions import words

WEAK = ("listed_smallest", "clickable_named", "inner_label", "clickable_on_top")
NOTE = "not the element you aimed at"
VERDICTS = ("match", "mismatch", "unclear")
MAX_TOKENS = 3000           # the models reason before answering: 400 cut answers off
SCREEN_CAP = 12000          # characters of screen text in a prompt (p99 of a read is 6,819)

SYSTEM = """You audit recorded phone-use steps from a public dataset before they are used as training data.
Each step has: the task GOAL, the step INSTRUCTION an annotator wrote, the previous actions, the SCREEN before the action as a list of UI elements ([id] Class "text" desc="..." @x,y {flags}; an element listed indented under another is inside it), and the recorded ACTION: a tap on one listed element.
Judge ONLY whether the tapped element is the one the instruction means on this screen. Answer with one JSON object and nothing else:
{"verdict": "match" | "mismatch" | "unclear", "reason": "<at most 20 words>"}
- match: the element the tap lands on is the one the instruction means. Its own text or description, a text inside it, or its kind and place can show that ("the cross icon" for a button described "Clear", "the first result" for the first row of a list).
- mismatch: the tap lands on a different thing than the instruction names (another button, another row, another field), or the instruction describes a different kind of step than a tap on this element.
- unclear: the element has no text or description (and no labelled element inside it) or is a large container, so the text alone cannot show it is the right one.
Be strict and literal."""


def _key(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def taps(row, log_steps):
    """The kept taps of an episode row with what the converter knows of each.
    log_steps: {recorded step: its entry in log.jsonl}."""
    marks = {m["message"]: m for m in row["needs"] if m["mark"] == "needs_reason"}
    out = []
    previous = []
    for t in S.turns(row):
        if t["kind"] != "action":
            continue
        view = S.action_view(t)
        if t["name"] == "phone_tap" and "element" in t["args"]:
            m = marks.get(t["at"], {})
            entry = log_steps.get(t["step"]) or {}
            out.append({
                "id": "%s:%s" % (row["episode_id"], t["step"]), "episode_id": row["episode_id"], "step": t["step"],
                "goal": row["goal"], "instruction": m.get("instruction") or "", "previous": previous[-4:],
                "element": t["args"]["element"], "screen": t["screen"] or "", "label": m.get("label"),
                "named": m.get("named"), "identified_by": m.get("identified_by"), "rule": entry.get("rule"),
                "note": NOTE in (t["result"] or ""), "nothing_changed": view.get("nothing_changed", False)})
        previous = previous + [S.action_short(view)]
    return out


def why(tap):
    """The reasons a tap is sent to the judge; empty when it is not."""
    out = []
    if tap["named"] is False:
        out.append("no_shared_word")
    if tap["rule"] in WEAK:
        out.append(tap["rule"])
    if tap["note"]:
        out.append("note")
    return out


def item(tap, reasons):
    """The judge's input for one tap (what is copied to the machine that makes the calls)."""
    return {"kind": "judge", "id": tap["id"], "episode_id": tap["episode_id"], "step": tap["step"],
            "goal": tap["goal"], "instruction": tap["instruction"], "previous": tap["previous"],
            "element": tap["element"], "screen": tap["screen"], "why": reasons}


# ------------------------------------------------------------------ the control set

def clear_tap(tap):
    """Label and instruction clearly agree: the converter's strongest case (the element itself is the
    smallest clickable one under the point and carries its own text), every content word of that text is in
    the instruction, and no unrelated element of the screen reads the same."""
    if why(tap) or tap["rule"] != "clickable_smallest" or tap["identified_by"] != "own" or tap["nothing_changed"]:
        return False
    sc = S.Screen(tap["screen"])
    e = sc.get(tap["element"])
    if e is None or not e.own():
        return False
    lw = words(e.own()[0])
    if not lw or not lw <= words(tap["instruction"]) or len(e.own()[0]) > 60:
        return False
    related = set(o.id for o in sc.inside(e)) | set(o.id for o in sc.parents(e)) | {e.id}
    mine = S.norm(e.own()[0])
    for o in sc.elements:
        if o.id not in related and any(S.norm(s) == mine for s in o.own()):
            return False
    return True


def other_element(tap):
    """A different labelled element of the same screen to point a clear tap at: in an App window, not
    inside the true element nor around it, not covered, with a text of its own that shares no content word
    with the instruction or with the true element's texts. Clickable ones first; the choice among them is
    by hash, so it is the same on every run. None when the screen has no such element."""
    sc = S.Screen(tap["screen"])
    e = sc.get(tap["element"])
    if e is None:
        return None
    related = set(o.id for o in sc.inside(e)) | set(o.id for o in sc.parents(e)) | {e.id}
    iw = words(tap["instruction"])
    ew = words(" ".join(sc.texts(e, 12)))
    picks = []
    for o in sc.elements:
        if o.id in related or o.window is None or o.window.type != "App" or "covered" in o.tail:
            continue
        if not o.own():
            continue
        ow = words(" ".join(sc.texts(o, 12)))
        if not words(o.own()[0]) or ow & iw or ow & ew:
            continue
        # a container around the true element would hold its words; a row holding other controls is no button
        picks.append((0 if "click" in o.flags else 1, _key("%s>%d" % (tap["id"], o.id)), o.id))
    if not picks:
        return None
    return min(picks)[2]


def control(candidates, n=150):
    """n control taps expected to match and n re-pointed ones expected to mismatch, from clear taps.
    The taps of the two halves are different taps; which tap goes where is by hash."""
    pos, neg = [], []
    for tap in sorted(candidates, key=lambda t: _key("control:" + t["id"])):
        if len(pos) >= n and len(neg) >= n:
            break
        want_neg = len(neg) < n and (len(neg) <= len(pos) or len(pos) >= n)
        if want_neg:
            o = other_element(tap)
            if o is not None:
                it = item(tap, ["control"])
                it.update(id="ctl-:" + tap["id"], element=o, true_element=tap["element"], expect="mismatch")
                neg.append(it)
                continue
        if len(pos) < n:
            it = item(tap, ["control"])
            it.update(id="ctl+:" + tap["id"], expect="match")
            pos.append(it)
    return pos + neg


# ------------------------------------------------------------------ the prompt and the answer

def trim_screen(text, eid, cap=SCREEN_CAP):
    """The screen text, cut to `cap` characters in whole lines if it is longer; the tapped element's line
    and the lines around it are always kept."""
    if len(text) <= cap:
        return text
    lines = text.split("\n")
    at = None
    tag = "[%d] " % eid
    for i, l in enumerate(lines):
        if l.lstrip().startswith(tag):
            at = i
            break
    head, used = [], 0
    for i, l in enumerate(lines):
        if used + len(l) + 1 > cap * 0.6:
            break
        head.append(i)
        used += len(l) + 1
    keep = set(head)
    if at is not None and at not in keep:
        lo = hi = at
        size = len(lines[at]) + 1
        while size < cap * 0.4 and (lo > 0 or hi < len(lines) - 1):
            if lo > 0:
                lo -= 1
                size += len(lines[lo]) + 1
            if hi < len(lines) - 1:
                hi += 1
                size += len(lines[hi]) + 1
        keep |= set(range(lo, hi + 1))
    else:
        i = len(head)
        while i < len(lines) and used + len(lines[i]) + 1 <= cap:
            keep.add(i)
            used += len(lines[i]) + 1
            i += 1
    out, last = [], -1
    for i in sorted(keep):
        if i != last + 1:
            out.append("(... lines left out ...)")
        out.append(lines[i])
        last = i
    if last != len(lines) - 1:
        out.append("(... lines left out ...)")
    return "\n".join(out)


def messages(it):
    sc = S.Screen(it["screen"])
    e = sc.get(it["element"])
    if e is None:
        landed = "tap on element [%d] (not in the listing)" % it["element"]
    else:
        landed = "tap on element [%d]:\n%s" % (e.id, e.line)
        kids = sc.inside(e)[:8]
        if kids:
            landed += "\nlisted inside it:\n" + "\n".join("  " + k.line for k in kids)
    user = "GOAL: %s\nINSTRUCTION: %s\nPREVIOUS ACTIONS: %s\nACTION: %s\n\nSCREEN:\n%s" % (
        it["goal"], it["instruction"], " > ".join(it["previous"]) or "(none)", landed,
        trim_screen(it["screen"], it["element"]))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse(text):
    """(verdict, reason) from a model's answer; a missing or unparsable answer is unclear."""
    if not text:
        return "unclear", "no answer"
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    a, b = t.find("{"), t.rfind("}")
    obj = None
    if a >= 0 and b > a:
        try:
            obj = json.loads(t[a:b + 1])
        except ValueError:
            obj = None
    if not isinstance(obj, dict):
        m = re.search(r'"verdict"\s*:\s*"(\w+)"', t)
        if not m:
            return "unclear", "unparsable answer"
        obj = {"verdict": m.group(1), "reason": ""}
    v = str(obj.get("verdict", "")).strip().lower()
    if v == "target_unclear":
        v = "unclear"
    if v not in VERDICTS:
        return "unclear", "unparsable answer"
    return v, str(obj.get("reason") or "")[:300]


def combine(verdicts):
    """One verdict from several models' verdicts: a match needs every model to say match; any mismatch
    is a mismatch; the rest is unclear."""
    if verdicts and all(v == "match" for v in verdicts):
        return "match"
    if any(v == "mismatch" for v in verdicts):
        return "mismatch"
    return "unclear"
