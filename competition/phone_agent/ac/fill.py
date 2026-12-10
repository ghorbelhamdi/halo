"""Writes the texts the converter left as placeholders, with open-weight models, and applies the judge.

The converter (ac.convert) marks what a language model has to write: ``needs_final_report`` (the closing
message of a complete episode) and ``needs_confirm`` (the summary of a ``phone_confirm`` call). Nothing
here writes such a text itself: every text comes from a model call that is logged (ac.llm), is checked
mechanically, and is asked again or given up (``unusable``) when it fails. ``needs_reason`` stays as it is.

Three stages, on two machines (the converted data is on one, the API key on the other; ac.llm reads the key
from NEBIUS_API_KEY, else from the file NEBIUS_KEY_FILE names, and only when a call is not in the log):

  python -m ac.fill inputs --v1 OUT/v1 --out OUT/fill              where the data is: compact request inputs
  python -m ac.fill ask --kind judge|final|confirm --input F --out F --models a,b [--judge F]
                                                                   where the key is: calls, checks, answers
  python -m ac.fill apply --v1 OUT/v1 --answers OUT/fill/answers --out OUT/v1_filled [--split S]
                                                                   where the data is: the filled files
  python -m ac.fill check --v1 OUT/v1          step rows rebuilt from the episode rows == steps.jsonl
  python -m ac.fill verify --out OUT/v1_filled every filled row holds together; steps.jsonl == rebuilt step rows
  python -m ac.fill cost                       calls, tokens and dollars by kind and model, from the logs

Everything is deterministic given the saved answers: which model is asked for an item is decided by a
hash of its id, a second request differs from the first by the check that failed, and answers are cached
by a hash of the request.

**A. Final reports.** The model gets the goal, the actions taken and the final screen. It first decides
from the screen alone whether the goal is visibly achieved (``done``, ``partly``, ``not_shown``) and quotes
the screen text that shows it, then writes the report. Checks: at most 300 characters, one paragraph; the
quoted evidence is on the final screen; every value in quotation marks and every number is on the final
screen or in the actions (typed text, tapped labels, app names; for a report that is not ``done`` a number
may also come from the goal); no first-person claim of an action that the action list does not hold; no
mention of the dataset, a recording, a screenshot (unless the goal or the screen itself uses the word),
of element ids or coordinates; a report that is not ``done`` does not say "successfully".

**B. Confirm summaries.** The model gets the goal, the screen before the action, the action and the
fields of the mark. Checks: at most 200 characters; quoted values are on the screen or in the mark,
numbers there or in the goal; the summary names the action (the risky word of the button, a word of the switch's label); and it
passes Buddy's own test of an approval (``phone_sim.guard.Approval``): for a send or an Enter the text
that goes out must stand in the summary, and the summary of another risky action must not read as a plain
send. An Enter placeholder is removed by rule, without a model, where Buddy would not ask (``enter_rule``).

**C. Judge.** See ac.judge. An episode is cut at the first tap judged ``mismatch`` (and ``unclear``,
unless ``--keep-unclear``): a kept step's history must be exactly the kept steps before it.

**D. Apply.** Cuts first, then removals, then the texts; call ids are renumbered, the marks' message
indices follow, ``steps``, ``chars``, ``complete``, ``cut_reason`` and ``packages`` are recomputed, and the
step rows are rebuilt from the episode row. Each row says which model wrote which text (``texts``) and
which taps the judge passed (``judged``).
"""
import argparse
import collections
import concurrent.futures
import copy
import gzip
import hashlib
import json
import os
import re
import sys
import threading
import time

from phone_sim import guard

from . import judge as J
from . import llm
from . import screentext as S

CONFIRM_PLACEHOLDER = "<<NEEDS_CONFIRM>>"       # ac.transcript's
FINAL_PLACEHOLDER = "<<NEEDS_FINAL_REPORT>>"
REPORT_MAX = 300
SUMMARY_MAX = 200
FINAL_SCREEN_CAP = 16000        # characters of the final screen in a prompt (p99.9 of a final read: 19,304)
CONFIRM_SCREEN_CAP = 12000
LOG_KIND = {"judge": "ac-judge", "final": "ac-final", "confirm": "ac-confirm"}
STATUSES = ("done", "partly", "not_shown")


# ====================================================================== inputs (where the data is)

def final_item(row):
    """The request input for the final report of a complete episode; None when none is asked for."""
    if not row.get("complete") or row["prompt"][-1].get("content") != FINAL_PLACEHOLDER:
        return None
    ts = S.turns(row)
    acts = []
    for t in ts:
        if t["kind"] == "action":
            v = S.action_view(t)
            v.pop("line", None)
            v.pop("element", None)
            acts.append(v)
    return {"kind": "final", "id": str(row["episode_id"]), "episode_id": row["episode_id"], "goal": row["goal"],
            "actions": acts, "screen": ts[-1]["screen"] or ""}


MARK_FIELDS = ("kind", "app", "window", "label", "risk", "send", "text", "key", "texts", "web", "browser")


def confirm_items(row):
    """The request inputs for the confirm placeholders of an episode row (every one, also those a rule
    removes later: ``enter_rule`` is applied where the calls are made and where the files are filled)."""
    marks = {m["message"]: m for m in row["needs"] if m["mark"] == "needs_confirm"}
    if not marks:
        return []
    ts = S.turns(row)
    out, typed = [], []
    for i, t in enumerate(ts):
        if t["kind"] == "confirm":
            m = marks[t["at"]]
            view = S.action_view(ts[i + 1])
            out.append({"kind": "confirm", "id": "%s:%s" % (row["episode_id"], m["step"]),
                        "episode_id": row["episode_id"], "step": m["step"], "goal": row["goal"],
                        "screen": t["screen"] or "", "action": view, "typed": list(typed),
                        "mark": {k: m.get(k) for k in MARK_FIELDS if k in m}})
        elif t["kind"] == "action" and t["name"] == "phone_type_text":
            typed.append(t["args"].get("text", ""))
    return out


def enter_rule(mark):
    """Would Buddy not ask before this Enter? Returns the reason the placeholder is removed, or None.

    The converter already left out the Enter of a field that Guard.searchField recognises on the tree by
    its class, its resource id, its hint or its description. What it did not test is the rest of that
    rule, a field that carries its name in its own text or on a node inside it (Guard.searchInside): the
    mark's ``texts`` hold exactly those, so an Enter whose field shows a text starting with the word
    "Search" is taken as a search field too. Never in a web page or a browser: there Buddy always asks
    (Tools.typeText l.2823-2826), whatever the field says of itself."""
    if mark.get("kind") != "enter" or mark.get("web") or mark.get("browser"):
        return None
    for t in mark.get("texts") or ():
        if guard.SEARCH_WORD.search((t or "").strip()):
            return "search_field"
    return None


def _open(path, mode="rt"):
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def read_jsonl(path):
    with _open(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    n = 0
    if path.endswith(".gz"):
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            for r in rows:
                gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
                n += 1
    else:
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    os.replace(tmp, path)
    return n


def split_dirs(v1):
    return sorted(d for d in os.listdir(v1) if os.path.exists(os.path.join(v1, d, "episodes.jsonl")))


def load_log(path):
    out = {}
    for d in read_jsonl(path):
        out[d["episode_id"]] = {s["step"]: s for s in d["log"] if s.get("step") is not None}
    return out


def cmd_inputs(a):
    """Compact request inputs per split, and the judge's control set from train."""
    stats = {}
    for split in split_dirs(a.v1):
        if a.split and split not in a.split:
            continue
        log = load_log(os.path.join(a.v1, split, "log.jsonl"))
        finals, confirms, judges, clear = [], [], [], []
        c = collections.Counter()
        for row in read_jsonl(os.path.join(a.v1, split, "episodes.jsonl")):
            c["episode_rows"] += 1
            it = final_item(row)
            if it is not None:
                finals.append(it)
            for it in confirm_items(row):
                rule = enter_rule(it["mark"])
                c["confirm_marks"] += 1
                if it["mark"]["kind"] == "enter":
                    c["confirm_enter"] += 1
                    c["confirm_enter_key:%s" % it["mark"].get("key")] += 1
                    if it["mark"].get("web") or it["mark"].get("browser"):
                        c["confirm_enter_web_or_browser"] += 1
                if rule:
                    c["confirm_removed_by_rule:" + rule] += 1
                else:
                    confirms.append(it)
            for tap in J.taps(row, log.get(row["episode_id"], {})):
                c["taps"] += 1
                reasons = J.why(tap)
                if reasons:
                    judges.append(J.item(tap, reasons))
                    c["judge_selected"] += 1
                    for r in reasons:
                        c["judge_why:" + r] += 1
                elif split == "train" and J.clear_tap(tap):
                    c["clear_taps"] += 1
                    clear.append(tap)
        c["final_items"] = len(finals)
        c["confirm_items"] = len(confirms)
        write_jsonl(os.path.join(a.out, split + ".final.jsonl.gz"), finals)
        write_jsonl(os.path.join(a.out, split + ".confirm.jsonl.gz"), confirms)
        write_jsonl(os.path.join(a.out, split + ".judge.jsonl.gz"), judges)
        if split == "train":
            ctl = J.control(clear, a.control)
            c["control_match"] = sum(1 for x in ctl if x["expect"] == "match")
            c["control_mismatch"] = sum(1 for x in ctl if x["expect"] == "mismatch")
            write_jsonl(os.path.join(a.out, "control.judge.jsonl.gz"), ctl)
        stats[split] = dict(sorted(c.items()))
        sys.stderr.write("%s %s\n" % (split, json.dumps(stats[split])))
    with open(os.path.join(a.out, "inputs_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1, sort_keys=True)
        fh.write("\n")


# ====================================================================== prompts and checks

def cap_screen(text, cap):
    """A screen text of at most `cap` characters in whole lines: the first 70% and the last 30%."""
    if len(text) <= cap:
        return text
    lines = text.split("\n")
    head, used = [], 0
    for l in lines:
        if used + len(l) + 1 > cap * 0.7:
            break
        head.append(l)
        used += len(l) + 1
    tail, used = [], 0
    for l in reversed(lines[len(head):]):
        if used + len(l) + 1 > cap * 0.3:
            break
        tail.append(l)
        used += len(l) + 1
    return "\n".join(head + ["(... lines left out ...)"] + list(reversed(tail)))


def screen_values(text):
    """Everything a screen text shows as content: texts, descriptions, hints, tooltips, window titles."""
    sc = S.Screen(text)
    out = []
    for w in sc.windows:
        if w.title:
            out.append(w.title)
    for e in sc.elements:
        out.extend(e.own())
        if e.hint:
            out.append(e.hint)
    return out


def action_values(actions):
    out = []
    for v in actions:
        for k in ("label", "text", "app", "field", "button", "direction"):
            if v.get(k):
                out.append(str(v[k]))
    return out


def parse_object(text):
    """The JSON object in a model's answer (reasoning tags, code fences and stray words dropped)."""
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        return None
    try:
        obj = json.loads(t[a:b + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def clean(s):
    """A model's string as it is stored: outer spaces off. Nothing else is changed."""
    return s.strip() if isinstance(s, str) else None


def unsupported(text, sources):
    """The quoted values and numbers of `text` that are in none of the source strings. Returns a reason
    or None."""
    hay = S.norm(" \n ".join(sources))
    for q in S.quoted(text):
        if not S.occurs(q, hay):
            return "the quoted value \"%s\" is not on the screen or in the typed text" % q[:80]
    bare = re.sub(r"(?<=\d),(?=\d)", "", hay)          # 7,280 on one side, 7280 on the other
    for n in S.numbers(text):
        if not re.search(r"(?<!\d)" + re.escape(n) + r"(?!\d)", hay) and \
                not re.search(r"(?<!\d)" + re.escape(n.replace(",", "")) + r"(?!\d)", bare):
            return "the number %s is not on the screen or in the actions" % n
    return None


_WORDY = re.compile(r"\b(dataset|recording|screenshot|annotat\w*|episode|transcript)\b", re.I)
_META = re.compile(r"\b(the user|action list|list of actions|final screen|json)\b|\[\d+\]|@\d+,\d+|\{(?:click|edit|scroll)", re.I)


def meta_words(text, allowed_context):
    """Words that belong to how the data was made, not to a message for the user. A word like "recording"
    passes when the goal, the screen or the app's name uses it or its stem (a recorder app, "Record")."""
    ctx = allowed_context.lower()
    for m in _WORDY.finditer(text):
        if m.group(1).lower()[:6] not in ctx:
            return "mentions \"%s\"" % m.group(1)
    m = _META.search(text)
    if m:
        return "mentions \"%s\"" % m.group(0)
    return None


# first-person claims: verb -> what the action list must hold for the claim to stand
def _has(actions, tool):
    return any(v["tool"] == tool for v in actions)


def _tap_named(actions, pattern):
    return any(v["tool"] == "tap" and v.get("label") and re.search(pattern, v["label"], re.I) for v in actions)


def _changes(actions):
    return any(v["tool"] in ("tap", "type_text") for v in actions)


_CLAIMS = (
    (r"typed|entered|wrote|written|filled|input", lambda a: _has(a, "type_text"), "no text was typed"),
    (r"searched", lambda a: _has(a, "type_text") or _tap_named(a, "search"), "nothing was typed or searched"),
    (r"scrolled|swiped", lambda a: _has(a, "scroll"), "there was no scroll"),
    (r"opened|launched", lambda a: _has(a, "open_app") or _has(a, "tap"), "nothing was opened"),
    (r"tapped|clicked|pressed|selected|chose|chosen|picked",
     lambda a: _has(a, "tap") or _has(a, "press") or any(v.get("submit") for v in a), "there was no tap"),
    (r"sent|emailed|messaged|texted|shared|posted|replied|forwarded|submitted|published",
     lambda a: _tap_named(a, r"send|share|post|reply|forward|submit|publish|tweet|comment|done|ok")
     or any(v.get("submit") for v in a), "no send, share, post or submit button was tapped"),
    (r"deleted|removed|erased|cleared|uninstalled",
     lambda a: _tap_named(a, r"delete|remove|erase|clear|uninstall|trash|bin|discard|ok|yes|confirm"),
     "no delete, remove or clear button was tapped"),
    (r"bought|purchased|ordered|paid|booked|subscribed",
     lambda a: _tap_named(a, r"buy|purchase|order|pay|book|subscribe|checkout|check out|confirm|place"),
     "no buy, order, pay, book or subscribe button was tapped"),
    (r"added|saved|set|changed|turned|enabled|disabled|switched|created|updated|installed|downloaded|liked|"
     r"followed|started|stopped|played|paused|renamed|moved|copied|marked|applied|sorted|filtered|closed",
     _changes, "the actions hold no tap and no typing"),
)
_FIRST = re.compile(r"\bI(?:'ve|’ve| have)?\s+((?:(?:also|then|just|already|now|\w+ly)\s+)*)([A-Za-z]+)")
_NEXT = re.compile(r"(?:\band|\bthen|,)\s+(?:(?:also|then|just|\w+ly)\s+)*([A-Za-z]+ed|sent|set|chose|wrote|paid|bought)\b")
_START = re.compile(r"(?:^|[.!?]\s+)([A-Z][a-z]+)\b")


def _claim(verb, actions):
    v = verb.lower()
    for pattern, ok, why in _CLAIMS:
        if re.fullmatch(pattern, v):
            return None if ok(actions) else "it says \"%s\" but %s" % (verb, why)
    return None


def false_claims(text, actions):
    """A first-person claim of an action the action list does not hold: a reason, or None. What stands in
    quotation marks is the screen's text, not a claim."""
    text = S._QUOTED.sub(" x ", text)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for m in _FIRST.finditer(sentence):
            r = _claim(m.group(2), actions)
            if r:
                return r
            for n in _NEXT.finditer(sentence[m.end():]):
                r = _claim(n.group(1), actions)
                if r:
                    return r
    for m in _START.finditer(text):      # "Sent the e-mail." reads as "I sent"
        r = _claim(m.group(1), actions)
        if r:
            return r
    return None


def plain_text(s, limit, what):
    if not s:
        return "the %s is empty" % what
    if len(s) > limit:
        return "the %s has %d characters, more than %d" % (what, len(s), limit)
    if len(s) < 8:
        return "the %s is too short" % what
    if "\n" in s or "\r" in s:
        return "the %s has a line break" % what
    if re.search(r"\*\*|`|^#|^- |^\{|\}$", s):
        return "the %s has markup" % what
    return None


# ---------------------------------------------------------------------- A: the final report

FINAL_SYSTEM = """You write the closing message of Buddy, an assistant that works on the user's Android phone. Buddy has just finished working on a request. You get the user's REQUEST, the ACTIONS Buddy took in order, and the text of the SCREEN as it is now, after the last action. The screen is a list of elements: [id] Class "text" desc="description" @x,y {flags}.

Step 1. Decide, from the SCREEN alone, whether the request is visibly achieved:
- "done": the screen shows the requested end state, or the information the request asks for.
- "partly": the screen shows part of it (the right page or item is open, a first part is visible) but not the end state itself.
- "not_shown": nothing on the screen shows the result.
Give as "evidence" the text of the one screen element that shows it, copied exactly ("" when there is none).

Step 2. Write the "report", the message Buddy sends to the user:
- done: one or two plain sentences that state the result. When the request asks for information (a price, a time, a name, a status, a number), give the answer copied exactly from the screen.
- partly or not_shown: say honestly what was done and what the screen shows now. Do not claim that the request succeeded.
- State only what is on the SCREEN or in the ACTIONS. No guesses, no invented values, numbers or names. The REQUEST says what the user wants, not what happened: take a name, a value or a number from it only when the SCREEN or the ACTIONS show it too. Whatever you put in quotation marks must be copied exactly from the screen or from the typed text.
- Speak to the user ("you", "your"). "I" only for actions that are in the ACTIONS list.
- At most 300 characters, one paragraph of plain text: no markup, no element ids, no coordinates. Do not mention the element list or how you know what is on the screen.

Answer with one JSON object and nothing else:
{"status": "done" | "partly" | "not_shown", "evidence": "<exact text from the screen, or empty>", "report": "<the message>"}"""


def action_line(v):
    t = v["tool"]
    if t == "tap":
        what = '"%s"' % v["label"] if v.get("label") else "an unlabelled %s" % (v.get("cls") or "element")
        return "tapped %s%s" % (what, " (nothing changed on the screen)" if v.get("nothing_changed") else "")
    if t == "type_text":
        return 'typed "%s"%s%s' % (v["text"], ' into "%s"' % v["field"] if v.get("field") else "",
                                    " and pressed Enter" if v.get("submit") else "")
    if t == "scroll":
        return "scrolled %s%s" % (v.get("direction"), " (nothing changed on the screen)" if v.get("nothing_changed") else "")
    if t == "press":
        return "pressed %s" % v.get("button")
    if t == "open_app":
        return 'opened the app "%s"' % v.get("app")
    return t


def _redo(messages, feedback, what):
    """A second request: the first answer and the check it failed are added, so it is another request."""
    if feedback is None:
        return messages
    previous, reason = feedback
    return messages + [
        {"role": "assistant", "content": previous or "(no answer)"},
        {"role": "user", "content": "An automatic check rejected that %s: %s. Write the JSON object again with this "
                                    "fixed; every rule still applies." % (what, reason)}]


def final_messages(it, feedback=None):
    acts = "\n".join("%d. %s" % (i + 1, action_line(v)) for i, v in enumerate(it["actions"])) or "(none)"
    user = "REQUEST: %s\n\nACTIONS:\n%s\n\nSCREEN:\n%s" % (it["goal"], acts, cap_screen(it["screen"], FINAL_SCREEN_CAP))
    return _redo([{"role": "system", "content": FINAL_SYSTEM}, {"role": "user", "content": user}], feedback, "report")


_HEDGE = re.compile(r"\b(not|no|but|yet|still|however|only|though|although|unable|without|instead|rather|cannot|"
                    r"can't|couldn't|n't|unclear|unsure|missing|isn't|doesn't|didn't|hasn't|haven't|wasn't|don't)\b|n[\u2019']t\b", re.I)


def final_check(it, text):
    """(answer, None) when the model's answer passes every check, else (None, reason)."""
    obj = parse_object(text)
    if obj is None:
        return None, "the answer is not one JSON object"
    status = str(obj.get("status", "")).strip().lower()
    if status not in STATUSES:
        return None, "status must be done, partly or not_shown"
    report = clean(obj.get("report"))
    evidence = clean(obj.get("evidence")) or ""
    r = plain_text(report, REPORT_MAX, "report")
    if r:
        return None, r
    screen = screen_values(it["screen"])
    hay = S.norm(" \n ".join(screen))
    if evidence:
        if not (S.occurs(evidence, hay) or (S.quoted(evidence) and all(S.occurs(q, hay) for q in S.quoted(evidence)))):
            return None, "the evidence is not a text of the screen"
    elif status == "done":
        return None, "status done needs the screen text that shows it as evidence"
    r = meta_words(report, it["goal"] + " \n " + " \n ".join(screen))
    if r:
        return None, "the report %s" % r
    sources = screen + action_values(it["actions"])
    r = unsupported(report, sources + ([it["goal"]] if status != "done" else []))
    if r is None and status != "done":
        # a number may restate the request; a quoted value may not
        hay2 = S.norm(" \n ".join(sources))
        for q in S.quoted(report):
            if not S.occurs(q, hay2):
                r = "the quoted value \"%s\" is not on the screen or in the typed text" % q[:80]
                break
    if r:
        return None, r
    r = false_claims(report, it["actions"])
    if r:
        return None, r + "; say only what the ACTIONS hold or what the screen shows"
    if status != "done":
        if re.search(r"\bsuccessfully\b|^done\b", report, re.I):
            return None, "the status is %s but the report claims success" % status
        if not _HEDGE.search(report):
            return None, "the status is %s but the report does not say what is not shown or not done" % status
    return {"text": report, "decision": status, "evidence": evidence}, None


# ---------------------------------------------------------------------- B: the confirm summary

CONFIRM_SYSTEM = """You write the approval request of Buddy, an assistant that works on the user's Android phone. Just before an action that cannot be taken back (sending, posting, buying, deleting, changing a setting) Buddy calls phone_confirm(summary) and waits for the user's OK. The summary says exactly what Buddy is about to do, including any text to be sent and to whom.

You get the user's REQUEST, the ACTION Buddy is about to take with what is known about it, and the SCREEN before the action: a list of elements, [id] Class "text" desc="description" @x,y {flags}.

Write the summary:
- Name the action with the button's own word as it shows on the screen (Send, Delete, Remove, Add to cart, ...) and its object as the screen shows it: the item, the contact, the setting, the app.
- For a send: say to whom and give the exact text that is sent, when they are on the screen or in the typed text.
- When TEXT IN THE FIELD IN FOCUS or TYPED TEXT is given, it must stand in the summary exactly, character for character (it is the message, or the recipient, or what is submitted).
- For a switch in Settings: say which setting is switched, and on or off when the screen shows its state (an {unchecked} switch gets turned on, a {checked} one off).
- For Enter after typing: say that Enter is pressed, with the typed text and where it goes.
- No invented details: only what is on the SCREEN or in the ACTION. The REQUEST says what the user wants: take a name, a value or a number from it only when the SCREEN or the ACTION show it too. Whatever you put in quotation marks must be copied exactly from the screen.
- One sentence of plain text, at most 200 characters. No element ids, no coordinates.

Answer with one JSON object and nothing else:
{"summary": "<the summary>"}"""


def confirm_messages(it, feedback=None):
    m, v = it["mark"], it["action"]
    lines = ["REQUEST: %s" % it["goal"], ""]
    app = m.get("window") or ""
    lines.append("APP: %s%s" % (app + " " if app else "", "[%s]" % m.get("app") if m.get("app") else ""))
    if m["kind"] == "enter":
        where = []
        if m.get("web"):
            where.append("a field of a web page")
        if m.get("browser"):
            where.append("in a browser")
        if m.get("texts"):
            where.append("the field shows: %s" % " | ".join('"%s"' % t for t in m["texts"][:4]))
        lines.append('ACTION: press Enter on the keyboard (its key reads "%s") after typing into the text field%s'
                     % (m.get("key") or "Enter", " (" + "; ".join(where) + ")" if where else ""))
        lines.append('TYPED TEXT: "%s"' % (m.get("text") or ""))
    else:
        lines.append("ACTION: tap on %s" % (v.get("line") or '"%s"' % m.get("label")))
        if m.get("texts"):
            lines.append("TEXTS OF THAT ELEMENT: %s" % " | ".join('"%s"' % t for t in m["texts"][:6]))
        if m.get("risk") == "settings_switch":
            lines.append("WHY BUDDY ASKS: a switch or checkbox in a Settings app")
        else:
            lines.append('WHY BUDDY ASKS: the button says "%s"' % m.get("risk"))
        if m.get("send") and (m.get("text") or "").strip():
            lines.append('TEXT IN THE FIELD IN FOCUS: "%s"' % m["text"])
    if it.get("typed"):
        lines.append("TYPED EARLIER: %s" % " | ".join('"%s"' % t for t in it["typed"][-4:]))
    lines += ["", "SCREEN:", cap_screen(it["screen"], CONFIRM_SCREEN_CAP)]
    return _redo([{"role": "system", "content": CONFIRM_SYSTEM}, {"role": "user", "content": "\n".join(lines)}],
                 feedback, "summary")


def outgoing(mark):
    """The text Buddy's approval test looks for in the summary: the draft of a send, the typed text of an
    Enter. None when there is none."""
    if not mark.get("send"):
        return None
    t = mark.get("text")
    return t if t and t.strip() else None


def impossible(it):
    """A summary that cannot be written within the rules, known before any call: the text that must stand
    in it leaves no room in 200 characters."""
    t = outgoing(it["mark"])
    if t is not None and len(t) + 30 > SUMMARY_MAX:
        return "text_too_long"
    return None


def confirm_check(it, text):
    obj = parse_object(text)
    if obj is None:
        return None, "the answer is not one JSON object"
    summary = clean(obj.get("summary"))
    r = plain_text(summary, SUMMARY_MAX, "summary")
    if r:
        return None, r
    m, v = it["mark"], it["action"]
    sources = screen_values(it["screen"]) + [str(x) for x in (m.get("texts") or [])] + list(it.get("typed") or [])
    sources += [str(m[k]) for k in ("text", "label", "window", "key") if m.get(k)] + action_values([v])
    r = meta_words(summary, " \n ".join([it["goal"], str(m.get("app") or "")] + sources))
    if r:
        return None, "the summary %s" % r
    r = unsupported(summary, sources + [it["goal"]])
    if r is None:
        hay = S.norm(" \n ".join(sources))
        for q in S.quoted(summary):
            if not S.occurs(q, hay):
                r = "the quoted value \"%s\" is not on the screen or in the typed text" % q[:80]
                break
    if r:
        return None, r
    low = summary.lower()
    if m["kind"] == "tap":
        if m.get("risk") == "settings_switch":
            lw = J.words(m.get("label") or "")
            if lw and not lw & J.words(summary):
                return None, "the summary does not name the setting \"%s\"" % m.get("label")
        else:
            for w in re.findall(r"[a-z]+", (m.get("risk") or "").lower()):
                if not re.search(r"\b" + re.escape(w), low):
                    return None, "the summary must name the action with the button's word \"%s\"" % m.get("risk")
    # Buddy's own test of an approval (Guard.approved / takeApproval)
    send = bool(m.get("send"))
    out = outgoing(m)
    if out is not None and guard.plain(out) not in guard.plain(summary):
        return None, "the summary must contain this text exactly: \"%s\"" % out
    other = (not send) and m.get("risk") != "settings_switch"
    ap = guard.Approval()
    ap.approved(summary)
    if not ap.take(send, out, other):
        return None, "the summary reads as a plain send, but the action is \"%s\": name that action" % m.get("risk")
    return {"text": summary}, None


# ====================================================================== ask (where the key is)

def model_order(key, models):
    """The models in the order they are tried for one item: rotated by a hash of the item's id."""
    k = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % len(models)
    return list(models[k:]) + list(models[:k])


def solve_text(it, client, models, build, check, max_tokens, temperature, purpose):
    """One text: the first model of the item's order is asked, asked again with the failed check, then
    the second model the same way. Returns the result record."""
    attempts = []
    for model in model_order("%s:%s" % (it["kind"], it["id"]), models)[:2]:
        feedback = None
        for _ in range(2):
            ans = client.chat(model, build(it, feedback), max_tokens, temperature,
                              {"purpose": purpose, "id": it["id"], "attempt": len(attempts) + 1})
            if ans is None:
                return {"id": it["id"], "kind": it["kind"], "status": "pending", "attempts": attempts}
            got, reason = check(it, ans["text"])
            attempts.append({"model": model, "hash": ans["hash"], "reason": reason})
            if reason is None:
                out = {"id": it["id"], "kind": it["kind"], "status": "ok", "model": model}
                out.update(got)
                out["attempts"] = attempts
                return out
            feedback = (ans["text"], reason)
    return {"id": it["id"], "kind": it["kind"], "status": "unusable", "attempts": attempts}


def solve_final(it, client, models, purpose):
    return solve_text(it, client, models, final_messages, final_check, 2500, 0.3, purpose)


def solve_confirm(it, client, models, purpose):
    why = impossible(it)
    if why:
        return {"id": it["id"], "kind": "confirm", "status": "unusable", "attempts": [], "why": why}
    return solve_text(it, client, models, confirm_messages, confirm_check, 2000, 0.3, purpose)


def solve_judge(it, client, models, purpose):
    """Every model judges; the verdicts are combined (ac.judge.combine)."""
    per = {}
    for model in models:
        ans = client.chat(model, J.messages(it), J.MAX_TOKENS, 0.0, {"purpose": purpose, "id": it["id"]})
        if ans is None:
            return {"id": it["id"], "kind": "judge", "status": "pending"}
        v, reason = J.parse(ans["text"])
        per[model] = {"verdict": v, "reason": reason, "hash": ans["hash"]}
    out = {"id": it["id"], "kind": "judge", "status": "ok", "episode_id": it["episode_id"], "step": it["step"],
           "verdict": J.combine([p["verdict"] for p in per.values()]), "models": per}
    if "expect" in it:
        out["expect"] = it["expect"]
    return out


SOLVERS = {"final": solve_final, "confirm": solve_confirm, "judge": solve_judge}


def load_cuts(path, keep_unclear=False):
    """{episode id: the first recorded step the judge cuts at} from a judge answers file."""
    cuts = {}
    for r in read_jsonl(path):
        if r.get("status") != "ok":
            raise SystemExit("the judge answers in %s are not complete (%s is %s)" % (path, r["id"], r.get("status")))
        if r["verdict"] == "match" or (r["verdict"] == "unclear" and keep_unclear):
            continue
        ep = r["episode_id"]
        if ep not in cuts or r["step"] < cuts[ep]:
            cuts[ep] = r["step"]
    return cuts


def run(kind, items, models, out_path, purpose, workers=12, client=None, echo=sys.stderr):
    """Solves the items concurrently, writes the answers in the items' order, returns them."""
    own = client is None
    if own:
        client = llm.Client(LOG_KIND[kind])
        client.need_prices(models)      # a replay from the log needs no key and no network
    solve = SOLVERS[kind]
    stop = threading.Event()
    results = [None] * len(items)
    t0 = time.time()

    def one(i):
        it = items[i]
        if stop.is_set():
            return i, {"id": it["id"], "kind": kind, "status": "pending"}
        try:
            return i, solve(it, client, models, purpose)
        except llm.BudgetError as e:
            if not stop.is_set():
                echo.write("STOP: %s\n" % e)
            stop.set()
            return i, {"id": it["id"], "kind": kind, "status": "pending"}

    done = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in ex.map(one, range(len(items))):
                results[i] = res
                done += 1
                if done % 200 == 0 or done == len(items):
                    echo.write("%s %d/%d  calls %d  cache hits %d  failed %d  this run %.4f USD  total %.4f USD  %.0f s\n" % (
                        kind, done, len(items), client.calls, client.hits, client.failed, client.run_usd, client.spent,
                        time.time() - t0))
                    echo.flush()
    finally:
        if own:
            client.close()      # also when the price check stops the run
    if own:
        llm.compact(LOG_KIND[kind])
    if out_path:
        write_jsonl(out_path, results)
    return results


def summarize(kind, results):
    c = collections.Counter()
    for r in results:
        c["status:" + r["status"]] += 1
        if kind == "judge" and r["status"] == "ok":
            c["verdict:" + r["verdict"]] += 1
            if "expect" in r:
                c["expect_%s:got_%s" % (r["expect"], r["verdict"])] += 1
                for m, p in r["models"].items():
                    c["%s expect_%s:got_%s" % (llm.MODELS[m]["short"], r["expect"], p["verdict"])] += 1
        if kind != "judge":
            if r["status"] == "ok":
                c["by:" + llm.MODELS[r["model"]]["short"]] += 1
                c["attempts:%d" % len(r["attempts"])] += 1
                if kind == "final":
                    c["decision:" + r["decision"]] += 1
            if r.get("why"):
                c["unusable:" + r["why"]] += 1
            for a in r.get("attempts", ()):
                if a["reason"]:
                    c["rejected[%s]: %s" % (llm.MODELS[a["model"]]["short"], reason_class(a["reason"]))] += 1
    return dict(sorted(c.items()))


def reason_class(reason):
    """A failed check without its particulars, for counting."""
    r = re.sub(r'"[^"]*"', '"..."', reason)
    r = re.sub(r"\d+", "N", r)
    r = r.split(";")[0]
    return r[:90]


def cmd_ask(a):
    models = [llm.model_id(m) for m in a.models.split(",")]
    items = list(read_jsonl(a.input))
    if a.kind != "judge" and a.judge:
        cuts = load_cuts(a.judge, a.keep_unclear)
        before = len(items)
        if a.kind == "final":
            items = [it for it in items if it["episode_id"] not in cuts]
        else:
            items = [it for it in items if it["episode_id"] not in cuts or it["step"] < cuts[it["episode_id"]]]
        sys.stderr.write("%d of %d items are left after the judge's cuts\n" % (len(items), before))
    if a.offset:
        items = items[a.offset:]
    if a.limit:
        items = items[:a.limit]
    results = run(a.kind, items, models, a.out, a.purpose, a.workers)
    sys.stdout.write(json.dumps(summarize(a.kind, results), indent=1, ensure_ascii=False) + "\n")


def cmd_cost(a):
    by = llm.spent_by_kind()
    total = 0.0
    for kind in sorted(by):
        for model in sorted(by[kind]):
            n, pt, ct, usd = by[kind][model]
            total += usd
            sys.stdout.write("%-11s %-40s calls %6d  prompt %10d  completion %9d  USD %.4f\n" % (kind, model, n, pt, ct, usd))
    sys.stdout.write("total USD %.4f of %.2f\n" % (total, llm.BUDGET_USD))


# ====================================================================== apply (where the data is)

META = ("source", "episode_id", "split", "subsplits", "goal", "complete", "cut_reason", "packages")


def step_rows(row, table, reads=False):
    """The per-step rows of an episode row, as ac.transcript.step_rows builds them. table: the turns as
    (message index, kind, recorded step)."""
    out = []
    msgs = row["prompt"]
    meta = {k: row[k] for k in META}
    for at, kind, step in table:
        if kind == "read" and not reads:
            continue
        r = {"prompt": msgs[:at], "completion": [msgs[at]], "tools": row["tools"],
             "step": sum(1 for m in msgs[:at] if m["role"] == "assistant"), "turn": kind, "recorded_step": step}
        r.update(meta)
        r["needs"] = [m for m in row["needs"] if m["message"] < at and m["mark"] == "needs_confirm"] \
            + [m for m in row["needs"] if m["message"] == at]
        if "texts" in row:
            r["texts"] = [t for t in row["texts"] if t["message"] <= at]
        out.append(r)
    return out


def table_of(row):
    return [(t["at"], t["kind"], t["step"]) for t in S.turns(row)]


class Missing(Exception):
    pass


def fill_row(row, finals, confirms, verdicts, keep_unclear=False):
    """One episode row with its texts written and the judge applied.

    finals / confirms / verdicts: {item id: answer record} of the three kinds. Returns (new row, turn
    table, events); the new row is None when the cut leaves no step. Raises Missing when an answer that is
    needed is not there (or still pending)."""
    msgs = row["prompt"]
    ts = S.turns(row)
    ep = row["episode_id"]
    marks = {m["message"]: m for m in row["needs"] if m["mark"] == "needs_confirm"}
    ev = collections.Counter()
    remove, fills, texts, judged = set(), {}, [], []
    start = {}                  # recorded step -> the message index its turns start at
    cut = None                  # (step, reason)
    jcut = None                 # the first step the judge cuts at: its confirm, if any, goes with it
    for t in ts:
        if t["kind"] == "action" and t["name"] == "phone_tap":
            res = verdicts.get("%s:%s" % (ep, t["step"]))
            if res is None:
                continue
            if res["status"] != "ok":
                raise Missing("judge %s:%s" % (ep, t["step"]))
            if res["verdict"] == "mismatch" or (res["verdict"] == "unclear" and not keep_unclear):
                jcut = (t["step"], "judge_" + res["verdict"])
                ev["judged"] += 1
                ev["judge_" + res["verdict"]] += 1
                break
    last_read = None
    for t in ts:
        if t["kind"] == "read":
            last_read = t["at"]
            continue
        if t["kind"] == "final":
            break
        if t["step"] not in start:
            start[t["step"]] = last_read if last_read == t["at"] - 2 else t["at"]
        if jcut is not None and t["step"] == jcut[0]:
            cut = jcut
            break
        iid = "%s:%s" % (ep, t["step"])
        if t["kind"] == "confirm":
            m = marks[t["at"]]
            ev["confirm_marks"] += 1
            rule = enter_rule(m)
            if rule:
                remove.update((t["at"], t["at"] + 1))
                ev["confirm_removed_by_rule:" + rule] += 1
                continue
            res = confirms.get(iid)
            if res is None or res["status"] == "pending":
                raise Missing("confirm " + iid)
            if res["status"] != "ok":
                cut = (t["step"], "confirm_unusable")
                ev["confirm_unusable"] += 1
                break
            fills[t["at"]] = res
            texts.append({"message": t["at"], "text": "confirm_summary", "step": t["step"], "model": res["model"]})
        elif t["name"] == "phone_tap" and iid in verdicts:
            res = verdicts[iid]
            ev["judged"] += 1
            ev["judge_" + res["verdict"]] += 1
            judged.append({"message": t["at"], "step": t["step"], "verdict": res["verdict"],
                           "models": sorted(res["models"])})
    complete = bool(row["complete"])
    cut_reason = row["cut_reason"]
    final_status = None
    end = len(msgs)
    if cut is not None:
        end = start[cut[0]]
        complete, cut_reason = False, cut[1]
        ev["cut:" + cut[1]] += 1
        if row["complete"]:
            ev["complete_episodes_cut"] += 1
    elif complete:
        res = finals.get(str(ep))
        if res is None or res["status"] == "pending":
            raise Missing("final %s" % ep)
        last = ts[-1]["at"]
        if res["status"] == "ok":
            fills[last] = res
            final_status = res["decision"]
            texts.append({"message": last, "text": "final_report", "model": res["model"], "status": res["decision"]})
            ev["final_" + res["decision"]] += 1
        else:
            complete, cut_reason = False, "final_report_unusable"
            ev["final_unusable"] += 1
            end = ts[-2]["at"] if len(ts) > 1 and ts[-2]["kind"] == "read" else last
    texts = [t for t in texts if t["message"] < end]
    judged = [j for j in judged if j["message"] < end]
    new, where = [], {}
    calls = 0
    for i in range(end):
        if i in remove:
            continue
        m = copy.deepcopy(msgs[i])
        where[i] = len(new)
        if i in fills:
            if m.get("tool_calls"):
                m["tool_calls"][0]["function"]["arguments"] = json.dumps({"summary": fills[i]["text"]}, ensure_ascii=False)
            else:
                m["content"] = fills[i]["text"]
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls += 1
            m["tool_calls"][0]["id"] = "call_%d" % calls
        elif m["role"] == "tool":
            m["tool_call_id"] = "call_%d" % calls
        new.append(m)
    table = [(where[t["at"]], t["kind"], t["step"]) for t in ts if t["at"] in where]
    n_steps = sum(1 for _, kind, _ in table if kind == "action")
    ev["steps_in"] += row["steps"]
    if n_steps == 0:
        ev["rows_dropped_by_cut"] += 1
        ev["steps_removed"] += row["steps"]
        return None, [], ev
    out = dict(row)
    out["prompt"] = new
    out["complete"] = complete
    out["cut_reason"] = cut_reason
    out["steps"] = n_steps
    out["chars"] = sum(len(m["content"]) for m in new)
    if end < len(msgs) and cut is not None:
        # the packages seen up to the cut: those of the reads that are left and of the screen the cut step saw
        seen = " \n ".join(m["content"] for m in msgs[:end + 2] if m["role"] == "tool")
        out["packages"] = [p for p in row["packages"] if "[%s]" % p in seen] or row["packages"][:1]
    out["needs"] = [dict(m, message=where[m["message"]]) for m in row["needs"]
                    if m["mark"] == "needs_reason" and m["message"] in where]
    out["texts"] = [dict(t, message=where[t["message"]]) for t in texts]
    out["judged"] = [dict(j, message=where[j["message"]]) for j in judged]
    out["final_status"] = final_status
    ev["steps_removed"] += row["steps"] - n_steps
    ev["confirms_written"] += sum(1 for t in out["texts"] if t["text"] == "confirm_summary")
    for t in out["texts"]:
        ev["%s_by:%s" % (t["text"], t["model"])] += 1
    return out, table, ev


def has_placeholder(row):
    for m in row["prompt"]:
        if FINAL_PLACEHOLDER in (m.get("content") or ""):
            return True
        for c in m.get("tool_calls") or ():
            if CONFIRM_PLACEHOLDER in c["function"]["arguments"]:
                return True
    return False


def _answers(path):
    if not os.path.exists(path):
        return {}
    return {r["id"]: r for r in read_jsonl(path)}


def cmd_apply(a):
    for split in (a.split or split_dirs(a.v1)):
        finals = _answers(os.path.join(a.answers, split + ".final.jsonl"))
        confirms = _answers(os.path.join(a.answers, split + ".confirm.jsonl"))
        verdicts = _answers(os.path.join(a.answers, split + ".judge.jsonl"))
        c = collections.Counter()
        out_dir = os.path.join(a.out, split)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "episodes.jsonl"), "w", encoding="utf-8") as fe, \
                open(os.path.join(out_dir, "steps.jsonl"), "w", encoding="utf-8") as fs:
            for row in read_jsonl(os.path.join(a.v1, split, "episodes.jsonl")):
                c["rows_in"] += 1
                c["rows_in_complete"] += bool(row["complete"])
                new, table, ev = fill_row(row, finals, confirms, verdicts, a.keep_unclear)
                c.update(ev)
                if new is None:
                    continue
                if has_placeholder(new):
                    raise SystemExit("a placeholder is left in episode %s" % row["episode_id"])
                c["rows_out"] += 1
                c["rows_out_complete"] += bool(new["complete"])
                c["steps_out"] += new["steps"]
                if not new["complete"]:
                    c["rows_out_cut:%s" % new["cut_reason"]] += 1
                fe.write(json.dumps(new, ensure_ascii=False) + "\n")
                for r in step_rows(new, table):
                    c["step_rows_out"] += 1
                    c["step_rows_out:" + r["turn"]] += 1
                    fs.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats = {"split": split, "keep_unclear": bool(a.keep_unclear), "counts": dict(sorted(c.items())),
                 "answers": {k: len(v) for k, v in (("final", finals), ("confirm", confirms), ("judge", verdicts))}}
        with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=1, sort_keys=True)
            fh.write("\n")
        sys.stdout.write(json.dumps(stats, sort_keys=True) + "\n")


def verify_row(row):
    """What must hold for a filled episode row; returns the list of what does not."""
    bad = []
    msgs = row["prompt"]
    if has_placeholder(row):
        bad.append("placeholder")
    calls = 0
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls += 1
            if m["tool_calls"][0]["id"] != "call_%d" % calls:
                bad.append("call id at %d" % i)
            if i + 1 >= len(msgs) or msgs[i + 1].get("tool_call_id") != "call_%d" % calls:
                bad.append("tool answer at %d" % (i + 1))
            try:
                json.loads(m["tool_calls"][0]["function"]["arguments"])
            except ValueError:
                bad.append("arguments at %d" % i)
    ts = S.turns(row)
    acts = [t for t in ts if t["kind"] == "action"]
    if row["steps"] != len(acts):
        bad.append("steps")
    if row["chars"] != sum(len(m["content"]) for m in msgs):
        bad.append("chars")
    if any(m["mark"] != "needs_reason" for m in row["needs"]) or [m["message"] for m in row["needs"]] != [t["at"] for t in acts]:
        bad.append("needs")
    confirms = [t["at"] for t in ts if t["kind"] == "confirm"]
    if [t["message"] for t in row["texts"] if t["text"] == "confirm_summary"] != confirms:
        bad.append("texts of confirms")
    final = [t["at"] for t in ts if t["kind"] == "final"]
    if [t["message"] for t in row["texts"] if t["text"] == "final_report"] != final:
        bad.append("text of final")
    if bool(final) != bool(row["complete"]) or (final and final[0] != len(msgs) - 1):
        bad.append("complete")
    if row["complete"] and (row["final_status"] not in STATUSES or ts[-2]["kind"] != "read"):
        bad.append("final status or last read")
    if not row["complete"] and (not row["cut_reason"] or msgs[-1]["role"] != "tool" or ts[-1]["kind"] != "action"):
        bad.append("cut row end")
    for t in row["texts"]:
        if t["model"] not in llm.MODELS:
            bad.append("model")
    for at in confirms:
        summary = json.loads(msgs[at]["tool_calls"][0]["function"]["arguments"]).get("summary", "")
        nxt = msgs[at + 2] if at + 2 < len(msgs) else {}
        if not summary or len(summary) > SUMMARY_MAX or not (nxt.get("tool_calls") and nxt["tool_calls"][0]["function"]["name"]
                                                             in ("phone_tap", "phone_type_text")):
            bad.append("confirm at %d" % at)
    if final and not (0 < len(msgs[-1]["content"]) <= REPORT_MAX):
        bad.append("report length")
    return bad


def cmd_verify(a):
    """A filled output: every episode row holds (verify_row), and steps.jsonl is exactly the step rows
    rebuilt from episodes.jsonl."""
    ok = True
    for split in (a.split or split_dirs(a.out)):
        n = rows = bad = differ = 0
        with open(os.path.join(a.out, split, "steps.jsonl"), encoding="utf-8") as fs:
            for row in read_jsonl(os.path.join(a.out, split, "episodes.jsonl")):
                rows += 1
                problems = verify_row(row)
                if problems:
                    bad += 1
                    if bad <= 5:
                        sys.stdout.write("%s episode %s: %s\n" % (split, row["episode_id"], ", ".join(problems)))
                for r in step_rows(row, table_of(row)):
                    n += 1
                    line = fs.readline()
                    if json.dumps(r, ensure_ascii=False) + "\n" != line:
                        differ += 1
                    if CONFIRM_PLACEHOLDER in line or FINAL_PLACEHOLDER in line:
                        differ += 1
            rest = fs.readline()
        sys.stdout.write("%s: %d episode rows, %d with a problem; %d step rows rebuilt, %d differ, %s\n" % (
            split, rows, bad, n, differ, "no row left over" if not rest else "ROWS LEFT OVER"))
        ok = ok and bad == 0 and differ == 0 and not rest
    return 0 if ok else 1


def cmd_check(a):
    """The step rows rebuilt from the public episode rows must be the converter's steps.jsonl, byte for byte."""
    ok = True
    for split in (a.split or split_dirs(a.v1)):
        n = bad = 0
        with open(os.path.join(a.v1, split, "steps.jsonl"), encoding="utf-8") as fs:
            for row in read_jsonl(os.path.join(a.v1, split, "episodes.jsonl")):
                for r in step_rows(row, table_of(row)):
                    n += 1
                    if json.dumps(r, ensure_ascii=False) + "\n" != fs.readline():
                        bad += 1
            rest = fs.readline()
        sys.stdout.write("%s: %d step rows rebuilt, %d differ, %s\n" % (
            split, n, bad, "no row left over" if not rest else "ROWS LEFT OVER"))
        ok = ok and bad == 0 and not rest
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m ac.fill", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inputs")
    s.add_argument("--v1", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--split", action="append")
    s.add_argument("--control", type=int, default=150)
    s = sub.add_parser("ask")
    s.add_argument("--kind", required=True, choices=sorted(SOLVERS))
    s.add_argument("--input", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--models", required=True, help="comma-separated ids or short names (gpt-oss, qwen3, glm, deepseek)")
    s.add_argument("--judge", help="judge answers of the same split: items a cut removes are not asked for")
    s.add_argument("--keep-unclear", action="store_true")
    s.add_argument("--purpose", default="run")
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--offset", type=int, default=0)
    s = sub.add_parser("apply")
    s.add_argument("--v1", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--split", action="append")
    s.add_argument("--keep-unclear", action="store_true")
    s = sub.add_parser("check")
    s.add_argument("--v1", required=True)
    s.add_argument("--split", action="append")
    s = sub.add_parser("verify")
    s.add_argument("--out", required=True)
    s.add_argument("--split", action="append")
    sub.add_parser("cost")
    a = p.parse_args(argv)
    return {"inputs": cmd_inputs, "ask": cmd_ask, "apply": cmd_apply, "check": cmd_check, "verify": cmd_verify, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
