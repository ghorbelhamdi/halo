"""Reads Buddy's read_screen text back into elements (the inverse of phone_sim.core.render, as far as
the text allows): what ac.fill and ac.judge need to name the element of a tap, to find the other
elements of the same screen and to check a quoted value against what the screen shows.

The text is the only source: a transcript row holds no tree. core.clip() turned every double quote
inside a text into a single quote, so a double quote always ends a text.
"""
import json
import re

_LINE = re.compile(
    r'^( *)\[(\d+)\] (\S+)(?: "([^"]*)")?(?: desc="([^"]*)")?(?:( \(hint\))| hint="([^"]*)")?'
    r'(?: error="[^"]*")?(?: state="[^"]*")?(?: tooltip="([^"]*)")?(?: pane="[^"]*")?'
    r' @(-?\d+),(-?\d+)(?: \{([^}]*)\})?(.*)$')
_WINDOW = re.compile(r'^## (\w+) window(?: \[([^\]]*)\])?(?: "(.*?)")?( \(active\))?')
_SIZE = re.compile(r'^Screen (\d+)x(\d+) px')


class Element:
    __slots__ = ("id", "depth", "cls", "text", "desc", "showing_hint", "hint", "tooltip", "x", "y", "flags",
                 "tail", "line", "window", "index")

    def own(self):
        """The element's own texts: text, description, tooltip (a shown hint is the text)."""
        return [s for s in (self.text, self.desc, self.tooltip) if s and s.strip()]


class Window:
    __slots__ = ("type", "pkg", "title", "active", "elements")


class Screen:
    """The elements of one read, in listing order, with their windows."""

    def __init__(self, text):
        self.text = text or ""
        self.elements = []
        self.windows = []
        self.size = None
        self.by_id = {}
        win = None
        for line in self.text.split("\n"):
            if line.startswith("## "):
                m = _WINDOW.match(line)
                win = Window()
                win.type, win.pkg, win.title, win.active = (
                    (m.group(1), m.group(2), m.group(3), bool(m.group(4))) if m else ("?", None, None, False))
                win.elements = []
                self.windows.append(win)
                continue
            if self.size is None:
                s = _SIZE.match(line)
                if s:
                    self.size = (int(s.group(1)), int(s.group(2)))
                    continue
            m = _LINE.match(line)
            if not m:
                continue
            e = Element()
            e.depth = len(m.group(1)) // 2
            e.id = int(m.group(2))
            e.cls = m.group(3)
            e.text = m.group(4)
            e.desc = m.group(5)
            e.showing_hint = bool(m.group(6))
            e.hint = m.group(7)
            e.tooltip = m.group(8)
            e.x, e.y = int(m.group(9)), int(m.group(10))
            e.flags = frozenset((m.group(11) or "").split())
            e.tail = m.group(12) or ""
            e.line = line.strip()
            e.window = win
            e.index = len(self.elements)
            self.elements.append(e)
            self.by_id[e.id] = e
            if win is not None:
                win.elements.append(e)

    def get(self, eid):
        return self.by_id.get(eid)

    def inside(self, e):
        """The elements listed under e (deeper indentation, same window), in listing order. The listing
        stops indenting at depth 8, so below that a child reads as a sibling."""
        out = []
        for o in self.elements[e.index + 1:]:
            if o.depth <= e.depth or o.window is not e.window:
                break
            out.append(o)
        return out

    def parents(self, e):
        """The elements e is listed under, nearest first."""
        out = []
        depth = e.depth
        for o in reversed(self.elements[:e.index]):
            if o.window is not e.window:
                break
            if o.depth < depth:
                out.append(o)
                depth = o.depth
        return out

    def texts(self, e, limit=6):
        """The distinct texts of an element and of what is listed under it."""
        out = []
        for o in [e] + self.inside(e):
            for s in o.own():
                if s not in out:
                    out.append(s)
            if len(out) >= limit:
                break
        return out[:limit]

    def label(self, e):
        """What a reader would call the element: its own text, else the texts under it; None if none."""
        own = e.own()
        if own:
            return own[0]
        t = self.texts(e, 3)
        return " / ".join(t) if t else None


def norm(s):
    """Text as it is compared: lower case, one kind of quote and dash, single spaces."""
    s = (s or "").lower()
    s = re.sub("[‘’‚′`]", "'", s)
    s = re.sub("[“”„«»\"]", "'", s)
    s = re.sub("[‐‑‒–—]", "-", s)
    s = s.replace("…", "...").replace(" ", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", s).strip()


_QUOTED = re.compile("“([^”]{1,300})”|\"([^\"]{1,300})\"|(?<![A-Za-z0-9])'([^']{2,300})'(?![A-Za-z0-9])")


def quoted(s):
    """The values a text puts in quotation marks (double, typographic, or single around a phrase)."""
    out = []
    for m in _QUOTED.finditer(s or ""):
        v = m.group(1) or m.group(2) or m.group(3)
        if v and v.strip():
            out.append(v.strip())
    return out


def occurs(value, haystack_norm):
    """Is a quoted value in the (normalised) source text? The closing full stop, comma or ellipsis of a
    quotation is not part of the value."""
    v = norm(value)
    if not v:
        return True
    if v in haystack_norm:
        return True
    v2 = v.rstrip(".,;:!? ").rstrip(".")
    return bool(v2) and v2 in haystack_norm


_NUMBER = re.compile(r"\d[\d.,:/\-]*\d|\d")


def numbers(s):
    """The number-like tokens of a text (12, 7:30, 1,299.00, 2024-05-01), trailing punctuation off."""
    return [m.group(0) for m in _NUMBER.finditer(s or "")]


# ------------------------------------------------------------------ the turns of a public episode row

READ = "phone_read_screen"
CONFIRM = "phone_confirm"


def turns(row):
    """The assistant turns of an episode row (the ``_turns`` that ac.transcript does not write out),
    rebuilt from the messages and the marks: dicts with ``at`` (message index), ``kind`` (read, confirm,
    action, final), ``name`` and ``args`` of the tool call, ``result`` (the tool's answer), ``step`` (the
    recorded step of an action or confirm turn; needs the needs_reason marks) and ``screen`` (the text of
    the last read before the turn)."""
    msgs = row["prompt"]
    step_at = {}
    for m in row.get("needs", ()):
        if m["mark"] in ("needs_reason", "needs_confirm"):
            step_at[m["message"]] = m["step"]
    for t in row.get("texts", ()):          # a filled row: the confirm marks are gone, their texts say the step
        if "step" in t:
            step_at[t["message"]] = t["step"]
    out = []
    screen = None
    for at, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        calls = m.get("tool_calls")
        if not calls:
            out.append({"at": at, "kind": "final", "name": None, "args": None, "result": None, "step": None,
                        "screen": screen})
            continue
        fn = calls[0]["function"]
        name = fn["name"]
        args = json.loads(fn["arguments"])
        result = msgs[at + 1]["content"] if at + 1 < len(msgs) and msgs[at + 1]["role"] == "tool" else None
        if name == READ:
            out.append({"at": at, "kind": "read", "name": name, "args": args, "result": result, "step": None,
                        "screen": screen})
            screen = result
            continue
        kind = "confirm" if name == CONFIRM else "action"
        if at not in step_at:
            raise ValueError("no recorded step known for message %d (rows written with --no_reasons?)" % at)
        out.append({"at": at, "kind": kind, "name": name, "args": args, "result": result, "step": step_at[at],
                    "screen": screen})
    return out


def action_view(turn):
    """An action turn as plain facts for a prompt: {"tool", ...} with the label of a tapped element read
    from the screen before it."""
    name = turn["name"][len("phone_"):] if turn["name"].startswith("phone_") else turn["name"]
    a = turn["args"]
    v = {"tool": name}
    if name == "tap":
        sc = Screen(turn["screen"])
        e = sc.get(a.get("element")) if "element" in a else None
        v["element"] = a.get("element")
        v["label"] = sc.label(e) if e is not None else None
        v["cls"] = e.cls if e is not None else None
        v["line"] = e.line if e is not None else None
        v["nothing_changed"] = "NOTHING CHANGED" in (turn["result"] or "")
    elif name == "type_text":
        v["text"] = a.get("text", "")
        v["submit"] = bool(a.get("submit"))
        if "element" in a:
            sc = Screen(turn["screen"])
            e = sc.get(a["element"])
            v["field"] = sc.label(e) if e is not None else None
    elif name == "scroll":
        v["direction"] = a.get("direction")
        v["nothing_changed"] = "NOTHING CHANGED" in (turn["result"] or "")
    elif name == "press":
        v["button"] = a.get("button")
    elif name == "open_app":
        v["app"] = a.get("app")
    return v


def action_short(v):
    """One action in a few words: tap "Send" | type "hello" + Enter | scroll down | press back | open app "Gmail"."""
    t = v["tool"]
    if t == "tap":
        return 'tap "%s"' % v["label"] if v.get("label") else "tap an unlabelled %s" % (v.get("cls") or "element")
    if t == "type_text":
        return 'type "%s"%s' % (v["text"], " + Enter" if v.get("submit") else "")
    if t == "scroll":
        return "scroll %s" % v.get("direction")
    if t == "press":
        return "press %s" % v.get("button")
    if t == "open_app":
        return 'open app "%s"' % v.get("app")
    return t
