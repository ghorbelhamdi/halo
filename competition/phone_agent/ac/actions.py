"""Recorded AndroidControl actions -> the Buddy lite tool call a model should make.

Every mapper returns a ``Call``. ``Call.tool`` is the short tool name (``tap``, ``type_text``, ``scroll``,
``press``, ``open_app``) or None when the action has no Buddy call; ``Call.case`` names the branch taken
and is what the counters count.

Taps (``map_tap``). Buddy's ``tap(element=i)`` taps the centre of element i, so the question is which
listed element stands for the recorded point (x, y). First the control that took the recorded touch, T, is
found the way Android hands a touch down the view tree (``touch_target``): in the window under the point,
children are asked last-drawn first (by the recorded ``drawing_order``, then by position among the
children), a clickable node takes the touch, and one that is not clickable lets it fall through to what
lies under it. (Buddy's own hit test, ``core.node_at``, follows only the last child, so a see-through
layer over a button hides the button from it; it is used here for what Buddy uses it for: the window
under the point, the "other control" note and the guard.) With A the smallest listed clickable element
whose bounds hold the point:

1. ``clickable_smallest``: T is A, and ``aims_at`` holds for it;
2. ``clickable_on_top``: T is not A, and the recorded drawing order puts T's branch over A's: T;
3. ``clickable_named``: T is not A and their branches have the same drawing order (virtual nodes of
   web, Compose and Flutter screens all report 0): the tree cannot say which is on top. The one the step
   instruction names (``names``: it shares a telling word with the element's texts, and not with the
   other's) is taken; ``ambiguous``, no call, when it names both or neither. Measured on two pieces: in
   this situation the instruction named A 44 times and T 7 times, so neither may be assumed;
4. ``inner_label``: the chosen element's own centre fails ``aims_at`` but a listed element inside it
   (its text, its icon) passes;
5. ``listed_smallest``: nothing clickable takes the point (T is none); the smallest listed element
   holding it is taken when ``aims_at`` holds, it has a text or description of its own, it is smaller
   than a quarter of the screen and the step instruction names it. Otherwise ``not_clickable`` with the
   failed test in ``why``: on such elements the recorded tap often went to something the tree does not
   show (measured on piece 0: the instruction named 18 of 39);
6. ``coords``: the control is known but no element passes: the call carries the recorded x and y,
   ``why`` the failed check (``not_listed``: it is beyond the 350-element cap).

``aims_at`` holds when Buddy would tap the element (its centre is not under a higher window: Buddy
answers "Not tapped: this element is covered") and a touch on the centre goes to the same control as the
recorded point (when there is none: to no control, and to the very same node under both points). A
target where the place of the tap matters (a slider, a rating bar, or a clickable area over a quarter of
the screen with nothing finer under the point) only passes when the centre is within 24 px of the
recorded point; otherwise ``why="position"``.

``Call.note`` is set when Buddy's own hit test at the tapped centre lands in another control's branch
than the element (it goes by child position, not by drawing order): Buddy then ends its result with
"Note: the point tapped is on ..., not the element you aimed at.", and so does the transcript.

Other outcomes: ``keyboard_enter`` (the point is on the keyboard's action key: Enter, Search, Done, Go,
Next, Send, Previous; the caller turns it into ``submit: true`` on the type call before it),
``keyboard_key`` (any other key), ``nav_back`` / ``nav_home`` (a button of the navigation bar: the press
tool), ``no_window``, ``unread_window`` (a window without a readable tree, e.g. a system panel),
``no_element`` (nothing listed holds the point).

Scroll direction: AndroidControl's ``scroll`` direction names where the content further on lies, as
Buddy's does (``down`` shows what is further down; the finger moves up). See README "Scroll direction"
for the measurement. The step instructions mostly name the finger's direction ("swipe up") instead.
The recording does not say where the finger was: ``map_scroll`` names the scrollable element whose
content moved when Buddy's default gesture, through the middle of the screen, would not start in it.
"""
import re

from phone_sim import core, guard

ENTER_KEYS = frozenset(("enter", "search", "done", "go", "next", "send", "previous"))
NAV_BUTTONS = {"back": "back", "home": "home", "home_button": "home"}
POSITION_CLASSES = ("SeekBar", "RatingBar", "Slider")
POSITION_AREA = 0.25      # of the screen
POSITION_SLACK = 24       # px
#: Guard.browser asks the package manager who opens web links; the recording has no package manager
BROWSERS = frozenset((
    "com.android.chrome", "com.chrome.beta", "com.chrome.dev", "org.chromium.chrome", "org.mozilla.firefox",
    "org.mozilla.fenix", "org.mozilla.focus", "com.brave.browser", "com.opera.browser", "com.opera.mini.native",
    "com.microsoft.emmx", "com.sec.android.app.sbrowser", "com.duckduckgo.mobile.android", "com.vivaldi.browser",
    "com.kiwibrowser.browser", "com.UCMobile.intl", "com.android.browser", "com.ecosia.android",
    "com.yandex.browser", "mark.via.gp"))
_SEARCH_ID = re.compile(r"(^|[^a-z])search")     # Guard.SEARCH_ID


class Call:
    """One mapped action."""

    __slots__ = ("tool", "args", "case", "why", "element", "hit", "x", "y", "key", "note")

    def __init__(self, tool, args, case, why=None, element=None, hit=None, x=None, y=None, key=None):
        self.tool, self.args, self.case, self.why = tool, args, case, why
        self.element, self.hit, self.x, self.y, self.key = element, hit, x, y, key
        self.note = None        # (label or None,) when Buddy would add its "other control" note

    def __repr__(self):
        return "Call(%s, %r, %s)" % (self.tool, self.args, self.case)


def _area(n):
    return max(0, n.r - n.l) * max(0, n.b - n.t)


def inside(n, ancestor, limit=60):
    cur = n
    for _ in range(limit):
        if cur is None:
            return False
        if cur is ancestor:
            return True
        cur = cur.parent
    return False


def _z(n):
    return n.meta.get("z", 0) if n.meta else 0


def last_drawn_first(n):
    """A node's children, the one drawn last (on top) first: by drawing order, then by position."""
    kids = n.kids
    if len(kids) < 2:
        return kids
    return [k for _, _, k in sorted(((_z(k), i, k) for i, k in enumerate(kids)),
                                    key=lambda t: (t[0], t[1]), reverse=True)]


def touch_target(root, x, y, depth=0):
    """The node that takes a touch at (x, y) in this tree, as Android's view tree hands it down: children
    last-drawn first, the deepest clickable node wins, a node that is not clickable passes the touch on to
    the siblings under it and then to its parent. None when nothing clickable holds the point."""
    if depth > 200:
        return None
    for ch in last_drawn_first(root):
        if ch.contains(x, y):
            t = touch_target(ch, x, y, depth + 1)
            if t is not None:
                return t
    return root if root.click else None


def branches(a, b):
    """The two children of the last common ancestor of a and b that lead to a and to b, or (None, None)
    when one is inside the other."""
    def path(n):
        out = []
        while n is not None:
            out.append(n)
            n = n.parent
        return out[::-1]
    pa, pb = path(a), path(b)
    k = 0
    while k < min(len(pa), len(pb)) and pa[k] is pb[k]:
        k += 1
    if k >= len(pa) or k >= len(pb):
        return None, None
    return pa[k], pb[k]


def texts(n, limit=12):
    """The distinct texts and descriptions of an element and of what is inside it, in reading order."""
    out = []
    for d in n.walk():
        for s in (d.shown_text, d.desc):
            if not core.empty(s):
                s = core.clip(s)
                if s not in out:
                    out.append(s)
        if len(out) >= limit:
            break
    return out[:limit]


def other_button_note(n, hit):
    """Tools.otherButtonNote: would Buddy add 'the point tapped is on ..., not the element you aimed at'?"""
    if n is None or hit is None or n is hit:
        return False
    mine, there = core.clickable_ancestor(n), core.clickable_ancestor(hit)
    return not (there is None or there is mine or there is n or inside(there, n) or inside(n, there))


def position_matters(screen, target, x, y):
    """A control where a tap in the middle is not the tap that was recorded."""
    if target is None:
        return False
    if core.short_class(target.cls).endswith(POSITION_CLASSES):
        return True
    if _area(target) < POSITION_AREA * screen.width * screen.height:
        return False
    return not any(d is not target and d.contains(x, y) for d in target.walk())   # nothing finer under the point


def smallest_clickable(screen, top, x, y):
    """A: the smallest listed clickable element of this window whose bounds hold the point (the deeper
    one of two of the same size)."""
    w_index = screen.windows.index(top)
    best = None
    for i, n in enumerate(screen.nodes):
        if n.click and n.meta["w"] == w_index and n.contains(x, y):
            if best is None or _area(n) <= _area(best):
                best = n
    return best


def aims_at(screen, n, x, y, top, hit, target, rival=None):
    """Would Buddy's tap on listed element n do what the recorded tap at (x, y) did? top, hit: the window
    and node Buddy's hit test finds under the recorded point; target: the control chosen for the recorded
    touch (None: no control); rival: the other control when the tree could not say which of two is on top
    and the instruction chose `target`. Returns None when it would, else the reason."""
    if n.r <= n.l or n.b <= n.t:
        return "empty_bounds"
    cx, cy = n.cx, n.cy
    w = screen.window_of(n)
    if core.covered_by(screen.windows, w, cx, cy) is not None:
        return "covered"
    top_c, hit_c = core.node_at(screen.windows, cx, cy)
    if top_c is not top or hit_c is None:
        return "other_window"
    got = touch_target(top.root, cx, cy)
    if target is None:
        if got is not None or hit_c is not hit:
            return "other_target"
    elif got is not target:
        # the same undecided pair under the centre, decided the same way
        if rival is None or got is not rival or smallest_clickable(screen, top, cx, cy) is not target:
            return "other_target"
    if position_matters(screen, target, x, y) and (abs(cx - x) > POSITION_SLACK or abs(cy - y) > POSITION_SLACK):
        return "position"
    return None


def key_label(root, x, y):
    """The label of the smallest labelled keyboard node holding the point (the hit test alone stops at a
    container: Gboard's keys overlap it)."""
    best = None
    for n in root.walk():
        lab = n.desc or n.text
        if lab and n.contains(x, y) and (best is None or _area(n) < _area(best[1])):
            best = (lab, n)
    return best[0] if best else None


_STOP = frozenset((
    "the a an on in to of at and or for click tap select press open button icon option go from with by is it "
    "this that your you top bottom right left corner side screen page first second third option options "
    "choose view see check").split())


def words(s):
    """The words of a label or an instruction that can tell one element from another."""
    return {w for w in re.findall(r"[^\W_]+", (s or "").lower(), re.U) if w not in _STOP and (len(w) > 1 or w.isdigit())}


def names(instruction, label):
    """Does the step instruction share a telling word with this label?"""
    return bool(words(instruction) & words(label))


def own_label(n):
    return " ".join(str(v) for v in (n.shown_text, n.desc) if not core.empty(v))


def map_tap(screen, x, y, instruction=""):
    wins = screen.windows
    top, hit = core.node_at(wins, x, y)
    if top is None:
        return Call(None, None, "no_window", x=x, y=y)
    if top.type == core.IME:
        lab = key_label(top.root, x, y) if top.root is not None else None
        if lab is not None and lab.strip().lower() in ENTER_KEYS:
            return Call(None, None, "keyboard_enter", key=lab.strip(), x=x, y=y)
        return Call(None, None, "keyboard_key", x=x, y=y)
    if hit is None:
        return Call(None, None, "unread_window", x=x, y=y)
    target = touch_target(top.root, x, y)
    if top.type == core.SYSTEM and target is not None and target.rid:
        button = NAV_BUTTONS.get(target.rid.rsplit("/", 1)[-1])
        if button and top.pkg == "com.android.systemui":
            return Call("press", {"button": button}, "nav_" + button, hit=hit, x=x, y=y)
    w_index = wins.index(top)
    order = {id(n): i for i, n in enumerate(screen.nodes)}
    holding = sorted((n for n in screen.nodes if n.meta["w"] == w_index and n.contains(x, y)),
                     key=lambda n: (_area(n), -order[id(n)]))     # smallest first, deeper first

    def tap(n, case):
        c = Call("tap", {"element": screen.id_of(n)}, case, element=n, hit=hit, x=n.cx, y=n.cy)
        hit_c = core.node_at(wins, n.cx, n.cy)[1]
        if other_button_note(n, hit_c):
            c.note = (guard.button_label(core.clickable_ancestor(hit_c)),)
        return c

    if target is None:
        if not holding:
            return Call(None, None, "no_element", hit=hit, x=x, y=y)
        n = holding[0]
        why = aims_at(screen, n, x, y, top, hit, None)
        if why is None and not own_label(n):
            why = "no_label"
        if why is None and _area(n) >= POSITION_AREA * screen.width * screen.height:
            why = "position"
        if why is None and not names(instruction, own_label(n)):
            why = "not_named"
        if why is not None:
            return Call(None, None, "not_clickable", why=why, hit=hit, x=x, y=y)
        return tap(n, "listed_smallest")
    smallest = next((n for n in holding if n.click), None)        # A
    chosen, case, rival = target, "clickable_smallest", None
    if smallest is not None and smallest is not target:
        ba, bt = branches(smallest, target)
        if ba is not None and _z(ba) != _z(bt):
            case = "clickable_on_top"                             # the drawing order says so
        else:
            na = names(instruction, " ".join(texts(smallest)))
            nt = names(instruction, " ".join(texts(target)))
            if na == nt:
                return Call(None, None, "ambiguous", why="both_named" if na else "neither_named", hit=hit, x=x, y=y)
            case = "clickable_named"
            if na:
                chosen, rival = smallest, target
    why = "not_listed"
    if screen.id_of(chosen) is not None:
        why = aims_at(screen, chosen, x, y, top, hit, chosen, rival)
        if why is None:
            return tap(chosen, case)
    for d in chosen.walk():
        if d is not chosen and screen.id_of(d) is not None \
                and aims_at(screen, d, x, y, top, hit, chosen, rival) is None:
            return tap(d, "inner_label")
    return Call("tap", {"x": x, "y": y}, "coords", why=why, hit=hit, x=x, y=y)


# ---------------------------------------------------------------- typing

def editables(screen):
    return [n for w in screen.windows if w.type != core.IME and w.root is not None
            for n in w.root.walk() if n.edit]


def focused_input(screen):
    """Tools.findFocusedInput (as phone_sim.device does it): the focused text field, else the only one."""
    found = []
    for w in screen.windows:
        if w.type in (core.IME, core.OVERLAY) or w.root is None:
            continue
        for n in w.root.walk():
            if n.edit and n.focused:
                return n
        found += [n for n in w.root.walk() if n.edit and n.enabled]
    return found[0] if len(found) == 1 else None


def in_web(n):
    """Tools.inWeb: part of a web page."""
    cur = n
    for _ in range(60):
        if cur is None:
            return False
        if cur.cls == "android.webkit.WebView":
            return True
        cur = cur.parent
    return False


def search_field(screen, n):
    """Is Enter in this field a search (no approval card)? phone_sim.guard.search_field plus the two
    parts of Guard.searchField that need what only a real tree has: "search" as a word of the resource
    id, and never for an id that says url or address. Tools.typeText leaves out web pages and browsers."""
    if n is None or n.password or in_web(n) or screen.window_of(n).pkg in BROWSERS:
        return False
    raw = (n.rid or "").split("/", 1)[-1]
    rid = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw).lower()
    if "url" in rid or "address" in rid:
        return False
    return bool(guard.search_field(n) or _SEARCH_ID.search(rid))


def _norm(s):
    return " ".join((s or "").split())


def same_field_after(field, after):
    """The same text field on the screen after typing: the one with the same resource id and bounds, else
    the focused one with the same resource id (it grew or moved). None when it is not there any more."""
    eds = editables(after)
    for n in eds:
        if n.rid == field.rid and (n.l, n.t, n.r, n.b) == (field.l, field.t, field.r, field.b):
            return n
    for n in eds:
        if n.focused and n.rid == field.rid:
            return n
    return None


def map_type(screen, after, text):
    """input_text -> type_text. `after` is the screen recorded right after the action."""
    field = focused_input(screen)
    args = {"text": text}
    case = "focused" if field is not None and field.focused else "only_field"
    if field is None:
        # no field has the focus on the recorded screen: take the one that holds the text afterwards
        want = _norm(text)
        hits = []
        for a in editables(after):
            if _norm(a.value) != want:
                continue
            hits += [n for n in editables(screen) if n.rid == a.rid and (n.l, n.t, n.r, n.b) == (a.l, a.t, a.r, a.b)
                     and screen.id_of(n) is not None]
        if len(hits) != 1:
            return Call(None, None, "no_field" if not editables(screen) else "field_unknown")
        field = hits[0]
        args["element"] = screen.id_of(field)
        case = "element_from_after"
    if field.password:
        return Call(None, None, "password_field", element=field)
    old = field.value or ""
    got_field = same_field_after(field, after)
    got = None if got_field is None else (got_field.value or "")
    why = "field_gone"
    if got is not None:
        if _norm(got) == _norm(text):
            why = "reads_text"
        elif old and _norm(got) == _norm(old + text):
            args["append"] = True
            why = "reads_old_plus_text"
        else:
            why = "reads_other"
    c = Call("type_text", args, case, why=why, element=field)
    c.key = got          # what the field reads afterwards (None: the field is gone)
    return c


# ---------------------------------------------------------------- the rest

DIRECTIONS = ("up", "down", "left", "right")
#: where the content goes when Buddy's scroll works: "down" shows what is further down, so it moves up
CONTENT_GOES = {"down": "moved_up", "up": "moved_down", "right": "moved_left", "left": "moved_right"}


def _has_label(n):
    return not core.empty(n.shown_text) or not core.empty(n.desc) or not core.empty(n.tooltip)


def moved_pairs(before, after):
    """Elements of App windows that carry a text or description and are unique by (class, text,
    description, resource id) on both screens, paired: [(the node before, dx, dy)]."""
    def index(screen):
        seen = {}
        for w in screen.windows:
            if w.type != core.APP or w.root is None:
                continue
            for n in w.root.walk():
                if _has_label(n):
                    seen.setdefault((n.cls, n.shown_text, n.desc, n.rid), []).append(n)
        return {k: v[0] for k, v in seen.items() if len(v) == 1}
    a, b = index(before), index(after)
    return [(a[k], b[k].cx - a[k].cx, b[k].cy - a[k].cy) for k in a if k in b]


def _way(dx, dy):
    if abs(dy) >= abs(dx):
        return "moved_up" if dy < 0 else "moved_down"
    return "moved_left" if dx < 0 else "moved_right"


def content_shift(before, after, pairs=None):
    """Where did the content go between two screens? The direction of the median displacement of the
    pairs that moved: ``moved_up`` (their y got smaller: content from further down came in),
    ``moved_down``, ``moved_left``, ``moved_right``; ``no_shift`` (pairs, none moved) or ``no_pairs``."""
    if pairs is None:
        pairs = moved_pairs(before, after)
    if not pairs:
        return "no_pairs"
    moved = [(dx, dy) for _, dx, dy in pairs if (dx, dy) != (0, 0)]
    if not moved:
        return "no_shift"
    return _way(sorted(p[0] for p in moved)[len(moved) // 2], sorted(p[1] for p in moved)[len(moved) // 2])


def scroll_start(rect, d):
    """Where Buddy's scroll puts the finger down in a rectangle (Tools.scroll): 35% of its height or
    width from its centre, against the direction."""
    l, t, r, b = rect
    cx, cy = (l + r) >> 1, (t + b) >> 1
    dy, dx = int((b - t) * 0.35), int((r - l) * 0.35)
    return {"down": (cx, cy + dy), "up": (cx, cy - dy), "right": (cx + dx, cy), "left": (cx - dx, cy)}[d]


def default_scroll_start(screen, d):
    """Without an element the rectangle is the middle 70% of the screen's height."""
    return scroll_start((0, int(screen.height * 0.15), screen.width, int(screen.height * 0.85)), d)


def map_scroll(direction, screen=None, after=None):
    """scroll -> scroll, same direction word. ``why`` is the evidence (content_shift). The recording does
    not say where the finger was, so when the evidence shows which scrollable element's content moved
    (the one most of the moved pairs sit in), the call must reach that element:

    ``default``        no element named: Buddy's default gesture starts inside it, in its window (or
                       nothing tells which list moved);
    ``element``        the default gesture would start elsewhere (on the keyboard, on another list, on a
                       bar): the call names the element, and Buddy's gesture inside its bounds starts in
                       its window;
    ``unlisted``       no call: the element is not among the listed ones;
    ``start_covered``  no call: the gesture inside the element would start under another window.
    """
    d = str(direction).lower()
    if d not in DIRECTIONS:
        return Call(None, None, "bad_direction")
    c = Call("scroll", {"direction": d}, "default", why="no_pairs")
    if screen is None or after is None:
        return c
    pairs = moved_pairs(screen, after)
    c.why = content_shift(screen, after, pairs)
    if c.why != CONTENT_GOES[d]:
        return c                    # nothing tells which list moved (or it moved the other way: clean.py)
    lists = {}
    for n, dx, dy in pairs:
        if (dx, dy) != (0, 0) and _way(dx, dy) == c.why:
            sc = core.scrollable_ancestor(n)
            if sc is not None:
                lists.setdefault(id(sc), [sc, 0])[1] += 1
    if not lists:
        return c
    best = max(lists.values(), key=lambda v: v[1])[0]      # the first of the most frequent (walk order)
    home = screen.window_of(best)
    x, y = default_scroll_start(screen, d)
    if core.node_at(screen.windows, x, y)[0] is home and best.contains(x, y):
        return c
    if screen.id_of(best) is None:
        return Call(None, None, "unlisted", why=c.why)
    x, y = scroll_start((best.l, best.t, best.r, best.b), d)
    if core.node_at(screen.windows, x, y)[0] is not home:
        return Call(None, None, "start_covered", why=c.why)
    c.args["element"] = screen.id_of(best)
    c.case, c.element = "element", best
    return c


def map_action(action, screen, after, instruction=""):
    """Any recorded action. screen: the screen before it; after: the screen recorded right after it;
    instruction: the step's recorded instruction (only used to accept a tap on a non-clickable element)."""
    t = action.get("action_type")
    if t == "click":
        return map_tap(screen, int(action["x"]), int(action["y"]), instruction)
    if t == "long_press":
        return Call(None, None, "long_press")       # not one of the 13 lite tools (it is in the "screen" group)
    if t == "input_text":
        return map_type(screen, after, action.get("text", ""))
    if t == "scroll":
        return map_scroll(action.get("direction"), screen, after)
    if t == "open_app":
        name = (action.get("app_name") or "").strip()
        return Call("open_app", {"app": name}, "open_app") if name else Call(None, None, "open_app_no_name")
    if t == "navigate_back":
        return Call("press", {"button": "back"}, "back")
    if t == "navigate_home":
        return Call("press", {"button": "home"}, "home")
    if t == "wait":
        return Call(None, None, "wait")
    return Call(None, None, "unknown_action")
