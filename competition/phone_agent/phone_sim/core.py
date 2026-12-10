"""Screen model and the read_screen renderer.

A re-implementation of Buddy's ``Tools.readScreen()`` / ``walk()``
(app/src/main/java/app/buddy/assistant/Tools.java, l.1333-1441) over a small
node tree, plus ports of ``Guard.nodeAt`` (Guard.java l.618-646) and
``Tools.screenPrint`` (Tools.java l.2554-2586).
"""

MAX_NODES = 350  # Tools.java l.38

APP, SYSTEM, IME, OVERLAY = "App", "System", "ime", "overlay"


class Node:
    """One accessibility node. Bounds are screen pixels (l, t, r, b)."""

    __slots__ = ("cls", "text", "desc", "hint", "error", "state", "tooltip", "pane", "l", "t", "r", "b",
                 "click", "longclick", "edit", "password", "heading", "scroll", "checkable", "checked",
                 "focused", "selected", "enabled", "key", "rid", "kids", "parent", "uid", "meta", "value")

    def __init__(self, cls, text=None, rect=(0, 0, 0, 0), kids=None, **kw):
        self.cls = cls
        self.text = text
        self.l, self.t, self.r, self.b = rect
        self.desc = self.hint = self.error = self.state = self.tooltip = self.pane = None
        self.click = self.longclick = self.edit = self.password = self.heading = self.scroll = False
        self.checkable = self.checked = self.focused = self.selected = False
        self.enabled = True
        self.key = self.rid = self.parent = self.uid = self.meta = self.value = None
        self.kids = []
        for k, v in kw.items():
            setattr(self, k, v)
        for c in kids or ():
            self.add(c)

    def add(self, child):
        if child is not None:
            child.parent = self
            self.kids.append(child)
        return child

    # android.graphics.Rect semantics
    @property
    def cx(self):
        return (self.l + self.r) >> 1

    @property
    def cy(self):
        return (self.t + self.b) >> 1

    def contains(self, x, y):
        return self.l < self.r and self.t < self.b and self.l <= x < self.r and self.t <= y < self.b

    @property
    def showing_hint(self):
        """An empty text field shows its hint as its text (isShowingHintText)."""
        return self.edit and not self.value and bool(self.hint)

    @property
    def shown_text(self):
        if self.edit:
            if self.password and self.value:
                return "•" * len(self.value)
            return self.value if self.value else self.hint
        return self.text

    def walk(self):
        yield self
        for c in self.kids:
            yield from c.walk()


class Window:
    __slots__ = ("type", "pkg", "title", "active", "layer", "rect", "root", "wid")

    def __init__(self, type, pkg, root, rect, layer, title=None, active=False, wid=None):
        self.type, self.pkg, self.root, self.rect, self.layer = type, pkg, root, rect, layer
        self.title, self.active = title, active
        self.wid = wid or "%s|%s" % (pkg, title)

    def contains(self, x, y):
        l, t, r, b = self.rect
        return l <= x < r and t <= y < b


def empty(s):
    return s is None or not str(s).strip()


def clip(s):
    """Tools.clip, l.1528-1531."""
    s = str(s).replace("\n", " ").replace('"', "'")
    return s[:157] + "..." if len(s) > 160 else s


def short_class(c):
    if c is None:
        return "View"
    return c.rsplit(".", 1)[-1]


def assign_uids(windows):
    """Stable identities, so an id from an older read can be refreshed (Tools.node(), l.1540-1556)."""
    for w in windows:
        if w.root is None:
            continue
        base = w.wid + "#" + (w.root.key or "")
        stack = [(w.root, base)]
        while stack:
            n, uid = stack.pop()
            n.uid = uid
            for i, c in enumerate(n.kids):   # a keyed node is itself on its screen, wherever it is in the tree
                stack.append((c, base + "|" + c.key if c.key else "%s/%d" % (uid, i)))


def covers_above(windows, w):
    """Tools.coversAbove, l.1457-1473: (rect, name) of the windows lying over w."""
    out = []
    for o in windows:
        if o.type == OVERLAY or o.layer <= w.layer:
            continue
        l, t, r, b = o.rect
        if r <= l or b <= t:
            continue
        out.append((o.rect, cover_name(o)))
    return out


def cover_name(w):
    """Tools.coverName, l.1475-1481."""
    if w.type == IME:
        return "the keyboard"
    if not empty(w.title):
        return '"' + clip(w.title) + '"'
    return "a window of " + w.pkg if w.root is not None and w.pkg else "another window"


def covered_by(windows, w, x, y):
    for (l, t, r, b), name in covers_above(windows, w):
        if l <= x < r and t <= y < b:
            return name
    return None


def interesting(n):
    return (not empty(n.shown_text) or not empty(n.desc) or n.click or n.edit or n.scroll or n.checkable
            or n.longclick or not empty(n.error) or not empty(n.tooltip) or not empty(n.pane))


def node_line(n, idx, depth, cover):
    """One element line, attribute order as in Tools.walk, l.1406-1435."""
    sb = ["  " * min(depth, 8), "[%d] " % idx, short_class(n.cls)]
    text, desc = n.shown_text, n.desc
    if not empty(text):
        sb.append(' "%s"' % clip(text))
    if not empty(desc) and (empty(text) or str(desc) != str(text)):
        sb.append(' desc="%s"' % clip(desc))
    if n.edit and n.showing_hint:
        sb.append(" (hint)")
    elif n.edit and not empty(n.hint):
        sb.append(' hint="%s"' % clip(n.hint))
    if not empty(n.error):
        sb.append(' error="%s"' % clip(n.error))
    if not empty(n.state):
        sb.append(' state="%s"' % clip(n.state))
    if not empty(n.tooltip) and str(n.tooltip) != str(desc):
        sb.append(' tooltip="%s"' % clip(n.tooltip))
    if not empty(n.pane):
        sb.append(' pane="%s"' % clip(n.pane))
    sb.append(" @%d,%d" % (n.cx, n.cy))
    f = []
    if n.click:
        f.append("click")
    if n.longclick:
        f.append("longclick")
    if n.edit:
        f.append("edit")
    if n.password:
        f.append("password")
    if n.heading:
        f.append("heading")
    if n.scroll:
        f.append("scroll")
    if n.checkable:
        f.append("checked" if n.checked else "unchecked")
    if n.focused:
        f.append("focused")
    if n.selected:
        f.append("selected")
    if not n.enabled:
        f.append("disabled")
    if f:
        sb.append(" {" + " ".join(f) + "}")
    if cover:
        sb.append(" (covered by %s)" % cover)
    sb.append("\n")
    return "".join(sb)


HIDDEN_WINDOW = (": Buddy can't read this window (the app hides its screen, or it's still"
                 " loading). Use screenshot to see it. Taps may not work here; if they"
                 " don't, ask the user to do this step.\n")  # Tools.java l.1363-1365


def render(windows, width, height, toast=None):
    """Returns (text, nodes): the read_screen text and the id table (id = index in the walk)."""
    sb = ["Screen %dx%d px\n" % (width, height)]
    nodes = []
    keyboard = False
    for w in windows:
        if w.type == OVERLAY:
            continue
        if w.type == IME:
            keyboard = True
            continue
        if w.root is None:
            if w.type == APP:
                sb.append("\n## App window" + (' "%s"' % w.title if w.title is not None else "")
                          + (" (active)" if w.active else "") + HIDDEN_WINDOW)
            continue
        sb.append("\n## %s window%s%s%s\n" % (
            w.type, " [%s]" % w.pkg if w.pkg else "", ' "%s"' % w.title if w.title is not None else "",
            " (active)" if w.active else ""))
        covers = covers_above(windows, w)
        stack = [(w.root, 0)]
        while stack:
            n, depth = stack.pop()
            if len(nodes) >= MAX_NODES:
                break
            keep = interesting(n)
            if keep:
                cover = None
                x, y = n.cx, n.cy
                for (l, t, r, b), name in covers:
                    if l <= x < r and t <= y < b:
                        cover = name
                        break
                sb.append(node_line(n, len(nodes), depth, cover))
                nodes.append(n)
            d = depth + 1 if keep else depth
            for c in reversed(n.kids):
                stack.append((c, d))
    if keyboard:
        sb.append("\n(The on-screen keyboard is open.)\n")
    if len(nodes) >= MAX_NODES:
        sb.append("\n(Truncated at %d elements; scroll for more.)\n" % MAX_NODES)
    if toast is not None:
        sb.append('\n(A toast just showed: "%s")\n' % clip(toast))
    return "".join(sb), nodes


def node_at(windows, x, y):
    """Guard.nodeAt: the topmost window's deepest node at (x, y). Returns (window, node)."""
    top = None
    for w in windows:
        if w.type == OVERLAY or not w.contains(x, y):
            continue
        if top is None or w.layer > top.layer:
            top = w
    if top is None or top.root is None:
        return top, None
    n = top.root
    for _ in range(60):
        nxt = None
        for ch in reversed(n.kids):  # later children draw on top
            if ch.contains(x, y):
                nxt = ch
                break
        if nxt is None:
            break
        n = nxt
    return top, n


def clickable_ancestor(n, limit=8):
    """Tools.clickableAncestor, l.2759-2766."""
    cur = n
    for _ in range(limit):
        if cur is None:
            return None
        if cur.click:
            return cur
        cur = cur.parent
    return None


def scrollable_ancestor(n):
    cur = n
    while cur is not None:
        if cur.scroll:
            return cur
        cur = cur.parent
    return None


def screen_print(windows, width, height):
    """Tools.screenPrint: what is compared before and after an action for NOTHING CHANGED."""
    out = []
    for w in windows:
        if w.type == IME:
            out.append("keyboard\n")
            continue
        if w.type not in (APP, SYSTEM):
            continue
        l, t, r, b = w.rect
        if w.type == SYSTEM and (b - t < height // 5 or r - l < width // 5):
            continue
        if w.root is None:
            if w.type == APP:
                return None
            continue
        out.append("window %s\n" % w.wid)
        for n in w.root.walk():
            out.append("%d,%d,%d,%d%s%s%s%s %s|%s|%s\n" % (
                n.l, n.t, n.r, n.b, " c" if n.checked else "", " s" if n.selected else "",
                " f" if n.focused else "", "" if n.enabled else " d", n.shown_text, n.desc, n.state))
    return "".join(out) if out else None


def visible_texts(windows):
    """Tools.visibleTexts, l.1562-1580: what wait_for looks at."""
    out = []
    for w in windows:
        if w.type not in (APP, SYSTEM) or w.root is None:
            continue
        for n in w.root.walk():
            t, d = n.shown_text, n.desc
            if not empty(t):
                out.append(str(t).strip())
            elif not empty(d):
                out.append(str(d).strip())
    return out
