"""A tiny layout kit. Apps place widgets in design units (a 1080-wide screen); Frame scales them to pixels."""
from .core import APP, Node, Window


class Frame:
    """Screen geometry for one build of the windows. Design units: width 1080, height H / scale."""

    def __init__(self, W, H, clutter=None, kb=False):
        self.W, self.H = W, H
        self.s = W / 1080.0
        self.dh = int(H / self.s)          # design height
        self.sb = 84                       # status bar
        self.kb = kb
        self.kb_top = int(self.dh * 0.62)  # the keyboard's top edge when open
        c = clutter or {}
        self.clutter = c
        self.dense = bool(c.get("dense"))
        # content top: below the toolbar and the clutter's chips and shortcut strip
        self.ctop = self.sb + 132 + (104 if c.get("chips") else 0) + (176 if c.get("strip") else 0)
        # content bottom: above the clutter's bottom bar and banner
        self.cbot = self.dh - 60 - (150 if c.get("nav") else 0) - (200 if c.get("banner") else 0)

    def rect(self, x, y, w, h):
        s = self.s
        return (int(x * s), int(y * s), int((x + w) * s), int((y + h) * s))


def text_w(text, per=23, pad=12):
    return len(str(text)) * per + pad


def T(fr, text, x, y, w=None, h=56, cls="TextView", maxw=None, **kw):
    """A text label; its width follows the text, as on a real screen."""
    if w is None:
        w = min(text_w(text), maxw if maxw else 1080 - x - 40)
    return Node(cls, text, fr.rect(x, y, w, h), **kw)


def B(fr, text, x, y, w, h, key, cls="Button", **kw):
    return Node(cls, text, fr.rect(x, y, w, h), click=True, key=key, **kw)


def IB(fr, desc, x, y, key, size=96, cls="ImageButton", **kw):
    return Node(cls, None, fr.rect(x, y, size, size), desc=desc, click=True, key=key, **kw)


def E(fr, hint, value, x, y, w, h, key, focus, **kw):
    return Node("EditText", None, fr.rect(x, y, w, h), hint=hint, value=value or "", edit=True, click=True,
                key=key, focused=(focus == key), **kw)


def toolbar(fr, title, up=False, actions=()):
    """Title row under the status bar. actions: (desc, key) icon buttons from the right."""
    y = fr.sb
    out = []
    if up:
        out.append(IB(fr, "Navigate up", 12, y + 18, "nav:up"))
    out.append(T(fr, title, 132 if up else 48, y + 34, h=64, heading=True, maxw=620))
    x = 1080 - 108
    for desc, key in actions:
        out.append(IB(fr, desc, x, y + 18, key))
        x -= 108
    return out


def rows(fr, key, top, bottom, n_items, offset, row_h, make, cls="RecyclerView"):
    """A scrollable list showing the rows that fit; make(i, y) builds row i at design y."""
    vis = max(1, (bottom - top) // row_h)
    offset = max(0, min(offset, max(0, n_items - vis)))
    last = min(n_items, offset + vis)
    lst = Node(cls, None, fr.rect(0, top, 1080, bottom - top), scroll=True, key=key,
               meta={"first": offset, "last": last - 1, "n": n_items, "vis": vis})
    y = top
    for i in range(offset, last):
        lst.add(make(i, y))
        y += row_h
    return lst


def row(fr, key, y, h, kids, longclick=True, cls="LinearLayout", **kw):
    return Node(cls, None, fr.rect(0, y, 1080, h), click=True, longclick=longclick, key=key, kids=kids, **kw)


def root(fr, screen, kids):
    return Node("FrameLayout", None, fr.rect(0, 0, 1080, fr.dh), key="screen:" + screen, kids=kids)


def dialog(fr, pkg, title, lines, buttons, layer=12, y=None, extra=None):
    """A dialog window in the middle of the screen. buttons: (text, key)."""
    h = 200 + 70 * len(lines) + 150 + (extra[1] if extra else 0)
    y0 = (fr.dh - h) // 2 if y is None else y
    kids = [T(fr, title, 150, y0 + 48, h=64, maxw=760)]
    yy = y0 + 140
    for ln in lines:
        kids.append(T(fr, ln, 150, yy, maxw=780))
        yy += 70
    if extra:
        for n in extra[0](yy):
            kids.append(n)
        yy += extra[1]
    x = 960
    for text, key in reversed(buttons):
        w = text_w(text, 26, 60)
        x -= w
        kids.append(B(fr, text, x, yy + 30, w, 110, key))
        x -= 24
    r = Node("FrameLayout", None, fr.rect(100, y0, 880, h), key="dialog:" + title, kids=kids)
    return Window(APP, pkg, r, fr.rect(100, y0, 880, h), layer, title=title, active=True)
