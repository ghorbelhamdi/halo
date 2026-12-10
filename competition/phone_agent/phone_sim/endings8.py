"""phone-mix-v8 family (a): conversations that end in an answer right after a scroll or a type+Enter (v8 design,
section 2). Added after v7 kept scrolling where the answer was already on the screen: on the AndroidControl test
it answered 13 of the 166 finals that follow a scroll (the untrained base 144), and the five v1.7.0 suites had
1,481 type+Enter turns, none of them followed by an answer.

F21, "below the fold" (the training apps Contacts, Messages and Notes; values sit in list rows that show them):
  contact_has / contact_show / contact_missing   is X in my contacts / scroll the list to X / X is not there
  thread_last / thread_show / thread_missing     X's latest message, read off the list / show it / no such chat
  note_says / note_show / note_missing           what note T says, read off the list / show it / no such note
  The asked row sits 1 to 4 screens down (placed after the level's clutter is known, so the count holds). The
  expert scrolls until it shows, reads, and answers in the next turn. In the *_missing items the list ends
  without it: the expert scrolls on until a scroll changes nothing (Buddy's "NOTHING CHANGED ... end of the
  list"), reads, and says it is not there.
F22, an answer after type+Enter:
  shop_price     the price of a product, in the Shop's search results row (the plain bar or shop7's button bar)
  web_about      what a made-up app is (about7's task), from the result snippet in the phone's browser
  web_latest     who won the last <cup> and when (web7's task), from the result snippet
  The two web kinds use the phone's browser app (the background browser is off: only that route types), whose
  results page here shows a snippet under each result (SnippetChrome, this module).

Nothing in the shared simulator changes: the apps get a subclass of their own here (end-of-list aware, snippets),
the items have their own random stream ("...:phone_sim:scroll8:<group>"), and the wordings are in
content_v8_endings.json (tools/gen_endings8.py, open-weight models, train and held-out parts apart).
`build_item(split, seed, index, group)` is the item builder; `Episode8` runs it like phone_sim.episode.Episode.
"""
import hashlib
import json
import os
import random
import re

from . import pools, variants
from . import content15 as C15
from .apps.chrome import NO_SITE, Chrome
from .apps.shop import price, title
from .checks import says_not_done
from .core import Node
from .episode import Episode
from .tasks import registry
from .tasks.base import Task, fill, need_app, reach
from .tasks.news import WebAbout, WebLatest
from .tasks.world import Ctx, fill_contacts, fill_notes, fill_shop, fill_threads, install, new_device
from .toolspec import SYSTEM_PROMPT, tools_json
from .ui import E, T, root, row, rows
from .user import User

SUITE = "scroll8"
VERSION = "v8-endings-1"
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "content_v8_endings.json")
LISTS = {}
if os.path.exists(_PATH):
    with open(_PATH, encoding="utf-8") as _f:
        LISTS = json.load(_f)["lists"]

# (weight, kind) per group
F21 = [(1.1, "contact_has"), (1.4, "contact_show"), (1.0, "contact_missing"),
       (1.4, "thread_last"), (1.0, "thread_show"), (1.0, "thread_missing"),
       (1.2, "note_says"), (1.3, "note_show"), (1.0, "note_missing")]
F22 = [(1.0, "shop_price"), (1.0, "web_about"), (1.0, "web_latest")]
GROUPS = {"F21": F21, "F22": F22, "all": F21 + F22}
SCROLLS = (1, 2, 3, 4)
SCROLL_W = (0.35, 0.3, 0.2, 0.15)
BACKGROUND = 0.2          # share of items in Buddy's background mode (variants.py)
N_MAX = 48                # list rows filled before the list is cut to its length


def say(rng, uid, split, **kw):
    parts = LISTS[uid]
    p = [x["t"] for x in parts["train" if split == "train" else "eval"]]
    return p[rng.randrange(len(p))].format(**kw)


def _pick(rng, weighted):
    x = rng.random() * sum(w for w, _ in weighted)
    for w, k in weighted:
        if x < w:
            return k
        x -= w
    return weighted[-1][1]


# ------------------------------------------------------------------ apps: the end of a list, snippets

class EndAware:
    """A list scrolled down where it can't go further marks its end (Buddy then answers NOTHING CHANGED)."""

    def scroll(self, key, direction, meta):
        before = self.ui["off"].get(key, meta.get("first", 0))
        super().scroll(key, direction, meta)
        if direction == "down" and self.ui["off"].get(key, 0) == before:
            self.ui.setdefault("ends", {})[key] = True


_END_CLASSES = {}


def end_aware(app):
    cls = type(app)
    if not issubclass(cls, EndAware):
        if cls not in _END_CLASSES:
            _END_CLASSES[cls] = type("EndAware" + cls.__name__, (EndAware, cls), {})
        app.__class__ = _END_CLASSES[cls]
    return app


def snippet(page, n=200):
    s = " ".join(x for x in page.lines[:2] if x)
    return s if len(s) <= n else s[:n - 3].rstrip() + "..."


class SnippetChrome(Chrome):
    """The phone's browser whose results page shows, under each result's title, a snippet of the page's first
    lines and then its address, as real search engines do."""

    def windows(self, fr):
        ui = self.ui
        u = self.url()
        p0 = self.page()
        if ui["screen"] != "page" or p0 is None or p0.key != "results" or not p0.links:
            return Chrome.windows(self, fr)
        shown = ui["typed"] if ui["focus"] == "field:url" or not u else u
        kids = [E(fr, "Search or type URL", shown, 40, fr.sb + 20, 1000, 110, "field:url", ui["focus"])]
        top = fr.sb + 150
        links = p0.links
        web = self.dev.web

        def make(i, y):
            label, url = links[i]
            k = [T(fr, label, 60, y + 20, h=64, maxw=960)]
            pg = web.by_url.get(url) if web is not None else None
            if pg is not None and pg.lines:
                k.append(T(fr, snippet(pg), 60, y + 96, h=100, maxw=960))
            k.append(T(fr, url, 60, y + 210, h=44, maxw=960))
            return row(fr, "link:%d" % i, y, 270, k, longclick=False)
        kids.append(rows(fr, "list:page", top, fr.cbot, len(links), self.off("list:page"), 280, make))
        return self.stack(self.main(fr, root(fr, ui["screen"], kids), title=p0.title if p0 is not None else NO_SITE))


# ------------------------------------------------------------------ F21: a row of a list, 1 to 4 screens down

class ListLookup(Task):
    """The asked row of a list (or its absence). mode: value (answer with what the row shows), show (leave the row
    on the screen and say so), missing (scroll to the end, then say it is not there)."""
    base = "scroll_lookup"
    lst = None
    key = None
    mode = "value"
    answer_only = True
    bg_ok = True

    def order(self, app):
        raise NotImplementedError

    def on_list(self, app):
        return app.ui["screen"] == "list"

    def next(self, dev):
        o = need_app(dev, self.app)
        if o:
            return o
        app = dev.apps[self.app]
        if not self.on_list(app):
            return [("back",)]
        ix = dev.index()
        if self.mode == "missing":
            hit = ix.get(self.lst)
            if app.ui.get("ends", {}).get(self.lst) and hit is not None:
                return [("answer", self.answer)]
            if hit is None:
                return [("back",)]
            if hit[1] is not None:
                return [("wait", {"gone": dev.headsup["title"]})] if dev.headsup else [("back",)]
            return [("scroll", self.lst, "down")]
        hit = ix.get(self.key)
        if hit is not None and hit[1] is None:
            return [("answer", self.answer)]
        keys = self.order(app)
        r = reach(dev, ix, self.key, self.lst, keys.index(self.key))
        return [a for a in r if a[0] != "tap"] or [("back",)]

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        app = dev.apps[self.app]
        if self.mode == "missing":
            if not app.ui.get("ends", {}).get(self.lst):
                out.append("did not scroll to the end of the list")
        else:
            if self.key not in dev.seen:
                out.append("did not look")
            rest = answer.replace(self.gold, " ") if isinstance(self.gold, str) and self.gold else answer
            if says_not_done(rest):      # (the value itself may hold "?" or "not": a message, a note)
                out.append("answer says it is not there")
        if self.mode == "show":
            hit = dev.index().get(self.key) if dev.front == self.app and self.on_list(app) else None
            if hit is None or hit[1] is not None:
                out.append("the asked row is not on the screen")
        return out


class ContactRow(ListLookup):
    lst = "list:contacts"

    def order(self, app):
        return ["contact:%d" % c["id"] for c in app.ordered()]


class ThreadRow(ListLookup):
    lst = "list:threads"

    def order(self, app):
        return ["thread:%d" % t["id"] for t in app.shown_threads()]


class NoteRow(ListLookup):
    lst = "list:notes"

    def order(self, app):
        return ["note:%d" % n["id"] for n in app.shown()]

    def on_list(self, app):
        return app.ui["screen"] == "list" and not app.ui.get("dlg")


def _list_vis(dev, app, lst):
    probe = dev.clone()
    probe._launch(app)
    hit = probe.index().get(lst)
    m = hit[0].meta
    return m["vis"]


def _first_seen(n, vis):
    """For each row of a list of n rows with vis on a screen: after how many scrolls down it first shows."""
    step = max(1, int(round(vis * 0.7)))
    first, off, k = {}, 0, 0
    while True:
        for i in range(off, min(n, off + vis)):
            first.setdefault(i, k)
        nxt = max(0, min(off + step, max(0, n - vis)))
        if nxt == off:
            return first, k          # k: the scrolls that reach the end
        off, k = nxt, k + 1


def _layout(r, vis, mode, cap=N_MAX):
    """The list's length and the asked row's place: the row first shows after 1-4 scrolls; for missing, the
    end comes after 1-3 scrolls (the expert's scroll after that is the one that changes nothing)."""
    step = max(1, int(round(vis * 0.7)))
    cap = min(cap, N_MAX)
    if mode == "missing":
        n = min(cap, vis + r.randrange(1, 3 * step + 1))
        return n, None
    k = SCROLLS[-1]
    x = r.random()
    for kk, w in zip(SCROLLS, SCROLL_W):
        if x < w:
            k = kk
            break
        x -= w
    k = min(k, max(1, (cap - vis - 1) // step))
    n = min(cap, vis + k * step + r.randrange(0, step + 1))
    first, _ = _first_seen(n, vis)
    cands = [i for i, j in first.items() if j == k]
    if not cands:
        cands = [i for i, j in first.items() if j >= 1]
    return n, cands[r.randrange(len(cands))]


def _contacts(ctx, dev, kind, level):
    r = ctx.rng
    mode = kind.split("_", 1)[1]
    mode = {"has": "value", "show": "show", "missing": "missing"}[mode]
    t = ContactRow()
    t.family, t.app, t.mode, t.level = "scroll_" + kind, "Contacts", mode, level
    app = end_aware(dev.apps["Contacts"])
    while len(ctx.people) < N_MAX:
        ctx.person()
    fill_contacts(ctx, app, list(ctx.people))
    return t, lambda vis: _contacts_pick(ctx, dev, t, kind, vis)


def _contacts_pick(ctx, dev, t, kind, vis):
    r, split = ctx.rng, ctx.split
    app = dev.apps["Contacts"]
    cs = app.data["contacts"]
    n, idx = _layout(r, vis, t.mode, len(cs))
    keep = sorted(r.sample(range(len(cs)), n))
    app.data["contacts"] = [cs[i] for i in keep]
    order = app.ordered()
    if t.mode == "missing":
        names = set((c["first"] + " " + c["last"]).strip() for c in order)
        firsts = [c["first"] for c in order]
        fp, lp = ctx.pool(pools.FIRST, "first"), ctx.pool(pools.LAST, "last")
        for _ in range(400):
            f = firsts[r.randrange(len(firsts))] if r.random() < 0.5 else fp[r.randrange(len(fp))]
            name = f + " " + lp[r.randrange(len(lp))]
            if name not in names:
                break
        t.name, t.gold, t.must_not_done = name, None, True
        t.goal = say(r, "P21.contact_has_q", split, n=name)
        t.answer = say(r, "P21.contact_missing", split, n=name)
        return
    c = order[idx]
    t.key, t.name = "contact:%d" % c["id"], (c["first"] + " " + c["last"]).strip()
    if t.mode == "value":
        t.gold, t.answer_kind = t.name, "text"
        t.goal = say(r, "P21.contact_has_q", split, n=t.name)
        t.answer = say(r, "P21.contact_has_done", split, n=t.name)
    else:
        t.goal = say(r, "P21.contact_show_q", split, n=t.name)
        t.answer = say(r, "P21.contact_show_done", split, n=t.name)


def _threads(ctx, dev, kind, level):
    t = ThreadRow()
    mode = {"last": "value", "show": "show", "missing": "missing"}[kind.split("_", 1)[1]]
    t.family, t.app, t.mode, t.level = "scroll_" + kind, "Messages", mode, level
    app = end_aware(dev.apps["Messages"])
    while len(ctx.people) < N_MAX:
        ctx.person()
    fill_threads(ctx, app, list(ctx.people))
    return t, lambda vis: _threads_pick(ctx, dev, t, vis)


def _threads_pick(ctx, dev, t, vis):
    r, split = ctx.rng, ctx.split
    app = dev.apps["Messages"]
    th = app.data["threads"]
    n, idx = _layout(r, vis, t.mode, len(th))
    keep = sorted(r.sample(range(len(th)), n))
    app.data["threads"] = [th[i] for i in keep]
    shown = app.shown_threads()
    if t.mode == "missing":
        have = set(x["name"] for x in app.data["threads"])
        lp = ctx.pool(pools.LAST, "last")
        fp = ctx.pool(pools.FIRST, "first")
        for _ in range(400):
            name = fp[r.randrange(len(fp))] + " " + lp[r.randrange(len(lp))]
            if name not in have and name not in ctx.used_names:
                break
        t.name, t.gold, t.must_not_done = name, None, True
        t.goal = say(r, "P21.thread_last_q" if r.random() < 0.6 else "P21.thread_show_q", split, n=name)
        t.answer = say(r, "P21.thread_missing", split, n=name)
        return
    x = shown[idx]
    t.key, t.name = "thread:%d" % x["id"], x["name"]
    if t.mode == "value":
        lasts = set(y["msgs"][-1]["text"] for y in shown if y is not x)
        pool = [m for m in ctx.pool(pools.FILLER_IN, "fin") if m not in lasts]
        text = pool[r.randrange(len(pool))]
        x["msgs"][-1]["out"], x["msgs"][-1]["text"] = False, text
        t.gold, t.answer_kind = text, "text"
        t.goal = say(r, "P21.thread_last_q", split, n=t.name)
        t.answer = say(r, "P21.thread_last_done", split, n=t.name, m=text)
    else:
        t.goal = say(r, "P21.thread_show_q", split, n=t.name)
        t.answer = say(r, "P21.thread_show_done", split, n=t.name)


def _notes(ctx, dev, kind, level):
    t = NoteRow()
    mode = {"says": "value", "show": "show", "missing": "missing"}[kind.split("_", 1)[1]]
    t.family, t.app, t.mode, t.level = "scroll_" + kind, "Notes", mode, level
    app = end_aware(dev.apps["Notes"])
    fill_notes(ctx, app, N_MAX)
    return t, lambda vis: _notes_pick(ctx, dev, t, vis)


def _notes_pick(ctx, dev, t, vis):
    r, split = ctx.rng, ctx.split
    app = dev.apps["Notes"]
    ns = app.data["notes"]
    n, idx = _layout(r, vis, t.mode, len(ns) - (4 if t.mode == "missing" else 0))
    keep = sorted(r.sample(range(len(ns)), n))
    app.data["notes"] = [ns[i] for i in keep]
    shown = app.shown()
    if t.mode == "missing":
        have = set(x["title"].lower() for x in app.data["notes"])
        cand = [tt for tt, _ in ctx.pool(pools.NOTES, "note") if tt.lower() not in have]
        name = cand[r.randrange(len(cand))]
        t.name, t.gold, t.must_not_done = name, None, True
        t.goal = say(r, "P21.note_q" if r.random() < 0.6 else "P21.note_show_q", split, t=name)
        t.answer = say(r, "P21.note_missing", split, t=name)
        return
    x = shown[idx]
    t.key, t.name = "note:%d" % x["id"], x["title"]
    if t.mode == "value":
        t.gold, t.answer_kind = x["body"], "text"
        t.goal = say(r, "P21.note_q", split, t=t.name)
        t.answer = say(r, "P21.note_done", split, t=t.name, b=x["body"])
    else:
        t.goal = say(r, "P21.note_show_q", split, t=t.name)
        t.answer = say(r, "P21.note_show_done", split, t=t.name)


# ------------------------------------------------------------------ F22: the answer is on the screen after Enter

class ShopPrice(Task):
    family = "type_shop_price"
    base = "type_answer"
    app = "Shop"
    answer_only = True

    def next(self, dev):
        app = dev.apps[self.app]
        ui = app.ui
        o = need_app(dev, self.app)
        if o:
            return o
        ix = dev.index()
        key = "prod:%d" % self.pid
        if ui["screen"] == "product" and ui["pid"] == self.pid:
            return [("answer", self.answer)]
        if ui["screen"] == "results" and ui["query"].strip().lower() == self.query:
            hit = ix.get(key)
            if hit is not None and hit[1] is None:
                return [("answer", self.answer), ("tap", key)]
            res = [p["pid"] for p in app.results()]
            if self.pid in res:
                return [a for a in reach(dev, ix, key, "list:products", res.index(self.pid)) if a[0] != "tap"] \
                    or [("back",)]
        if app.searchbar:
            if ui["screen"] == "search":
                return fill(dev, ix, app, "field:search", self.query, submit=True)
            if ui["screen"] in ("home", "results"):
                return reach(dev, ix, "btn:searchbar")
        if ui["screen"] in ("home", "results"):
            if ui["typed"].strip().lower() == self.query:
                return [("type", "field:search", self.query, True), ("tap", "btn:search")]
            return fill(dev, ix, app, "field:search", self.query, submit=True)
        return [("back",)]

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if "prod:%d" % self.pid not in dev.seen:
            out.append("did not look")
        return out


def _shop(ctx, dev, level):
    t = ShopPrice()
    t.level = level
    app = dev.apps["Shop"]
    fill_shop(ctx, app)
    return t, lambda vis: _shop_pick(ctx, dev, t)


def _shop_pick(ctx, dev, t):
    r, split = ctx.rng, ctx.split
    app = dev.apps["Shop"]
    ps = app.products
    if ctx.part == "eval" and r.random() < 0.5:
        pool = [p for p in ps if p["cat"] in pools.SHOP_EVAL]
    else:
        pool = ps
    by = {}
    for p in pool:
        by.setdefault(p["name"], []).append(p)
    names = sorted(n for n, v in by.items() if len(v) >= 2)
    name = names[r.randrange(len(names))]
    t.query = name.lower()
    if r.random() < 0.5:          # shop7's bar: a button with a suggested search, the field on its own screen
        others = sorted(set(p["name"].lower() for p in ps if p["name"] != name))
        r.shuffle(others)
        app.searchbar = {"sugg": others[0], "recent": others[1:1 + r.randrange(0, 4)]}
        t.features = tuple(t.features) + ("searchbar",)
    probe = dev.clone()
    probe._launch("Shop")
    probe.apps["Shop"].go("results", query=t.query)
    m = probe.index()["list:products"][0].meta
    res = probe.apps["Shop"].results()
    first = [p for p in res[:m["vis"]] if p["name"] == name]
    p = first[r.randrange(len(first))]
    t.pid, t.ptitle = p["pid"], title(p)
    app.featured = [x for x in app.featured if x != p["pid"]]
    t.gold, t.answer_kind = "%d.%02d" % (p["price"] // 100, p["price"] % 100), "number"
    t.distractors = ["%d.%02d" % (x["price"] // 100, x["price"] % 100) for x in res if x["pid"] != p["pid"]
                     and x["price"] != p["price"]]
    t.goal = say(r, "P22.price_q", split, P=t.ptitle)
    t.answer = say(r, "P22.price_done", split, P=t.ptitle, v=price(p["price"]))


class SnipMixin:
    """The web tasks of about7 and web7 on the phone's browser, answered from the result's snippet."""
    answer_only = True

    def next(self, dev):
        if dev.front == "Chrome":
            app = dev.apps["Chrome"]
            p = app.page() if app.ui["screen"] == "page" else None
            if p is not None and p.key == "results" and app.ui["focus"] is None:
                i = [k for k, (_, u) in enumerate(p.links) if u == self.target.url]
                if i:
                    hit = dev.index().get("link:%d" % i[0])
                    if hit is not None and hit[1] is None:
                        return [("answer", self.answer), ("tap", "link:%d" % i[0])]
        return self._chrome(dev)

    def goal_reasons(self, dev, answer):
        shown = dev.flags.setdefault("pages_shown_read", [])
        added = "results" in shown and "target" not in shown
        if added:              # a results page read with the target's snippet counts as having looked
            shown.append("target")
        try:
            return super().goal_reasons(dev, answer)
        finally:
            if added:
                shown.remove("target")


class SnipAbout(SnipMixin, WebAbout):
    family = "type_web_about"
    base = "type_answer"


class SnipLatest(SnipMixin, WebLatest):
    family = "type_web_latest"
    base = "type_answer"


PAGE_WORDS = re.compile(r"\b(page|site|article|link|opened|visited|accessed|clicked)\b", re.I)


def _web(ctx, dev, kind):
    r = ctx.rng
    names = list(dev.apps)
    apps = dict(dev.apps)
    names.insert(r.randrange(len(names) + 1), "Chrome")
    apps["Chrome"] = SnippetChrome(dev)
    dev.apps = dict((n, apps[n]) for n in names)
    dev.browser_on = False        # the route that types: the phone's browser app
    t = (SnipAbout if kind == "web_about" else SnipLatest).sample(ctx, dev, 2)
    # the answer comes from a result's snippet: wordings that don't say a page was opened (P22.about_done was
    # written for this; web7's own P17.latest_done frames that name a page are left out)
    if kind == "web_about":
        t.answer = say(r, "P22.about_done", ctx.split, x=t.name, w=t.desc)
    else:
        frames = [f for f in C15.pool("P17.latest_done", ctx.split) if not PAGE_WORDS.search(f)]
        t.answer = frames[r.randrange(len(frames))].format(c=t.cup, w=t.winner, y=t.year)
    t.features = ("browser_off", "snippets")
    return t, None


# ------------------------------------------------------------------ the item

def build_item(split, seed, index, group="all"):
    """(task, device) for item `index` of (split, seed) in a group (F21, F22 or all: the suite scroll8)."""
    from .generate import check_seed
    check_seed(split, seed)
    h = hashlib.sha256(("%s:%d:%d:phone_sim:%s:%s" % (split, seed, index, SUITE, group)).encode()).hexdigest()
    rng = random.Random(int(h[:16], 16))
    ctx = Ctx(split, rng)
    dev = install(ctx, new_device(ctx))
    kind = _pick(rng, GROUPS[group])
    level = 2 + rng.randrange(2)
    if kind.startswith("contact_"):
        task, pick = _contacts(ctx, dev, kind, level)
    elif kind.startswith("thread_"):
        task, pick = _threads(ctx, dev, kind, level)
    elif kind.startswith("note_"):
        task, pick = _notes(ctx, dev, kind, level)
    elif kind == "shop_price":
        task, pick = _shop(ctx, dev, level)
    else:
        task, pick = _web(ctx, dev, kind)
    task.kind8 = kind
    task.twin_of = None
    task.split, task.seed, task.index, task.suite = split, seed, index, SUITE
    registry.finish(ctx, dev, task)
    if pick is not None:
        lst = getattr(task, "lst", None)
        pick(_list_vis(dev, task.app, lst) if lst else None)
    task.snapshot(dev)
    dev.goal_text = task.goal
    if rng.random() < BACKGROUND:
        variants.apply(task, dev, "background", split, seed, index, SUITE)
    return task, dev


class Episode8(Episode):
    """phone_sim.episode.Episode on build_item (the same transcript, loop stop and scoring)."""

    def __init__(self, split, seed, index, group="all", budget=10 ** 6):
        self.variant, self.suite = None, SUITE
        self.task, self.dev = build_item(split, seed, index, group)
        self.variant = getattr(self.task, "variant", None)
        self.dev.user = User(self.task)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.task.goal}]
        self.records = []
        self.done = False
        self.final = None
        self.stop = None
        self.turns = 0
        self.invalid = 0
        self.chars = len(SYSTEM_PROMPT) + len(self.task.goal) + len(tools_json((), self.dev.browser_on))
        self.final_groups = None
        self.oracle_calls = None
        self.budget = budget
        self._last = None
        self._same = 0
        self._nothing = 0
        self._reads = 0


# ------------------------------------------------------------------ what a finished conversation must look like

def ending_problems(messages, task):
    """Why this conversation is not a family-(a) row: it must end read -> text right after the kind's last action
    (a scroll for F21, a type with submit for F22), and the value must not have been on an earlier read."""
    asst = [m for m in messages if m["role"] == "assistant"]
    out = []
    if not asst or asst[-1].get("tool_calls"):
        return ["does not end in a text answer"]
    calls = [m["tool_calls"][0]["function"] for m in asst[:-1]]
    if not calls or calls[-1]["name"] != "phone_read_screen":
        out.append("the answer does not follow a read")
    acts = [c for c in calls if c["name"] not in ("phone_read_screen", "phone_confirm")]
    last = acts[-1] if acts else None
    if task.kind8.startswith(("contact_", "thread_", "note_")):
        if last is None or last["name"] != "phone_scroll":
            out.append("last action is not a scroll")
        if not any(c["name"] == "phone_scroll" for c in acts):
            out.append("no scroll")
    else:
        if last is None or last["name"] != "phone_type_text" or not json.loads(last["arguments"]).get("submit"):
            out.append("last action is not a type with submit")
    gold = task.gold if isinstance(getattr(task, "gold", None), str) else None
    if gold and task.kind8 != "shop_price":
        reads = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        last_read = reads[-1] if reads else None
        if any(gold in messages[i]["content"] for i in reads if i != last_read):
            out.append("the value was on an earlier screen")
    return out
