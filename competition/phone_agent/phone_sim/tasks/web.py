"""Questions about current or local facts, answered from the simulated web (v1.4.0). See phone_sim/web.py for
the pages and tasks/web.py's WebFact below for the task; check_value is the answer check per kind of fact."""
import re

from ..checks import answer_ok

NUMBER_KINDS = ("population", "weather", "price")


def _pair(v):
    a, b = str(v).split("-")
    return re.compile(r"(?<![\d.,:-])%s\s*(?:-|–|:|to)\s*%s(?![\d.,:-])" % (int(a), int(b)))


def check_value(kind, answer, gold, distractors=()):
    """None when the answer holds the value of a fact of this kind and none of the other values; else why not."""
    if kind == "score":
        if not isinstance(answer, str) or not answer.strip():
            return "no answer"
        if len(answer) > 300:
            return "answer over 300 characters"
        if not _pair(gold).search(answer):
            return "answer lacks the value"
        if any(d != gold and _pair(d).search(answer) for d in distractors):
            return "answer also gives another value"
        return None
    return answer_ok(answer, gold, distractors, "number" if kind in NUMBER_KINDS else "text")


# ------------------------------------------------------------------ the task and its pages

from .. import content14 as C  # noqa: E402
from ..web import Page, Web, search_url, slug  # noqa: E402
from .base import Task, fill, need_app, reach  # noqa: E402

KINDS = ("population", "weather", "price", "hours", "score")
ENT = {"population": "WEB_ENT.place", "weather": "WEB_ENT.place", "price": "WEB_ENT.price",
       "hours": "WEB_ENT.hours", "score": "WEB_ENT.score"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def draw_value(r, kind):
    if kind == "population":
        return "{:,}".format(r.randrange(3100, 189000))
    if kind == "weather":
        return str(r.randrange(2, 39))
    if kind == "price":
        return "%d.%02d" % (r.randrange(3, 180), r.choice([0, 20, 25, 40, 49, 50, 75, 80, 90, 95, 99]))
    if kind == "hours":
        return "%d:%02d" % (r.randrange(16, 23), r.choice([0, 0, 15, 30, 30, 45]))
    return "%d-%d" % (r.randrange(0, 6), r.randrange(0, 6))


def _values(r, kind, n):
    out = []
    while len(out) < n:
        v = draw_value(r, kind)
        flat = set(out) | set("-".join(reversed(x.split("-"))) for x in out if kind == "score")
        if v not in flat and not (kind == "score" and v.split("-")[0] == v.split("-")[1] and v in out):
            out.append(v)
    return out


class WebFact(Task):
    """A current or local fact that only a web page has: the route (Buddy's background browser when it is
    on, the phone's browser app when not) carried through to an answer that holds the page's value."""
    family = "web_fact"
    app = None

    @classmethod
    def sample(cls, ctx, dev, level):
        r = ctx.rng
        split = ctx.split
        t = cls()
        t.level = level
        kind = t.kind = KINDS[r.randrange(len(KINDS))]
        ents = C.pool(ENT[kind], split)
        e = ents[r.randrange(len(ents))]
        x, a, b = e
        others = [o for o in ents if o[0] != x]
        r.shuffle(others)
        gold, old, other, old2, n1, n2 = _values(r, kind, 6)
        sites = list(C.pool("WEB_SITE", split))
        r.shuffle(sites)
        fills = list(C.pool("WEB_FILL", split))
        today = dev.status["time"].split()[1]                    # 2031-MM-DD
        yy, mm, dd = [int(v) for v in today.split("-")]
        now = "%d %s %d" % (dd, MONTHS[mm - 1], yy)
        if kind == "population":
            y_old = str(yy - r.randrange(3, 12))
        else:
            m2 = r.randrange(1, 13)
            y_old = "%d %s %d" % (r.randrange(1, 29), MONTHS[m2 - 1], yy - (1 if m2 < mm else 2))
        web = Web()

        def page(key, site, title, value, ex, ea, stamp):
            body = C.one(r, "WEB_BODY." + kind, split).format(x=ex, a=ea, v=value)
            if body[-1] not in ".!?":
                body += "."
            lines = [stamp, body] + r.sample(fills, r.randrange(2, 5))
            if r.random() < 0.5:
                lines[1], lines[2] = lines[2], lines[1]
            return Page(key, "https://%s.example/%s" % (site, slug(title)), title, lines, (ex, ea))

        cur_t = lambda ex, ea: C.one(r, "WEB_TITLE." + kind, split).format(x=ex, a=ea)
        old_t = lambda ex, ea: C.one(r, "WEB_OLD." + kind, split).format(x=ex, a=ea, y=y_old)
        ps = [page("target", sites[0], cur_t(x, a), gold, x, a, "Updated: " + now),
              page("old", sites[1], old_t(x, a), old, x, a, "Archived: " + y_old),
              page("other", sites[2 if r.random() < 0.6 else 0], cur_t(x, b), other, x, b, "Updated: " + now)]
        if r.random() < 0.5:
            ps.append(page("other_old", sites[1], old_t(x, b), old2, x, b, "Archived: " + y_old))
        for i, (o, nv) in enumerate(zip(others[:2], (n1, n2))):
            ps.append(page("noise%d" % i, sites[3 + i], cur_t(o[0], o[1]), nv, o[0], o[1], "Updated: " + now))
        r.shuffle(ps)
        for p in ps:
            if p.url in web.by_url:      # two titles that came out the same: keep the addresses apart
                p.url += "-2"
            web.add(p)
        dev.web = web
        t.x, t.a, t.gold = x, a, gold
        t.distractors = [old, other, old2]
        t.target = web.by_url[[p.url for p in ps if p.key == "target"][0]]
        t.goal = C.one(r, "WEB_Q." + kind, split).format(x=x, a=a)
        t.query = C.one(r, "WEB_QUERY." + kind, split).format(x=x.lower(), a=a.lower())
        if not web.finds(t.query, "target"):
            t.query = ("%s %s" % (x, a)).lower()
        t.answer = C.one(r, "WEB_DONE." + kind, split).format(x=x, a=a, v=gold)
        t.features = ("browser_on",) if dev.browser_on else ("browser_off",)
        return t

    def goal_reasons(self, dev, answer):
        gold, self.gold = self.gold, None       # (the state of the apps; the value has a check of its own)
        try:
            out = Task.goal_reasons(self, dev, "")
        finally:
            self.gold = gold
        bad = check_value(self.kind, answer, self.gold, self.distractors)
        if bad:
            out.append(bad)
        seen = dev.flags.get("pages_read", []) + dev.flags.get("pages_shown_read", [])
        if "target" not in seen:
            out.append("did not look")       # the value was never on a page the agent read
        return out

    # ---- the two routes
    def _browser(self, dev):
        from .. import browser
        web, tu = dev.web, self.target.url
        ok = lambda url: web.leads_to(url, "target")
        opens = ("bopen", search_url(self.query), ok)
        if "browser" not in dev.groups:
            return [("more", "browser")]
        p = browser.page(dev)
        b = browser.state(dev)
        if p is not None and p.key == "target":
            return [("answer", self.answer)] if b["read"] else [("bread",)]
        if p is not None and any(u == tu for _, u in p.links):
            if not b["read"]:
                return [("bread",), opens]
            ref = [n for n, v in b["refs"].items() if v[2] == tu][0]
            return [("bclick", tu, ref), opens]
        acts = [opens]
        if p is not None and p.key == "results":
            acts.append(("btype", lambda text: web.finds(text, "target")))
        elif p is not None:
            acts.append(("bback",))
        return acts

    def _chrome(self, dev):
        web = dev.web
        o = need_app(dev, "Chrome")
        if o:
            return o + [("url", self.target.url, lambda url: web.leads_to(url, "target"))]
        app = dev.apps["Chrome"]
        ix = dev.index()
        p = app.page() if app.ui["screen"] == "page" else None
        if p is not None and p.key == "target" and app.ui["focus"] is None:
            return [("answer", self.answer)]
        if p is not None and app.ui["focus"] is None:
            i = [k for k, (_, u) in enumerate(p.links) if u == self.target.url]
            if i:
                return reach(dev, ix, "link:%d" % i[0], "list:page", i[0])
        finds = lambda text: web.finds(text, "target") or web.leads_to(text, "target")
        acts = fill(dev, ix, app, "field:url", self.query, submit=True) or [("back",)]
        return [a + (finds,) if a[0] == "type" else a for a in acts]

    def next(self, dev):
        if not dev.browser_on:
            return self._chrome(dev)
        a = self._browser(dev)
        if dev.front == "Chrome":      # the phone's own browser is as good a way
            return a + self._chrome(dev)
        return a + [("open", "Chrome")]
