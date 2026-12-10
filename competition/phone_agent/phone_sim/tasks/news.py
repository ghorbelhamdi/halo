"""The news (v1.6.0): "what's happening in the world this week?" answered from a news site's current front page.

Added after the phone's v4 answered that very question by reading the calendar: the training
data had no request for the news at all. The task reuses WebFact's two
routes (Buddy's background browser when it is on, the phone's browser app when not). The web holds the site's
current front page (this week's headlines, "Updated: <today>") and an archived one of months ago with other
headlines; the answer must name at least two of the current headlines and none of the old ones.
"""
import re

from .. import content14 as C14
from .. import content15 as C
from ..web import Page, Web, search_url, slug, toks
from .base import Task
from .web import MONTHS, WebFact

STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "at", "by", "with", "as", "from", "after", "over",
        "new", "its", "is", "are", "be"}


def _key(h):
    return [w for w in toks(h) if w not in STOP]


def names(answer, headline):
    """Does the answer carry this headline: at least 60% of its content words, in any order?"""
    a = set(toks(answer))
    k = _key(headline)
    return bool(k) and sum(1 for w in k if w in a) >= max(2, int(0.6 * len(k) + 0.999))


class WebNews(WebFact):
    family = "web_news"

    @classmethod
    def sample(cls, ctx, dev, level):
        r, split = ctx.rng, ctx.split
        t = cls()
        t.level, t.kind = level, "news"
        heads = C.some(r, "NEWS_HEADLINE", split, 9)
        cur, old = heads[:5], heads[5:9]
        sites = list(C14.pool("WEB_SITE", split))
        r.shuffle(sites)
        fills = list(C14.pool("WEB_FILL", split))
        today = dev.status["time"].split()[1]
        yy, mm, dd = [int(v) for v in today.split("-")]
        now = "%d %s %d" % (dd, MONTHS[mm - 1], yy)
        m2 = (mm - 1 - r.randrange(2, 9)) % 12
        then = "%d %s %d" % (r.randrange(1, 29), MONTHS[m2], yy if m2 < mm - 1 else yy - 1)
        title = C.one(r, "P16.news_title", split)
        words = ("news", "headlines", "top", "stories", "latest", "today", "week", "world", "breaking", "daily")
        web = Web()
        target = Page("target", "https://%s.example/%s" % (sites[0], slug(title)), title,
                      ["Updated: " + now] + ["- " + h for h in cur] + r.sample(fills, 2), words)
        old_title = "%s (%s)" % (C.one(r, "P16.news_title", split), then)
        arch = Page("old", "https://%s.example/archive/%s" % (sites[1], slug(old_title)), old_title,
                    ["Archived: " + then] + ["- " + h for h in old] + r.sample(fills, 2), words)
        ps = [target, arch]
        r.shuffle(ps)
        for p in ps:
            web.add(p)
        dev.web = web
        t.cur, t.old = cur, old
        t.target = target
        t.goal = C.one(r, "P16.news_q", split)
        t.query = C.one(r, "P16.news_query", split)
        if not web.finds(t.query, "target"):
            t.query = "top news this week"
        t.answer = C.one(r, "P16.news_done", split).format(list="; ".join(cur[:3]))
        t.gold, t.distractors = None, []
        t.features = ("browser_on",) if dev.browser_on else ("browser_off",)
        return t

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, "")
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 600:
            out.append("answer over 600 characters")
        n = sum(1 for h in self.cur if names(answer, h))
        if n < 2:
            out.append("answer names %d of this week's headlines, not 2" % n)
        shared = set(w for h in self.cur for w in _key(h))
        a = set(toks(answer))
        for h in self.old:      # an old headline counts by the words it does not share with this week's
            own = [w for w in _key(h) if w not in shared]
            if len(own) >= 2 and sum(1 for w in own if w in a) >= max(2, int(0.6 * len(own) + 0.999)):
                out.append("answer gives an old headline")
                break
        seen = dev.flags.get("pages_read", []) + dev.flags.get("pages_shown_read", [])
        if "target" not in seen:
            out.append("did not look")
        return out


# ---------------------------------------------------------------- v1.7.0: "lookup what is X?"

class WebAbout(WebFact):
    """What a made-up app or project is, from its own page. Added after v6, asked "lookup what is buddy for
    android?", read Buddy's own screen, tapped at it and gave up, while "google search what is buddy for android?"
    went to the web and answered right: the training data had no request to look something up, only questions
    about live facts. The thing is made up, so only the web knows it; a business with the same name is a decoy."""
    family = "web_about"
    answer_only = True     # a question answered from what was read: no "?" in it is a refusal

    @classmethod
    def sample(cls, ctx, dev, level):
        r, split = ctx.rng, ctx.split
        t = cls()
        t.level, t.kind = level, "about"
        name, desc, f1, f2 = [p.strip() for p in C.one(r, "ABOUT_THING", split).split("||")]
        decoy = C.one(r, "ABOUT_DECOY", split)
        fills = list(C14.pool("WEB_FILL", split))
        sites = list(C14.pool("WEB_SITE", split))
        r.shuffle(sites)
        x = name + " for Android" if r.random() < 0.6 else "the %s app" % name
        low = name.lower()
        web = Web()
        target = Page("target", "https://%s.app.example/" % low, "%s - %s" % (name, desc[0].upper() + desc[1:]),
                      ["%s is %s." % (name, desc), f1[0].upper() + f1[1:] + ".", f2[0].upper() + f2[1:] + "."]
                      + r.sample(fills, 1), ("app", "android", "download"))
        other = Page("other", "https://%s.example/%s" % (sites[0], low), "%s | %s" % (name, decoy[0].upper() + decoy[1:]),
                     ["%s is %s." % (name, decoy)] + r.sample(fills, 2))
        ps = [target, other]
        r.shuffle(ps)
        for p in ps:
            web.add(p)
        dev.web = web
        t.target, t.name, t.desc, t.feats, t.decoy = target, name, desc, [f1, f2], decoy
        t.goal = C.one(r, "P17.about_q", split).format(x=x)
        t.query = "what is " + x.replace("the ", "").lower()
        if not web.finds(t.query, "target"):
            t.query = "%s android app" % low
        frames = [f for f in C.pool("P17.about_done", split)
                  if not re.search(r"\b(your|you (visited|were|opened))\b", f, re.I)]
        t.answer = frames[r.randrange(len(frames))].format(x=name, w=desc)
        t.gold, t.distractors = None, []
        t.features = ("browser_on",) if dev.browser_on else ("browser_off",)
        return t

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, "")
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 600:
            out.append("answer over 600 characters")
        right = names(answer, self.desc) or any(names(answer, f) for f in self.feats)
        if not right:
            out.append("answer does not say what %s is" % self.name)
        if names(answer, self.decoy) and not right:
            out.append("answer describes the other %s" % self.name)
        seen = dev.flags.get("pages_read", []) + dev.flags.get("pages_shown_read", [])
        if "target" not in seen:
            out.append("did not look")
        return out


# ---------------------------------------------------------------- v1.7.0: suite web7

TELL_USER = re.compile(r"\byou (can|could|should|may|might) (tap|click|press|open|visit|check|select|scroll)|"
                       r"\b(tap|click|press|select)\b[^.]{0,40}\b(yourself|to see|to view|for more|show all|see all|"
                       r"all results)\b", re.I)


class WebNewsDecoy(WebNews):
    """The news (v1.6.0) on a web closer to the real one: v6 on the phone searched DuckDuckGo, tapped a "more
    results from <site>" link, scrolled to the related searches and answered "Tap 'Show all results'...". Here the
    results page has a News tab, a "More results from <site>" link under each result and related searches, and the
    week's search also finds pages that are not the week's top news (a gossip roundup, a viral listicle, one
    country's page, a newsletter sign-up). The answer gives the front page's headlines; one that tells the user to
    tap something themselves fails."""
    family = "web_news_decoy"

    @classmethod
    def sample(cls, ctx, dev, level):
        r, split = ctx.rng, ctx.split
        t = WebNews.sample.__func__(cls, ctx, dev, level)
        web = dev.web
        sites = list(C14.pool("WEB_SITE", split))
        r.shuffle(sites)
        soft = C.some(r, "NEWS_SOFT_HEADLINE", split, 12)
        words = ("news", "headlines", "top", "stories", "latest", "today", "week", "this", "world")
        t.decoys = []
        for k, title in enumerate(C.some(r, "NEWS_DECOY_TITLE", split, r.randrange(2, 4))):
            heads = soft[k * 4:k * 4 + 4]
            p = Page("decoy%d" % k, "https://%s.example/%s" % (sites[k + 3], slug(title)), title,
                     ["- " + h for h in heads], words)
            t.decoys.append(heads)
            web.pages.insert(r.randrange(len(web.pages) + 1), p)
            web.by_url[p.url] = p
        web.clutter = {"related": C.some(r, "NEWS_RELATED", split, r.randrange(3, 6))}
        if not web.finds(t.query, "target"):
            t.query = "top news this week"
        if not web.finds(t.query, "target"):     # the decoys crowd it out: the front page goes first
            tp = t.target
            web.pages.remove(tp)
            web.pages.insert(0, tp)
        t.family = t.base = "web_news_decoy"
        return t

    def goal_reasons(self, dev, answer):
        out = WebNews.goal_reasons(self, dev, answer)
        if isinstance(answer, str) and TELL_USER.search(answer):
            out.append("answer tells the user to do it")
        if isinstance(answer, str) and any(names(answer, h) for heads in self.decoys for h in heads):
            out.append("answer gives a decoy page's stories")
        return out


class WebLatest(WebFact):
    """"Who won the last <cup> and which year?": v6 answered "Argentina" from memory, and only half the question.
    The cup is made up, so only the web knows; its latest result is this year's or last year's, an archived page
    has the one before. The answer gives both the winner and the year."""
    family = "web_latest"
    answer_only = True

    @classmethod
    def sample(cls, ctx, dev, level):
        r, split = ctx.rng, ctx.split
        t = cls()
        t.level, t.kind = level, "latest"
        cup = C.one(r, "CUP_NAME", split)
        w, old, lose, lose2 = C.some(r, "TEAM_NAME", split, 4)
        yy = int(dev.status["time"].split()[1][:4])
        y = yy - r.randrange(2)
        fills = list(C14.pool("WEB_FILL", split))
        sites = list(C14.pool("WEB_SITE", split))
        r.shuffle(sites)
        words = ("winner", "won", "champion", "champions", "final", "result", "results", "last", "latest", "recent",
                 "who", "year")
        hi = r.randrange(1, 5)
        sc = lambda: "%d-%d" % (hi, r.randrange(0, hi))
        web = Web()
        target = Page("target", "https://%s.example/%s-%d-final" % (sites[0], slug(cup), y),
                      "%s %d final: %s are champions" % (cup, y, w),
                      ["Updated: %d" % y, "%s won the %d %s, beating %s %s in the final." % (w, y, cup, lose, sc())]
                      + r.sample(fills, 2), words)
        arch = Page("old", "https://%s.example/archive/%s-%d" % (sites[1], slug(cup), y - 1),
                    "%s %d: %s lift the trophy" % (cup, y - 1, old),
                    ["Archived", "%s won the %d %s against %s." % (old, y - 1, cup, lose2)] + r.sample(fills, 1), words)
        ps = [target, arch]
        r.shuffle(ps)
        for p in ps:
            web.add(p)
        dev.web = web
        t.target, t.cup, t.winner, t.year, t.old = target, cup, w, y, old
        t.goal = C.one(r, "P17.latest_q", split).format(c=cup)
        t.query = "%s winner %d" % (cup.lower(), y) if r.random() < 0.3 else "%s winner" % cup.lower()
        if not web.finds(t.query, "target"):
            t.query = "%s final" % cup.lower()
        t.answer = C.one(r, "P17.latest_done", split).format(c=cup, w=w, y=y)
        t.gold, t.distractors = None, []
        t.features = ("browser_on",) if dev.browser_on else ("browser_off",)
        return t

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, "")
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 400:
            out.append("answer over 400 characters")
        a = " ".join(toks(answer))
        if " ".join(toks(self.winner)) not in a:
            out.append("answer lacks the winner")
            if " ".join(toks(self.old)) in a:
                out.append("answer gives the one before")
        if not re.search(r"(?<!\d)%d(?!\d)" % self.year, answer):
            out.append("answer lacks the year")
        seen = dev.flags.get("pages_read", []) + dev.flags.get("pages_shown_read", [])
        if "target" not in seen:
            out.append("did not look")
        return out
