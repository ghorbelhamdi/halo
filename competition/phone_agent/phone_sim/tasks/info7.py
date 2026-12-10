"""v1.7.0, suite "info7": the phone's own details and the calendar over a span of days.

From the phone's v6 tests: "What Android version is this?" took 10 calls and answered with a build number
(the maker's own system version), and "my appointments this month" read today only. Buddy 2.7.x's device_status now ends with a Device
line (name, model, Android version, build), and calendar_events reads up to 31 days.
"""
import datetime
import re

from .. import content15 as C
from .base import Task
from .clock import MONTHS, CALENDARS, _Clock, say_none, spoken
from ..checks import canon, tokens


class DeviceInfo(Task):
    family = "device_info"
    answer_only = True     # a question answered from what was read: no "?" in it is a refusal

    @classmethod
    def sample(cls, ctx, dev, level):
        r, s = ctx.rng, ctx.split
        t = cls()
        t.level, t.app = level, None
        d = dev.status["device"]
        kinds = ["android", "android", "model"] + (["name"] if d["name"] else [])
        t.kind = kinds[r.randrange(len(kinds))]
        t.family = t.base = "device_" + t.kind
        t.goal = C.one(r, "P17.dev_" + t.kind, s)
        if t.kind == "android":
            v = d["android"]
        elif t.kind == "model":
            v = "%s %s" % (d["maker"][0].upper() + d["maker"][1:], d["model"])
        else:
            v = d["name"]
        t.value = v if t.kind != "model" else d["model"]
        t.answer = C.one(r, "P17.dev_%s_done" % t.kind, s).format(v=v)
        t.features = ("named",) if d["name"] else ()
        return t

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 300:
            out.append("answer over 300 characters")
        if not dev.flags.get("status"):
            out.append("device status not read")
        if self.kind == "android":
            if not re.search(r"(?<![\d.])%s(?!\d|\.\d)" % re.escape(self.value), answer):
                out.append("answer lacks the Android version")
        elif canon(self.value) not in canon(answer):
            out.append("answer lacks the %s" % self.kind)
        return out

    def next(self, dev):
        if dev.flags.get("status"):
            return [("answer", self.answer)]
        return [("status",)]


# (as the request says it, as the answer names it, the span's rule)
RANGES = [("this week", "this week", "week"), ("this week", "this week", "week"),
          ("in the next 7 days", "the next 7 days", 7), ("over the next week", "the next week", 7),
("in the next two weeks", "the next two weeks", 14),
          ("this month", "this month", "month"), ("for the rest of the month", "the rest of the month", "month"),
          ("next week", "next week", "next_week")]
NONE = re.compile(r"\bno (activity|entries|events)\b", re.I)


def frame(r, uid, split):
    """An answer wording that reads right with any span ("On this month" does not)."""
    p = [x for x in C.pool(uid, split) if not re.search(r"\b[Oo]n \{range\}", x)]
    return p[r.randrange(len(p))]


def span(today, rule):
    if rule == "week":
        return today, today + datetime.timedelta(days=6 - today.weekday())
    if rule == "next_week":
        mon = today + datetime.timedelta(days=7 - today.weekday())
        return mon, mon + datetime.timedelta(days=6)
    if rule == "month":
        nxt = datetime.date(today.year + today.month // 12, today.month % 12 + 1, 1)
        return today, nxt - datetime.timedelta(days=1)
    return today, today + datetime.timedelta(days=rule - 1)


class CalRange(_Clock):
    family = "cal_range"
    answer_only = True     # a question answered from what was read: no "?" in it is a refusal

    def __init__(self):
        _Clock.__init__(self)
        self.group = "info"

    @classmethod
    def sample(cls, ctx, dev, level):
        r, s = ctx.rng, ctx.split
        t = cls()
        t.level = level
        today = datetime.date(2031, 1, 1) + datetime.timedelta(days=r.randrange(365))
        hm = dev.status.get("time", "Monday 2031-01-06 09:00").split()[-1]
        dev.status["time"] = "%s %s %s" % (today.strftime("%A"), today.isoformat(), hm)
        said, noun, rule = RANGES[r.randrange(len(RANGES))]
        t.said, t.rule = said, rule
        t.first, t.last = span(today, rule)
        titles = []
        for x in C.some(r, "EVENT", s, 60):
            if not any(x.lower() in u.lower() or u.lower() in x.lower() for u in titles):
                titles.append(x)
        places = C.pool("EVENT_PLACE", s)
        empty = r.random() < 0.12
        n_in = 0 if empty else r.randrange(1, 8)
        days_in = (t.last - t.first).days + 1
        cal = []
        # the span's entries, then a few outside it (before it, for next week; after it): a reader of too many days
        # must leave those out
        inside = sorted(r.sample(range(days_in), min(n_in, days_in))) if n_in else []
        outside = [(t.last - today).days + k for k in r.sample(range(1, 12), r.randrange(1, 4))]
        if t.first > today:
            outside += r.sample(range(0, (t.first - today).days), min(2, (t.first - today).days))
        for i, off in enumerate([(t.first - today).days + k for k in inside] + outside):
            d = today + datetime.timedelta(days=off)
            h, m = r.randrange(8, 20), r.choice([0, 15, 30, 45])
            cal.append({"date": d.isoformat(), "start": "%02d:%02d" % (h, m), "end": "%02d:%02d" % (h + 1, m),
                        "allday": False, "title": titles[i], "cal": r.choice(CALENDARS),
                        "where": places[r.randrange(len(places))] if r.random() < 0.3 else ""})
        dev.cal = cal
        t.entries = sorted([e for e in cal if t.first.isoformat() <= e["date"] <= t.last.isoformat()],
                           key=lambda e: (e["date"], e["start"]))
        t.others = [e for e in cal if e not in t.entries]
        t.goal = C.one(r, "P17.cal_range", s).format(range=said)
        if t.entries:
            items = ", ".join("%s on %s %d %s at %s" % (
                e["title"], datetime.date.fromisoformat(e["date"]).strftime("%A"), int(e["date"][8:]),
                MONTHS[int(e["date"][5:7]) - 1], spoken(int(e["start"][:2]), int(e["start"][3:]), 1))
                for e in t.entries)
            t.answer = frame(r, "P17.cal_range_done", s).format(range=noun, list=items)
        else:
            t.answer = frame(r, "P17.cal_range_none", s).format(range=noun)
        t.answer = t.answer[0].upper() + t.answer[1:]
        t.family = t.base = "cal_range"
        t.features = (str(rule) if isinstance(rule, str) else "days", "empty" if not t.entries else "")
        t.features = tuple(x for x in t.features if x)
        return t

    def ok(self, args):
        f = str(args.get("from", "") or "").strip()
        try:
            start = datetime.date(*[int(x) for x in f.split()[0].split("-")]) if f else self._today
            n = max(1, min(31, int(args.get("days", 1))))
        except (TypeError, ValueError, IndexError):
            return False
        return start <= self.first and start + datetime.timedelta(days=n - 1) >= self.last

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 700:
            out.append("answer over 700 characters")
        self._today = dev.today()
        if not any(self.ok({"from": f, "days": n}) for f, n in dev.flags.get("calendar_read", [])):
            out.append("the calendar was not read for the whole span")
        low = " " + " ".join(tokens(answer)) + " "
        has = lambda e: " " + " ".join(tokens(e["title"])) + " " in low
        if not self.entries:
            if not say_none(answer) and not NONE.search(answer):
                out.append("answer does not say the span is free")
        else:
            miss = [e["title"] for e in self.entries if not has(e)]
            if miss:
                out.append("answer leaves out %s" % ", ".join(miss))
        extra = [e["title"] for e in self.others if has(e)]
        if extra:
            out.append("answer names entries outside the span: %s" % ", ".join(extra))
        return out

    def next(self, dev):
        # calendar_events starts at today by default: the expert reads from today as many days as cover the span
        # (31 for the month, 14 for next week), so it needs no date it has not read
        self._today = dev.today()
        if any(self.ok({"from": f, "days": n}) for f, n in dev.flags.get("calendar_read", [])):
            return [("answer", self.answer)]
        rule = self.rule
        n = 7 if rule == "week" else 14 if rule == "next_week" else 31 if rule == "month" else rule
        return self._need(dev) or [("cal", None, n, self.ok)]
