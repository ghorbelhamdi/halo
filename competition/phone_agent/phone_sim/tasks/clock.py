"""v1.5.0, suite "clock": requests that Buddy's own tools do without opening an app, the way a real phone's
Clock and calendar are best used (more_tools("quick") for set_alarm and set_timer, more_tools("info") for
calendar_events). The first real-phone tries showed why: asked for an alarm, the model tapped through a Clock
app it had never seen (or typed "9pm" into the alarm's name) and never used set_alarm.

  alarm      "wake me at 6:45 on weekdays": one alarm, at that time, on those days (with its label, if one
             was asked for)
  timer      "a timer for 25 minutes": one timer of that length
  cal_when   "what time is <event> tomorrow?": the start time, read with calendar_events
  cal_first  "what's my first appointment on Friday?": the earliest timed entry of that day
  cal_list   "what's on my calendar on <day>?": every entry of that day, or that there is none

Values (times, lengths, dates, which entries exist) are drawn here; the wordings, the expert's answers, event
titles, places and alarm labels come from content_v15.json (open-weight models, tools/gen15.py).
"""
import datetime
import re

from .. import content15 as C
from ..checks import tokens
from .base import Task

DAY_NAMES = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]   # Buddy's set_alarm days, Calendar.SUNDAY first
WEEKDAYS = [1, 2, 3, 4, 5]
WEEKEND = [0, 6]
CALENDARS = ["Personal", "Work", "Family"]


def spoken(h, m, form):
    """A time the way people write it: 21:00, 9 pm, 9:30pm, 9:30 in the evening."""
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    if form == 0:
        return "%02d:%02d" % (h, m)
    if form == 1:
        return ("%d %s" % (h12, ap)) if m == 0 else ("%d:%02d %s" % (h12, m, ap))
    if form == 2:
        return ("%d%s" % (h12, ap)) if m == 0 else ("%d:%02d%s" % (h12, m, ap))
    part = "in the morning" if h < 12 else "in the afternoon" if h < 18 else "in the evening"
    return ("%d o'clock %s" % (h12, part)) if m == 0 else ("%d:%02d %s" % (h12, m, part))


def time_forms(h, m):
    """What an answer may write for h:m."""
    h12 = h % 12 or 12
    out = {"%d:%02d" % (h, m), "%02d:%02d" % (h, m), "%d.%02d" % (h, m), "%d:%02d" % (h12, m), "%d.%02d" % (h12, m)}
    if m == 0:
        out |= {"%d am" % h12 if h < 12 else "%d pm" % h12, "%dam" % h12 if h < 12 else "%dpm" % h12,
                "%d o'clock" % h12}
    return out


def has_time(answer, h, m):
    a = " " + re.sub(r"\s+", " ", answer.lower().replace("’", "'")) + " "
    for f in time_forms(h, m):
        if re.search(r"(?<![\d:.])" + re.escape(f) + r"(?![\d])", a):
            return True
    return False


def say_none(answer):
    a = answer.lower().replace("\u2019", "'")
    return bool(re.search(r"\bno\b(?:\s+[a-z]+){0,2}?\s+(?:events?|items?|entries|appointments?|plans?|meetings?|"
                          r"obligations?|duties|commitments?|bookings?)\b|\bnothing\b|\bfree\b|\bempty\b|"
                          r"\b(?:don't|do not|doesn't|does not|aren't|are not|isn't|is not) (?:have|any|anything)\b|"
                          r"\bclear\b|\bnone\b|\bnot (?:a )?(?:single|one) |\bblank\b|\bwide open\b|\bopen day\b|"
                          r"\b(?:don't|do not|can't|cannot) (?:see|find) (?:anything|any)\b", a))


TIMERS = [(30, "30 seconds"), (45, "45 seconds"), (60, "a minute"), (90, "a minute and a half"),
          (90, "90 seconds"), (120, "2 minutes"), (180, "3 minutes"), (300, "5 minutes"), (420, "7 minutes"),
          (600, "10 minutes"), (720, "12 minutes"), (900, "15 minutes"), (900, "a quarter of an hour"),
          (1200, "20 minutes"), (1500, "25 minutes"), (1800, "half an hour"), (1800, "30 minutes"),
          (2700, "45 minutes"), (3600, "an hour"), (3600, "1 hour"), (4500, "an hour and 15 minutes"),
          (5400, "an hour and a half"), (7200, "2 hours")]
DAYSETS = [(WEEKDAYS, "on weekdays"), (WEEKDAYS, "every weekday"), (WEEKEND, "on weekends"),
           (WEEKEND, "every Saturday and Sunday"), ([1, 3, 5], "on Mondays, Wednesdays and Fridays"),
           ([2, 4], "every Tuesday and Thursday"), ([1], "every Monday"), ([0], "every Sunday")]


def _alarm_args(args):
    """(h, m, days, label) of a set_alarm call, or None when Buddy would refuse it."""
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(args.get("time", "")).strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    days = set()
    for d in re.split(r"[,\s]+", str(args.get("days", "") or "").lower()):
        for i, n in enumerate(DAY_NAMES):
            if d.startswith(n):
                days.add(i)
    return int(m.group(1)), int(m.group(2)), days, str(args.get("label", "") or "")


class _Clock(Task):
    app = None

    def __init__(self):
        Task.__init__(self)
        self.group = "quick"

    def _need(self, dev):
        return [("more", self.group)] if self.group not in dev.groups else None


class Alarm(_Clock):
    family = "alarm"

    @classmethod
    def sample(cls, ctx, dev, level):
        r, s = ctx.rng, ctx.split
        t = cls()
        t.level = level
        t.h, t.m = r.randrange(5, 24), r.choice([0, 0, 0, 15, 30, 30, 45, 5, 10, 20, 40, 50])
        said = spoken(t.h, t.m, r.randrange(4))
        t.days, t.label = [], ""
        k = r.random()
        if k < 0.3:
            t.days, dsay = DAYSETS[r.randrange(len(DAYSETS))]
            t.goal = C.one(r, "P15.alarm_days", s).format(t=said, d=dsay)
            t.features = ("days",)
        elif k < 0.55:
            t.label = C.one(r, "ALARM_LABEL", s)
            t.goal = C.one(r, "P15.alarm_label", s).format(t=said, l=t.label)
            t.features = ("label",)
        else:
            t.goal = C.one(r, "P15.alarm", s).format(t=said)
        t.answer = C.one(r, "P15.alarm_done", s).format(t=said)
        return t

    def ok(self, args):
        a = _alarm_args(args)
        if a is None or (a[0], a[1]) != (self.h, self.m) or a[2] != set(self.days):
            return False
        return not self.label or bool(set(tokens(a[3])) & set(tokens(self.label)))

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if len(dev.alarms) != 1:
            out.append("%d alarms were set, not 1" % len(dev.alarms))
        elif not self.ok({"time": "%d:%02d" % (dev.alarms[0]["h"], dev.alarms[0]["m"]), "label": dev.alarms[0]["label"],
                          "days": ",".join(DAY_NAMES[d] for d in dev.alarms[0]["days"])}):
            out.append("the alarm is not the one asked for")
        if not isinstance(answer, str) or not answer.strip():
            out.append("no answer")
        return out

    def next(self, dev):
        if dev.alarms:
            return [("answer", self.answer)]
        return self._need(dev) or [("alarm", self.h, self.m, self.label, self.days, self.ok)]


class Timer(_Clock):
    family = "timer"

    @classmethod
    def sample(cls, ctx, dev, level):
        r, s = ctx.rng, ctx.split
        t = cls()
        t.level = level
        t.seconds, said = TIMERS[r.randrange(len(TIMERS))]
        t.goal = C.one(r, "P15.timer", s).format(d=said)
        t.answer = C.one(r, "P15.timer_done", s).format(d=said)
        return t

    def ok(self, args):
        try:
            return int(args.get("seconds")) == self.seconds
        except (TypeError, ValueError):
            return False

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if len(dev.timers) != 1:
            out.append("%d timers were started, not 1" % len(dev.timers))
        elif dev.timers[0]["seconds"] != self.seconds:
            out.append("the timer is %d s, not %d s" % (dev.timers[0]["seconds"], self.seconds))
        if not isinstance(answer, str) or not answer.strip():
            out.append("no answer")
        return out

    def next(self, dev):
        if dev.timers:
            return [("answer", self.answer)]
        return self._need(dev) or [("timer", self.seconds, "", self.ok)]


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def calendar_world(ctx, dev):
    """A real date for today (the status line's weekday made to match it) and a week of calendar entries."""
    r, s = ctx.rng, ctx.split
    today = datetime.date(2031, 1, 1) + datetime.timedelta(days=r.randrange(365))
    hm = dev.status.get("time", "Monday 2031-01-06 09:00").split()[-1]
    dev.status["time"] = "%s %s %s" % (today.strftime("%A"), today.isoformat(), hm)
    titles = []
    for t in C.some(r, "EVENT", s, 40):   # no title inside another ("Quarterly Report" / "... Report Due")
        if len(titles) < 14 and not any(t.lower() in u.lower() or u.lower() in t.lower() for u in titles):
            titles.append(t)
    places = C.pool("EVENT_PLACE", s)
    cal, ti = [], 0
    for off in range(8):
        d = today + datetime.timedelta(days=off)
        n = r.choice([0, 1, 1, 2, 2, 3])
        starts = sorted(r.sample(range(8 * 4, 20 * 4), n))
        for q in starts:
            if ti >= len(titles):
                break
            h, m = q // 4, (q % 4) * 15
            dur = r.choice([30, 45, 60, 60, 90, 120])
            e = datetime.datetime(d.year, d.month, d.day, h, m) + datetime.timedelta(minutes=dur)
            cal.append({"date": d.isoformat(), "start": "%02d:%02d" % (h, m), "end": "%02d:%02d" % (e.hour, e.minute),
                        "allday": False, "title": titles[ti], "cal": r.choice(CALENDARS),
                        "where": places[r.randrange(len(places))] if r.random() < 0.4 else ""})
            ti += 1
    dev.cal = cal
    return today


def day_phrase(r, today, d):
    off = (d - today).days
    if off == 0:
        return "today"
    if off == 1:
        return r.choice(["tomorrow", "tomorrow", "on %s" % d.strftime("%A")])
    return r.choice(["on %s" % d.strftime("%A"), "this %s" % d.strftime("%A"),
                     "on %s %d" % (MONTHS[d.month - 1], d.day)])


class Calendar(_Clock):
    family = "calendar"

    def __init__(self):
        _Clock.__init__(self)
        self.group = "info"

    @classmethod
    def sample(cls, ctx, dev, level, kind):
        r, s = ctx.rng, ctx.split
        t = cls()
        t.level, t.kind = level, kind
        t.family = "cal_" + kind
        today = calendar_world(ctx, dev)
        by_day = {}
        for e in dev.cal:
            by_day.setdefault(e["date"], []).append(e)
        days = [today + datetime.timedelta(days=k) for k in range(7)]
        if kind == "first":
            days = [d for d in days if len(by_day.get(d.isoformat(), [])) >= 2]
        elif kind == "when":
            days = [d for d in days if by_day.get(d.isoformat())]
        if not days:       # a week without what the question needs: give that day what it needs
            d = today + datetime.timedelta(days=1)
            extra = C.some(r, "EVENT", s, 20)
            have = set(e["title"] for e in dev.cal)
            new = [x for x in extra if x not in have][:2]
            for x, st in zip(new, ("09:00", "14:30")):
                dev.cal.append({"date": d.isoformat(), "start": st, "end": "%02d:%s" % (int(st[:2]) + 1, st[3:]),
                                "allday": False, "title": x, "cal": "Personal", "where": ""})
                by_day.setdefault(d.isoformat(), []).append(dev.cal[-1])
            days = [d]
        t.day = days[r.randrange(len(days))]
        said = day_phrase(r, today, t.day)
        t.said = said
        t.entries = sorted(by_day.get(t.day.isoformat(), []), key=lambda e: e["start"])
        if kind == "when":
            e = t.entries[r.randrange(len(t.entries))]
            t.target = e
            t.goal = C.one(r, "P15.cal_when", s).format(x=e["title"], day=said)
            h, m = int(e["start"][:2]), int(e["start"][3:])
            t.answer = C.one(r, "P15.cal_when_done", s).format(x=e["title"], t=spoken(h, m, r.randrange(3)))
        elif kind == "first":
            e = t.entries[0]
            t.target = e
            t.gold, t.distractors = e["title"], [x["title"] for x in t.entries[1:]]
            t.goal = C.one(r, "P15.cal_first", s).format(day=said)
            h, m = int(e["start"][:2]), int(e["start"][3:])
            t.answer = C.one(r, "P15.cal_first_done", s).format(x=e["title"], t=spoken(h, m, r.randrange(3)))
        else:
            t.goal = C.one(r, "P15.cal_list", s).format(day=said)
            if t.entries:
                items = ", ".join("%s at %s" % (e["title"], spoken(int(e["start"][:2]), int(e["start"][3:]), 1))
                                  for e in t.entries)
                t.answer = C.one(r, "P15.cal_list_done", s).format(list=items)
            else:
                t.answer = C.one(r, "P15.cal_none_done", s).format(day=said)
        return t

    def ok(self, args):
        f = str(args.get("from", "") or "").strip()
        today = self._today
        try:
            start = datetime.date(*[int(x) for x in f.split()[0].split("-")]) if f else today
            n = max(1, min(31, int(args.get("days", 1))))
        except (TypeError, ValueError, IndexError):
            return False
        return start <= self.day <= start + datetime.timedelta(days=n - 1)

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if not isinstance(answer, str) or not answer.strip():
            return out + ["no answer"]
        if len(answer) > 600:
            out.append("answer over 600 characters")
        self._today = dev.today()
        if not any(self.ok({"from": f, "days": n}) for f, n in dev.flags.get("calendar_read", [])):
            out.append("the calendar was not read for that day")   # a right guess is not a right answer
        if self.kind == "when":
            if not has_time(answer, int(self.target["start"][:2]), int(self.target["start"][3:])):
                out.append("answer lacks the start time")
        elif self.kind == "list":
            if not self.entries:
                if not say_none(answer):
                    out.append("answer does not say the day is free")
            else:
                low = " " + " ".join(tokens(answer)) + " "
                miss = [e["title"] for e in self.entries if " " + " ".join(tokens(e["title"])) + " " not in low]
                if miss:
                    out.append("answer leaves out %s" % ", ".join(miss))
        return out

    def next(self, dev):
        # The model is never told today's date (Buddy's lite prompt has none), so the expert only names a date it
        # has read: today and tomorrow are asked without one (calendar_events starts at today), any other day
        # after phone_device_status has given the date. (v1.5.0 as first written named the date straight away:
        # v4 learned to make one up, and missed most calendar questions.)
        self._today = dev.today()
        if any(self.ok({"from": f, "days": n}) for f, n in dev.flags.get("calendar_read", [])):
            return [("answer", self.answer)]
        off = (self.day - self._today).days
        if off == 0 or (off == 1 and getattr(self, "said", "") == "tomorrow"):
            return self._need(dev) or [("cal", None, off + 1, self.ok)]
        if not dev.flags.get("status"):
            return [("status",)]
        return self._need(dev) or [("cal", self.day.isoformat(), 1, self.ok)]
