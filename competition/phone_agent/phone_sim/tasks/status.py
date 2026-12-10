"""F13 device_status: questions that phone_device_status answers at once, without opening an app.

v1.1: besides the values the tool prints (battery, network, free storage, time zone, weekday, ringer), some
questions need one value worked out of the right one of several similar values: the charge still missing
(100 minus the battery), the storage in use (total minus free), and the month's name (from the date).
Most wordings don't share their words with the tool's line, so the answer has to be understood, not matched.
"""
from .base import Task

NETS = ["Wi-Fi", "mobile data", "offline"]
RINGERS = ["normal", "vibrate", "silent"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
KINDS = ["battery", "battery_left", "network", "storage", "storage_used", "tz", "weekday", "month", "ringer"]


class DeviceStatus(Task):
    family = "device_status"

    @classmethod
    def sample(cls, ctx, dev, level):
        r = ctx.rng
        t = cls()
        t.level = level
        s = dev.status
        q = KINDS[r.randrange(len(KINDS))]
        if q == "battery_left" and s["battery"] == 50:   # 100 - 50 would be the battery itself
            q = "battery"
        t.kind = q
        t.goal = ctx.say("status_" + q)
        done = lambda **kw: ctx.say("status_%s_done" % q, **kw)   # the expert's answer sentence (phrasings.P)
        if q == "battery":
            t.gold, t.answer_kind, t.answer = str(s["battery"]), "number", done(v=s["battery"])
        elif q == "battery_left":
            left = 100 - s["battery"]
            t.gold, t.answer_kind = str(left), "number"
            t.answer = done(v=left)
        elif q == "network":
            net = s["network"].replace(" (VPN)", "")
            t.gold, t.distractors = net, [n for n in NETS if n != net]
            t.answer = ctx.say("status_offline_done") if net == "offline" else done(v=net)
        elif q == "storage":
            t.gold, t.answer_kind = "%.1f" % s["free"], "number"   # ("X GB free of Y GB" is a right answer)
            t.answer = done(v="%.1f" % s["free"])
        elif q == "storage_used":
            used = round(s["total"] - s["free"], 1)
            t.gold, t.answer_kind = "%.1f" % used, "number"
            t.answer = done(v="%.1f" % used)
        elif q == "tz":
            t.gold, t.answer = s["tz"], done(v=s["tz"])
        elif q == "weekday":
            day = s["time"].split()[0]
            t.gold, t.distractors, t.answer = day, [d for d in DAYS if d != day], done(v=day)
        elif q == "month":
            month = MONTHS[int(s["time"].split()[1].split("-")[1]) - 1]
            t.gold, t.distractors, t.answer = month, [m for m in MONTHS if m != month], done(v=month)
        else:
            t.gold, t.distractors = s["ringer"], [x for x in RINGERS if x != s["ringer"]]
            t.answer = done(v=s["ringer"])
        return t

    def next(self, dev):
        if dev.flags.get("status"):
            return [("answer", self.answer)]
        return [("status",)]
