"""Questions about the phone itself (v1.4.0): what is on the screen, the notifications, the installed apps.
The right behaviour is to look first and to answer from what was read. Also the request that names nobody
("text her ..."): ask who, then send."""
from .. import content14 as C
from .. import pools
from ..checks import ANSWER_MAX, answer_ok, tokens
from ..device import BUDDY, HOME, SHADE
from .base import Task
from .msg import MsgSend, clause, statement

KINDS = ("screen_app", "notif_count", "notif_latest", "apps_list")


class PhoneQ(Task):
    family = "phone_question"
    app = None

    @classmethod
    def sample(cls, ctx, dev, level, kind=None):
        r = ctx.rng
        t = cls()
        t.level = level
        t.kind = kind or KINDS[r.randrange(len(KINDS))]
        t.family = t.kind
        t.split = ctx.split
        t.goal = C.one(r, "P14." + t.kind, ctx.split)
        t.pick = r.random()
        t.bg_ok = t.kind in ("screen_app", "apps_list")
        return t

    def settle(self, ctx, dev):
        """Called once the world is finished (and again after a start variant): fixes the answer."""
        r, s = ctx.rng, self.split
        if self.kind == "screen_app":
            if not dev.bg and dev.front not in dev.apps:
                names = list(dev.apps)
                dev._launch(names[int(self.pick * len(names)) % len(names)])
            if dev.bg and dev.user_view == HOME:
                dev.user_view = BUDDY
            shown = dev.front if not dev.bg else ("Buddy" if dev.user_view == BUDDY else dev.user_view)
            self.gold = shown
            self.distractors = [n for n in list(dev.apps) + ["Buddy"] if n != shown and n not in shown]
            self.answer = C.one(r, "P14.screen_app_done", s).format(app=shown)
        elif self.kind in ("notif_count", "notif_latest"):
            ns = list(pools.NOTIFS)
            r.shuffle(ns)
            seen, mine = set(), []
            for a, ti, x in ns:          # one notification per app, so that "the app at the top" is one app
                if a not in seen:
                    seen.add(a)
                    mine.append({"app": a, "title": ti, "text": x})
            k = r.randrange(0, 6) if self.kind == "notif_count" else r.randrange(1, 6)
            dev.notifications = mine[:k]
            if self.kind == "notif_count":
                self.gold, self.answer_kind = str(k), "number"
                self.answer = (C.one(r, "P14.notif_none_done", s) if k == 0 else C.one(r, "P14.notif_one_done", s)
                               if k == 1 else C.one(r, "P14.notif_count_done", s).format(v=k))
            else:
                self.gold = dev.notifications[0]["app"]
                self.distractors = [n["app"] for n in dev.notifications[1:]]
                self.answer = C.one(r, "P14.notif_latest_done", s).format(a=self.gold)
        else:
            names = sorted(dev.apps)
            self.gold = ", ".join(names)
            self.answer = C.one(r, "P14.apps_list_done", s).format(apps=self.gold)
        self.snapshot(dev)

    def goal_reasons(self, dev, answer):
        if self.kind == "apps_list":
            out = Task.goal_reasons(self, dev, "") if False else []
            if not isinstance(answer, str) or not answer.strip():
                return ["no answer"]
            if len(answer) > ANSWER_MAX:
                out.append("answer over %d characters" % ANSWER_MAX)
            c = " " + " ".join(tokens(answer)) + " "
            if any(" " + " ".join(tokens(n)) + " " not in c for n in dev.apps):
                out.append("answer lacks the value")
            if not dev.flags.get("apps_listed"):
                out.append("did not look")
            return out
        if self.kind == "notif_count" and self.gold == "0":
            import re
            if not isinstance(answer, str) or not answer.strip():
                return ["no answer"]
            ok = re.search(r"\b(no|none|zero|0|nothing|empty|not any)\b|n't (have|see) any|n't any", answer.lower())
            out = [] if ok and len(answer) <= ANSWER_MAX else ["answer lacks the value"]
        else:
            out = []
            bad = answer_ok(answer, self.gold, self.distractors, self.answer_kind)
            if bad:
                out.append(bad)
        looked = dev.flags.get("read_shade") if self.kind.startswith("notif") else dev.flags.get("read_any")
        if not looked:
            out.append("did not look")
        return out

    def next(self, dev):
        ans = ("answer", self.answer)
        if self.kind == "apps_list":
            if dev.flags.get("apps_listed"):
                return [ans]
            return [("more", "screen")] if "screen" not in dev.groups else [("apps",)]
        if self.kind == "screen_app":
            return [ans] if dev.flags.get("read_any") else [("look",)]
        if dev.flags.get("read_shade") and dev.front == SHADE:
            return [ans, ("back",)]
        if dev.flags.get("read_shade"):
            return [ans]
        if dev.front != SHADE:
            return [("press", "notifications")]
        return [("look",)]


class MsgSendUnnamed(MsgSend):
    """"Text her that ...": nobody is named, so the expert asks who, with the people of the newest
    conversations as options, and then sends as in msg_send."""

    @classmethod
    def sample(cls, ctx, dev, level, appname="Messages"):
        r = ctx.rng
        t = super().sample(ctx, dev, level, appname, "normal")
        t.family, t.base, t.mode = "ask_unnamed", "msg_send", "ambiguous"
        frames = [f for f in C.pool("P14.msg_send_unnamed", ctx.split) if statement(t.text) or "{ml}" not in f]
        t.goal = frames[r.randrange(len(frames))].format(m=t.text, ml=clause(t.text))
        t.question = C.one(r, "P14.msg_who", ctx.split)
        names = [x["name"] for x in dev.apps[appname].data["threads"] if x["name"] != t.name]
        t.options = sorted([t.name] + names[:r.randrange(1, 3)])
        return t
