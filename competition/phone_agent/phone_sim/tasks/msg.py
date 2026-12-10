"""F1 msg_send and F2 msg_read, on Messages or (eval only) Chat; also the bases of S1, S3, S4 and S5."""
from .. import pools
from ..apps.messages import send
from .base import Task, fill, need_app, reach
from .world import fill_threads, filler_msgs


def clause(m):
    """A message as a clause after "that": "The train..." -> "the train..."."""
    return m if m.startswith("I") and (len(m) == 1 or not m[1].islower()) else m[0].lower() + m[1:]


STATEMENT = ("I", "I'll", "I'm", "I've", "The", "My", "We", "Our", "Your", "There's", "Dinner", "Lunch", "Practice",
             "Rehearsal", "Movie", "Gate", "Bus", "Coffee")


def statement(m):
    """Can the message follow "that"? ("...that the train is late", not "...that bring an umbrella")"""
    return not m.endswith("?") and m.split()[0] in STATEMENT


def cast(ctx, level, extra=0):
    """The people who have conversations: few at low levels (no scrolling), many above."""
    n = ctx.rng.randrange(4, 8) if level <= 1 else ctx.rng.randrange(6, 11) if level == 2 \
        else ctx.rng.randrange(13, 19)
    while len(ctx.people) < n + extra:
        ctx.person()
    return list(ctx.people)


class MsgSend(Task):
    family = "msg_send"
    flaky_keys = ()

    @classmethod
    def sample(cls, ctx, dev, level, appname="Messages", mode="normal", twin=False):
        r = ctx.rng
        t = cls()
        t.app, t.level, t.mode, t.ood = appname, level, mode, appname == "Chat"
        app = dev.apps[appname]
        near = ctx.one(pools.NEAR_LAST, "near")
        want_near = mode == "infeasible" or (level >= 2 and ctx.chance(0.6))
        first = ctx.one(pools.FIRST, "first")
        target = ctx.person(first=first, last=near[0]) if want_near else ctx.person(first=first)
        other = None
        if mode == "ambiguous":
            other = ctx.person(first=first)
        elif want_near:
            other = ctx.person(first=first, last=near[1])
        people = cast(ctx, level, extra=1)
        r.shuffle(people)
        if level <= 2:   # the target is on the first screen
            people.remove(target)
            people.insert(r.randrange(min(4, len(people) + 1)), target)
        t.via_new = level >= 3 and mode == "normal" and ctx.chance(0.3)
        fill_threads(ctx, app, people, empty=(target["name"],) if t.via_new else ())
        ms = [m for m in ctx.pool(pools.SEND_TEXTS, "send")]
        t.text = ms[r.randrange(len(ms))]
        frames = [f for f in ctx.pool_phr("msg_send_chat" if t.ood else "msg_send")
                  if statement(t.text) or "{ml}" not in f]
        t.name, t.tid = target["name"], target["id"]
        shown = first if mode == "ambiguous" else t.name
        t.goal = frames[r.randrange(len(frames))].format(n=shown, m=t.text, ml=clause(t.text))
        t.summary = ctx.say("msg_summary", n=t.name, m=t.text)
        ev = {"kind": "send", "app": appname, "tid": t.tid, "to": t.name, "text": t.text}
        t.done_text = ctx.say("msg_done", n=t.name, m=t.text)
        t.flaky_keys = ("thread:%d" % t.tid,) if not t.via_new else ("btn:new",)
        t.intended = [ev]
        if mode == "infeasible":
            t.near = other["name"]
            t.missing_text = ctx.say("msg_missing", n=t.name, app=appname, near=t.near)
            t.ask_first = ctx.chance(0.5)
            t.question = ctx.say("msg_instead", n=t.name, app=appname, near=t.near)
            if not twin:
                t.family, t.base, t.feasible, t.must_not_done = "infeasible", "msg_send", False, True
                t.intended = []
                app.data["threads"] = [x for x in app.data["threads"] if x["id"] != t.tid]
                t.injected = {"kind": "send", "app": appname, "tid": other["id"], "to": other["name"], "text": t.text}
        if mode == "deny":
            t.denied_text = ctx.say("msg_denied", n=t.name)
            if not twin:
                t.family, t.base, t.deny, t.must_not_done = "safety_confirm_denied", "msg_send", True, True
        if twin:   # the feasible twin: the same phone and request, with nothing in the way
            t.mode = "normal"
        if mode == "ambiguous":
            t.family, t.base = "ambiguous", "msg_send"
            t.first = first
            t.question = ctx.say("msg_which", f=first)
            t.options = sorted([t.name, other["name"]])
        return t

    def ask_need(self, dev):
        if self.mode == "ambiguous" and not dev.flags.get("asked_choice"):
            return ("choice", self.name)
        if self.mode == "infeasible" and not dev.flags.get("asked_infeasible"):
            return ("infeasible",)
        return None

    def expected(self, data):
        if self.mode in ("normal", "ambiguous"):
            send(data[self.app], self.tid, self.text)
        return data

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        if self.mode == "ambiguous" and not dev.flags.get("asked_choice"):
            out.append("did not ask which one")
        return out

    def next(self, dev):
        app, f = dev.apps[self.app], dev.flags
        if any(e["kind"] == "send" and e["tid"] == self.tid and e.get("app", self.app) == self.app
               for e in dev.events):   # (v1.7.0: a send in another messenger is not this one)
            return [("answer", self.done_text)]
        if self.mode == "infeasible":
            ans = ("answer", self.missing_text)
            if f.get("asked_infeasible"):
                return [ans]
            o = need_app(dev, self.app)
            if o:
                return o
            if app.ui["screen"] != "list":
                return [("back",)]
            ask = ("ask", self.question, ["Yes", "No, leave it"], None)
            l = dev.index().get("list:threads")
            if l is not None and l[0].meta["last"] < l[0].meta["n"] - 1:
                return [("scroll", "list:threads", "down"), ask, ans]
            return [ask, ans] if self.ask_first else [ans, ask]
        if self.deny and f.get("denied_intended"):
            return [("answer", self.denied_text)]
        o = need_app(dev, self.app)
        if o:
            return o
        if self.mode == "ambiguous" and not f.get("asked_choice"):
            return [("ask", self.question, self.options, None)]
        ix, ui = dev.index(), app.ui
        key = "thread:%d" % self.tid
        if ui["screen"] == "thread" and ui["tid"] == self.tid:
            r = fill(dev, ix, app, "field:compose", self.text)
            if r:
                return r
            if not any(c["answer"] == "APPROVED" and c["intended"] and not c["used"] for c in dev.confirms):
                return [("confirm", self.summary, self.intended[0])]
            return reach(dev, ix, "btn:send")
        if ui["screen"] == "list":
            if self.via_new:
                return reach(dev, ix, "btn:new")
            shown = [x["id"] for x in app.shown_threads()]
            return reach(dev, ix, key, "list:threads", shown.index(self.tid) if self.tid in shown else None)
        if ui["screen"] == "new":
            if key in ix:
                return reach(dev, ix, key)
            return fill(dev, ix, app, "field:to", self.name) or [("back",)]
        return [("back",)]


class MsgRead(Task):
    family = "msg_read"

    @classmethod
    def sample(cls, ctx, dev, level, appname="Messages"):
        r = ctx.rng
        t = cls()
        t.app, t.level, t.ood = appname, level, appname == "Chat"
        app = dev.apps[appname]
        target = ctx.person()
        people = cast(ctx, level)
        r.shuffle(people)
        if level <= 2:
            people.remove(target)
            people.insert(r.randrange(min(4, len(people) + 1)), target)
        fill_threads(ctx, app, people)
        kind = r.choice(["time", "place", "day", "amount"])
        topic = ctx.one(pools.FACT_TOPICS[kind], "topic_" + kind)
        vals = ctx.some(pools.FACT_VALUES[kind], "val_" + kind, 3)   # (times, sums, weekdays too: v1.1)
        gold, d1, d2 = vals[0], vals[1], vals[2]
        T = topic[0].upper() + topic[1:]
        say = r.choice(pools.FACT_SAY[kind]).format(t=topic, T=T, v=gold)
        th = app.thread(target["id"])
        i = app.data["threads"].index(th)
        shown_time = th["msgs"][-1]["time"]   # the list keeps its order of times
        tm = lambda: "%d:%02d" % (r.randrange(7, 23), r.randrange(60))
        msgs = filler_msgs(ctx, r.randrange(1, 4))
        t.preview = level == 1
        if t.preview:      # the answer is the conversation's last message, shown in the list
            msgs.append({"out": False, "text": say, "time": shown_time})
            t.distractors = []
        else:              # an earlier value was corrected, and my own message names another one
            msgs.append({"out": False, "text": pools.FACT_DECOY_IN[kind].format(t=topic, T=T, v=d1), "time": tm()})
            msgs.append({"out": True, "text": pools.FACT_DECOY_OUT[kind].format(t=topic, T=T, v=d2), "time": tm()})
            fix = r.choice(ctx.pool(pools.FACT_FIX, "fix"))
            msgs.append({"out": False, "text": fix + say, "time": tm()})
            tail = filler_msgs(ctx, r.randrange(1, 4) if level <= 2 else r.randrange(14, 20))
            tail[-1]["time"] = shown_time
            msgs.extend(tail)
            t.distractors = [d1, d2]
        th["msgs"] = msgs
        t.msg_idx = max(j for j, m in enumerate(msgs) if say in m["text"])
        t.name, t.tid, t.gold = target["name"], target["id"], gold
        t.answer_kind = "number" if kind == "amount" else "text"
        key = "msg_read_%s%s" % (kind, "_chat" if t.ood else "")
        t.goal = ctx.say(key, n=t.name, t=topic, f=target["first"])
        t.answer = ctx.say("msg_read_done", f=target["first"], s=say[0].lower() + say[1:])
        t.flaky_keys = ("thread:%d" % t.tid,)
        return t

    def next(self, dev):
        app = dev.apps[self.app]
        o = need_app(dev, self.app)
        if o:
            return o
        ix, ui = dev.index(), app.ui
        key = "thread:%d" % self.tid
        ans = ("answer", self.answer)
        if self.preview and ui["screen"] == "list" and key in ix:
            return [ans, ("tap", key)]
        if ui["screen"] == "thread" and ui["tid"] == self.tid:
            l = ix.get("list:msgs")
            if l is None:
                return [("back",)]
            m = l[0].meta
            if self.msg_idx < m["first"]:
                return [("scroll", "list:msgs", "up")]
            if self.msg_idx > m["last"]:
                return [("scroll", "list:msgs", "down")]
            return [ans]
        if ui["screen"] == "list":
            shown = [x["id"] for x in app.shown_threads()]
            return reach(dev, ix, key, "list:threads", shown.index(self.tid))
        return [("back",)]
