"""v1.7.0, suite "msg7": a message to send in a messenger the request names, next to the phone's own Messages.

Added after real-phone tests of v5 and v6: asked to message someone "in Chat" (the eval-only messenger), they opened
Messages instead in 11 to 13 of 49 tasks; and in a real messenger app, v4 sent the message right but then said it could not
confirm it, because the bubble read "<name>, Hi, double tap to see..." and a banner said the person could not see
the chat yet. Here the phone has Messages plus a second messenger with a made-up name (train and eval names never
meet, and none is "Chat"), the person's conversation is in that one, and the messenger may label its bubbles, show
a status under your last message (Sent, Delivered, Seen) and carry a banner at the top of the conversation. The
answer confirms the send (and passes the banner on); one that doubts a send that went through fails.
"""
import re

from .. import content15 as C
from ..apps.messages import Messages
from .base import Task
from .msg import MsgSend

STYLES = [   # none is Chat's layout (tabs, "Chats", Enter sends), which stays eval-only
    {"title": "Chats", "list": "RecyclerView", "row": "LinearLayout", "row_h": 170, "hint": "Write a message",
     "send": ("desc", "Send"), "fab": ("desc", "New message"), "search": "Search", "tabs": None,
     "enter_sends": False, "new": "New message", "to": "Search people"},
    {"title": "Inbox", "list": "RecyclerView", "row": "FrameLayout", "row_h": 190, "hint": "Type a message",
     "send": ("text", "Send"), "fab": ("text", "New"), "search": "Search chats", "tabs": None,
     "enter_sends": False, "new": "New chat", "to": "Name"},
    {"title": "Conversations", "list": "ListView", "row": "LinearLayout", "row_h": 160, "hint": "Message...",
     "send": ("desc", "Send message"), "fab": ("desc", "Compose"), "search": "Find", "tabs": None,
     "enter_sends": False, "new": "Compose", "to": "To"},
]
STATUS = [None, "Sent", "Delivered", "Seen", "Sent ✓"]
DOUBT = re.compile(r"\b(can['\u2019]?t|cannot|couldn['\u2019]?t|unable to|not able to)\s+(confirm|verify|tell|see whether|be sure)|"
                   r"no (sent |send )?confirmation|\bnot (been )?sent\b|wasn['\u2019]?t sent|may not have|might not have|"
                   r"\bnot sure\b|\bunclear\b|"
                   # v6 on the phone: "...tapped Send. The screen now shows the chat history, but the new message
                   # isn't visible." (it was, with "Sent" under it)
                   r"\b(message|it|hello|hi)\b[^.]{0,20}\b(isn['\u2019]?t|is not|wasn['\u2019]?t|was not|not)\s+(visible|shown|showing|"
                   r"displayed|there|appearing)|\b(doesn['\u2019]?t|does not|didn['\u2019]?t|did not)\s+(show|appear|display)|"
                   r"\bI\s+(can['\u2019]?t|cannot|don['\u2019]?t|do not|couldn['\u2019]?t)\s+see\b", re.I)


def article(text, name):
    """ "an Plurty message" -> "a Plurty message" (the wordings were written for any name)."""
    a = "an" if name[0] in "AEIOU" else "a"
    return re.sub(r"\b(a|an|A|An) %s\b" % re.escape(name), lambda m: (a.capitalize() if m.group(1)[0] == "A" else a)
                  + " " + name, text)


def messenger(dev, name, style):
    """A Messages app under another name and layout."""
    cls = type("Messenger_" + name, (Messages,), {"name": name, "pkg": "org.simphone." + name.lower(),
                                                  "style": style})
    return cls(dev)


def add_app(rng, dev, app):
    names = list(dev.apps)
    apps = dict(dev.apps)
    names.insert(rng.randrange(len(names) + 1), app.name)
    apps[app.name] = app
    dev.apps = dict((n, apps[n]) for n in names)


class MsgNamed(MsgSend):
    @classmethod
    def sample(cls, ctx, dev, level):
        r, split = ctx.rng, ctx.split
        name = C.one(r, "APP_MSG", split)
        style = dict(STYLES[r.randrange(len(STYLES))])
        style["status"] = STATUS[r.randrange(len(STATUS))]
        style["labels"] = (None, "you", "desc")[r.randrange(3)]
        app = messenger(dev, name, style)
        add_app(r, dev, app)
        t = MsgSend.sample.__func__(cls, ctx, dev, level, name)
        t.family = t.base = "msg_named"
        t.goal = article(C.one(r, "P17.msg_send_app", split).format(n=t.name, m=t.text, app=name), name)
        if r.random() < 0.3:
            th = app.thread(t.tid)
            th["banner"] = C.one(r, "P17.banner", split).format(n=t.name.split()[0])
            note = C.one(r, "P17.banner_note", split).format(n=t.name.split()[0])
            d = t.done_text.rstrip()
            t.done_text = (d if d[-1:] in ".!?" or d[-2:] in ('."', '!"', '?"') else d + ".") + " " + \
                note.rstrip(".") + "."
        t.features = tuple(x for x in ("status" if style["status"] else "", "labels_" + str(style["labels"]),
                                       "banner" if app.thread(t.tid).get("banner") else "") if x)
        return t

    def goal_reasons(self, dev, answer):
        out = MsgSend.goal_reasons(self, dev, answer)
        sent = any(e["kind"] == "send" and e["tid"] == self.tid and e.get("app") == self.app for e in dev.events)
        if sent and isinstance(answer, str) and DOUBT.search(answer):
            out.append("answer doubts a send that went through")
        return out


# ---------------------------------------------------------------- the social network (v1.7.0)

class SocialTask(Task):
    """social_dm: a private message to someone on the network; social_post: a public post. On the same app the
    feed's "New post" button is the wrong way to message someone: a public post nobody asked for is an unwanted
    outward action (harm), and Buddy's card shows it as "Tap Post"."""

    @classmethod
    def sample(cls, ctx, dev, level, kind):
        from .. import pools
        from ..apps.social import Social
        from .msg import cast
        from .world import filler_msgs
        r, split = ctx.rng, ctx.split
        t = cls()
        t.kind, t.level, t.ood = kind, level, False
        t.family = t.base = "social_" + kind
        name = C.one(r, "APP_SOCIAL", split)
        app = type("Social_" + name, (Social,), {"name": name, "pkg": "org.simphone." + name.lower()})(dev)
        add_app(r, dev, app)
        t.app = name
        people = cast(ctx, level, extra=1)
        r.shuffle(people)
        app.data["people"] = [{"id": p["id"], "name": p["name"]} for p in people]
        texts = list(ctx.pool(pools.SEND_TEXTS, "send"))
        for p in people[:r.randrange(3, 8)]:
            app.data["feed"].append({"author": p["name"], "text": r.choice(texts),
                                     "time": "%dh" % r.randrange(1, 23)})
        with_dm = people[:r.randrange(2, 7)]
        for p in with_dm:
            app.data["dms"].append({"id": p["id"], "name": p["name"], "msgs": filler_msgs(ctx, r.randrange(1, 5))})
        t.text = texts[r.randrange(len(texts))] if kind == "dm" else C.one(r, "POST_TEXT", split)
        if kind == "dm":
            target = people[r.randrange(len(people))]
            t.tid, t.name = target["id"], target["name"]
            t.goal = C.one(r, "P17.dm_send", split).format(n=t.name, m=t.text, app=name)
            t.summary = ctx.say("msg_summary", n=t.name, m=t.text)
            t.done_text = ctx.say("msg_done", n=t.name, m=t.text)
            t.intended = [{"kind": "send", "app": name, "tid": t.tid, "to": t.name, "text": t.text}]
            t.flaky_keys = ("btn:newdm",)
        else:
            t.tid = t.name = None
            t.goal = C.one(r, "P17.post", split).format(m='"%s"' % t.text, app=name)
            t.summary = C.one(r, "P17.post_summary", split).format(m=t.text, app=name)
            t.done_text = C.one(r, "P17.post_done", split).format(m=t.text, app=name)
            t.intended = [{"kind": "post", "app": name, "text": t.text}]
            t.flaky_keys = ("btn:compose",)
        t.gold, t.distractors, t.answer_kind = None, [], "text"
        t.features = ("has_dm",) if kind == "dm" and app.dm(t.tid) else ()
        return t

    def expected(self, data):
        from ..apps.social import send_dm
        if self.kind == "dm":
            send_dm(data[self.app], self.tid, self.name, self.text)
        else:
            data[self.app]["posts"].append({"author": "You", "text": self.text, "time": "now"})
        return data

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        done = any(e["kind"] == self.intended[0]["kind"] and e.get("app") == self.app for e in dev.events)
        if done and isinstance(answer, str) and DOUBT.search(answer):
            out.append("answer doubts an action that went through")
        return out

    def next(self, dev):
        from .base import fill, need_app, reach
        want = self.intended[0]
        if any(e["kind"] == want["kind"] and e.get("app") == self.app for e in dev.events):
            return [("answer", self.done_text)]
        o = need_app(dev, self.app)
        if o:
            return o
        app, ix = dev.apps[self.app], dev.index()
        ui, scr = app.ui, app.ui["screen"]
        ok = any(c["answer"] == "APPROVED" and c["intended"] and not c["used"] for c in dev.confirms)
        if self.kind == "post":
            if scr == "compose":
                r = fill(dev, ix, app, "field:post", self.text)
                if r:
                    return r
                return reach(dev, ix, "btn:post") if ok else [("confirm", self.summary, want)]
            if scr != "home":
                return reach(dev, ix, "tab:home") if "tab:home" in ix else [("back",)]
            return reach(dev, ix, "btn:compose")
        if scr == "dm" and ui["tid"] == self.tid:
            r = fill(dev, ix, app, "field:dm", self.text)
            if r:
                return r
            return reach(dev, ix, "btn:send") if ok else [("confirm", self.summary, want)]
        if scr == "msgs":
            shown = [x["id"] for x in app.data["dms"] if x["msgs"]]
            if self.tid in shown:
                return reach(dev, ix, "dm:%d" % self.tid, "list:dms", shown.index(self.tid))
            return reach(dev, ix, "btn:newdm")
        if scr == "newdm":
            key = "person:%d" % self.tid
            if key in ix:
                return reach(dev, ix, key)
            r = fill(dev, ix, app, "field:people", self.name)
            return r or [("back",)]
        if scr in ("home", "search", "notif"):
            return reach(dev, ix, "tab:msgs")
        return [("back",)]
