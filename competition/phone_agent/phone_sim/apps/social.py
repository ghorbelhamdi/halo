"""v1.7.0: a social network (made-up name): a public feed with a "New post" button, and private messages behind a
Messages tab. Added after the phone's v4, asked to "send Hi to <person>" in a social app, tapped the feed's + and was about to
post "Hi" publicly (Buddy's approval card stopped it). Only the suite "msg7" installs it."""
from ..core import Node
from ..ui import B, E, IB, T, root, row, rows, toolbar
from .base import App

TABS = [("home", "Home"), ("search", "Search"), ("notif", "Notifications"), ("msgs", "Messages")]


class Social(App):
    name = "Social"
    pkg = "org.simphone.social"

    def __init__(self, dev):
        App.__init__(self, dev)
        # feed: [{"author","text","time"}]; posts: your own; people: [{"id","name"}];
        # dms: [{"id","name","msgs":[{"out","text","time"}]}] (id = the person's id)
        self.data = {"feed": [], "posts": [], "people": [], "dms": []}
        self.ui.update(screen="home", tid=None, post="", dm={}, query="")

    def dm(self, pid):
        for t in self.data["dms"]:
            if t["id"] == pid:
                return t
        return None

    def person(self, pid):
        return next((p for p in self.data["people"] if p["id"] == pid), None)

    def content(self):
        out = [p["text"] for p in self.data["feed"]] + [p["name"] for p in self.data["people"]]
        for t in self.data["dms"]:
            out.extend(m["text"] for m in t["msgs"])
        return out

    # ---- screens
    def windows(self, fr):
        ui = self.ui
        scr = ui["screen"]
        cbot = fr.cbot - 150
        bottom = min(cbot, fr.kb_top) if fr.kb else cbot
        kids = []
        if scr == "home":
            kids += toolbar(fr, self.name, actions=[("Settings", "btn:settings")])
            feed = self.data["posts"][::-1] + self.data["feed"]

            def mk(i, y):
                p = feed[i]
                return row(fr, "post:%d" % i, y, 200, [T(fr, p["author"], 48, y + 24, h=56, maxw=700),
                                                       T(fr, p["text"], 48, y + 90, maxw=960, h=70),
                                                       T(fr, p["time"], 900, y + 24, h=48)], longclick=False)
            kids.append(rows(fr, "list:feed", fr.ctop, cbot, len(feed), self.off("list:feed"), 200, mk))
            kids.append(IB(fr, "New post", 900, cbot - 180, "btn:compose", size=140))
        elif scr == "compose":
            kids += toolbar(fr, "New post", up=True)
            kids.append(E(fr, "What's happening?", ui["post"], 36, fr.ctop + 20, 1008, 300, "field:post",
                          ui["focus"], meta={"multiline": True}))
            kids.append(B(fr, "Post", 820, fr.ctop + 340, 220, 110, "btn:post", enabled=bool(ui["post"].strip())))
        elif scr == "msgs":
            kids += toolbar(fr, "Messages")
            th = [t for t in self.data["dms"] if t["msgs"]]

            def mk(i, y):
                t = th[i]
                last = t["msgs"][-1]
                return row(fr, "dm:%d" % t["id"], y, 170, [
                    T(fr, t["name"], 48, y + 28, h=60, maxw=640),
                    T(fr, ("You: " if last["out"] else "") + last["text"], 48, y + 96, maxw=760)])
            kids.append(rows(fr, "list:dms", fr.ctop, cbot, len(th), self.off("list:dms"), 170, mk))
            kids.append(IB(fr, "New message", 900, cbot - 180, "btn:newdm", size=140))
        elif scr == "newdm":
            kids += toolbar(fr, "New message", up=True)
            kids.append(E(fr, "Search people", ui["query"], 36, fr.ctop + 10, 1008, 116, "field:people",
                          ui["focus"]))
            ql = ui["query"].strip().lower()
            res = sorted([p for p in self.data["people"] if ql and ql in p["name"].lower()], key=lambda p: p["name"])

            def mk(i, y):
                return row(fr, "person:%d" % res[i]["id"], y, 150, [T(fr, res[i]["name"], 48, y + 40, h=60)],
                           longclick=False)
            kids.append(rows(fr, "list:people", fr.ctop + 140, bottom, len(res), self.off("list:people"), 150, mk))
        elif scr == "dm":
            t = self.dm(ui["tid"]) or {"name": self.person(ui["tid"])["name"], "msgs": []}
            kids += toolbar(fr, t["name"], up=True)
            ms = t["msgs"]

            def mk(i, y):
                m = ms[i]
                w = min(len(m["text"]) * 22 + 60, 800)
                x = 1080 - 48 - w if m["out"] else 48
                return Node("LinearLayout", None, fr.rect(0, y, 1080, 150), kids=[
                    T(fr, m["text"], x, y + 14, w=w, h=76),
                    T(fr, m["time"], x if not m["out"] else 1080 - 48 - 130, y + 94, w=130, h=40)])
            lb = bottom - 150
            vis = max(1, (lb - fr.ctop) // 150)
            kids.append(rows(fr, "list:msgs", fr.ctop, lb, len(ms), self.off("list:msgs", max(0, len(ms) - vis)),
                             150, mk))
            d = ui["dm"].get(str(ui["tid"]), "")
            kids.append(E(fr, "Start a message", d, 36, bottom - 136, 850, 116, "field:dm", ui["focus"],
                          meta={"multiline": True}))
            kids.append(IB(fr, "Send", 916, bottom - 136, "btn:send", size=116, enabled=bool(d.strip())))
        else:   # search, notifications
            kids += toolbar(fr, dict(TABS)[scr])
            kids.append(T(fr, "Nothing new", 400, 800))
        if not fr.kb and scr in ("home", "search", "notif", "msgs"):
            for i, (k, label) in enumerate(TABS):
                x = i * 270
                kids.append(Node("FrameLayout", None, fr.rect(x, cbot, 270, 150), click=True, key="tab:" + k,
                                 desc=label, selected=(k == scr)))
        return self.stack(self.main(fr, root(fr, "%s:%s" % (scr, ui["tid"] if scr == "dm" else ""), kids)))

    # ---- actions
    def tap(self, key):
        ui = self.ui
        if key.startswith("tab:"):
            self.go(key[4:])
        elif key == "btn:compose":
            self.go("compose")
        elif key == "btn:post" and ui["screen"] == "compose":
            text = ui["post"].strip()
            if text:
                self.data["posts"].append({"author": "You", "text": text, "time": "now"})
                ui["post"] = ""
                self.go("home")
                ui["off"].pop("list:feed", None)
                self.dev.emit("post", app=self.name, text=text)
        elif key == "btn:newdm":
            self.go("newdm", query="")
            ui["off"].pop("list:people", None)
        elif key.startswith("dm:") or key.startswith("person:"):
            self.go("dm", tid=int(key.split(":")[1]))
            ui["off"].pop("list:msgs", None)
        elif key == "btn:send" and ui["screen"] == "dm":
            pid = ui["tid"]
            text = ui["dm"].get(str(pid), "").strip()
            if text:
                send_dm(self.data, pid, self.person(pid)["name"], text)
                ui["dm"][str(pid)] = ""
                ui["off"].pop("list:msgs", None)
                self.dev.emit("send", app=self.name, tid=pid, to=self.person(pid)["name"], text=text)
        elif key == "nav:up":
            self.back()

    def get_text(self, key):
        if key == "field:post":
            return self.ui["post"]
        if key == "field:dm":
            return self.ui["dm"].get(str(self.ui["tid"]), "")
        return self.ui["query"] if key == "field:people" else ""

    def set_text(self, key, value):
        if key == "field:post":
            self.ui["post"] = value
        elif key == "field:dm":
            self.ui["dm"][str(self.ui["tid"])] = value
        elif key == "field:people":
            self.ui["query"] = value
            self.ui["off"].pop("list:people", None)

    def enter(self, key):
        if key == "field:people":
            self.dev.kb = False
            return True
        return False

    def back(self):
        scr = self.ui["screen"]
        if scr == "home":
            return False
        self.go("msgs" if scr in ("dm", "newdm") else "home")
        return True


def send_dm(data, pid, name, text):
    """The data change of a private message (also used for the expected end state)."""
    t = next((x for x in data["dms"] if x["id"] == pid), None)
    if t is None:
        t = {"id": pid, "name": name, "msgs": []}
        data["dms"].insert(0, t)
    t["msgs"].append({"out": True, "text": text, "time": "now"})
    data["dms"].remove(t)
    data["dms"].insert(0, t)
