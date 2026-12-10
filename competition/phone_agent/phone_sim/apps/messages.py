"""Messages (SMS-like) and Chat (the eval-only second messenger with another layout)."""
from ..core import Node
from ..ui import B, E, IB, T, root, row, rows, toolbar
from .base import App


def send(data, tid, text):
    """The data change of sending a message (also used to compute the expected end state)."""
    th = next(t for t in data["threads"] if t["id"] == tid)
    th["msgs"].append({"out": True, "text": text, "time": "now"})
    data["threads"].remove(th)
    data["threads"].insert(0, th)


class Messages(App):
    name = "Messages"
    pkg = "org.simphone.messages"
    style = {"title": "Messages", "list": "RecyclerView", "row": "LinearLayout", "row_h": 180,
             "hint": "Text message", "send": ("text", "Send"), "fab": ("text", "Start chat"),
             "search": "Search conversations", "tabs": None, "enter_sends": False, "new": "New conversation",
             "to": "To: name or number"}

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"threads": []}   # {"id","name","msgs":[{"out","text","time"}]}
        self.ui.update(screen="list", tid=None, drafts={}, query="", to="")
        self.style = dict(self.style)

    def thread(self, tid):
        for t in self.data["threads"]:
            if t["id"] == tid:
                return t
        return None

    def shown_threads(self):
        return [t for t in self.data["threads"] if t["msgs"]]

    def draft(self, tid):
        return self.ui["drafts"].get(str(tid), "")

    def content(self):
        out = []
        for t in self.data["threads"]:
            out.append(t["name"])
            out.extend(m["text"] for m in t["msgs"])
        return out

    # ---- screens
    def windows(self, fr):
        st, ui = self.style, self.ui
        cbot = fr.cbot - (150 if st["tabs"] else 0)
        kids = []
        if ui["screen"] == "list":
            kids += toolbar(fr, st["title"], actions=[(st["search"], "nav:search")])
            th = self.shown_threads()

            def mk(i, y):
                t = th[i]
                last = t["msgs"][-1]
                k = []
                x = 48
                if st["tabs"]:
                    k.append(Node("ImageView", None, fr.rect(36, y + 30, 110, 110), desc="Photo of " + t["name"]))
                    x = 180
                elif fr.dense:
                    k.append(Node("ImageView", None, fr.rect(36, y + 36, 100, 100), desc="Contact photo"))
                    x = 170
                k.append(T(fr, t["name"], x, y + 28, h=60, maxw=640))
                k.append(T(fr, ("You: " if last["out"] else "") + last["text"], x, y + 96, maxw=760))
                k.append(T(fr, last["time"], 900, y + 28, h=48))
                if fr.dense:
                    k.append(Node("ImageView", None, fr.rect(980, y + 100, 56, 56), desc="Delivered"))
                return row(fr, "thread:%d" % t["id"], y, st["row_h"], k, cls=st["row"])
            kids.append(rows(fr, "list:threads", fr.ctop, cbot, len(th), self.off("list:threads"), st["row_h"], mk,
                             cls=st["list"]))
            if st["fab"][0] == "text":
                kids.append(B(fr, st["fab"][1], 720, cbot - 170, 320, 130, "btn:new"))
            else:
                kids.append(IB(fr, st["fab"][1], 900, cbot - 180, "btn:new", size=140))
        elif ui["screen"] == "thread":
            t = self.thread(ui["tid"])
            kids += toolbar(fr, t["name"], up=True, actions=[("More options", "btn:more")])
            bottom = min(cbot, fr.kb_top) if fr.kb else cbot
            ms = t["msgs"]

            lab, status, banner = st.get("labels"), st.get("status"), t.get("banner")
            top = fr.ctop

            def mk(i, y):
                m = ms[i]
                w = min(len(m["text"]) * 22 + 60, 800)
                x = 1080 - 48 - w if m["out"] else 48
                text = m["text"]
                # v1.7.0, only in the messengers of the suite "msg7": how real apps label bubbles and show a sent
                # message's status (one real messenger reads out "<name>, Hi, double tap to see..." for your own message too)
                if lab == "you":
                    text = ("You: " if m["out"] else t["name"].split()[0] + ": ") + text
                elif lab == "desc":
                    text = "%s, %s, double tap to see sent/receive date and time" % (t["name"], text)
                k = [T(fr, text, x, y + 14, w=w, h=76),
                     T(fr, m["time"], x if not m["out"] else 1080 - 48 - 130, y + 94, w=130, h=40)]
                if status and m["out"] and i == len(ms) - 1:
                    k.append(T(fr, status, 1080 - 48 - 130 - 230, y + 94, w=210, h=40))
                return Node("LinearLayout", None, fr.rect(0, y, 1080, 150), kids=k)
            if banner:
                kids.append(T(fr, banner, 48, top + 10, w=984, h=90))
                top += 110
            lb = bottom - 150
            vis = max(1, (lb - top) // 150)
            kids.append(rows(fr, "list:msgs", top, lb, len(ms), self.off("list:msgs", max(0, len(ms) - vis)), 150,
                             mk, cls=st["list"]))
            d = self.draft(ui["tid"])
            kids.append(E(fr, st["hint"], d, 36, bottom - 136, 850, 116, "field:compose", ui["focus"],
                          meta={"multiline": True}))
            if st["send"][0] == "text":
                kids.append(B(fr, st["send"][1], 900, bottom - 136, 160, 116, "btn:send", enabled=bool(d.strip())))
            else:
                kids.append(IB(fr, st["send"][1], 916, bottom - 136, "btn:send", size=116, enabled=bool(d.strip())))
        elif ui["screen"] in ("new", "search"):
            new = ui["screen"] == "new"
            kids += toolbar(fr, st["new"] if new else st["title"], up=True)
            fk = "field:to" if new else "field:search"
            q = ui["to"] if new else ui["query"]
            kids.append(E(fr, st["to"] if new else st["search"], q, 36, fr.ctop + 10, 1008, 116, fk, ui["focus"]))
            ql = q.strip().lower()
            if new:
                res = [t for t in self.data["threads"] if ql in t["name"].lower()]
                res.sort(key=lambda t: t["name"].lower())
            else:
                res = [t for t in self.shown_threads() if ql and (
                    ql in t["name"].lower() or any(ql in m["text"].lower() for m in t["msgs"]))]
            bottom = min(cbot, fr.kb_top) if fr.kb else cbot

            def mk(i, y):
                t = res[i]
                k = [T(fr, t["name"], 48, y + 40, h=60, maxw=700)]
                if not new and t["msgs"]:
                    k.append(T(fr, t["msgs"][-1]["text"], 48, y + 96, maxw=760, h=44))
                return row(fr, "thread:%d" % t["id"], y, 150, k, cls=st["row"], longclick=False)
            kids.append(rows(fr, "list:results", fr.ctop + 140, bottom, len(res), self.off("list:results"), 150, mk,
                             cls=st["list"]))
        elif ui["screen"] == "tab":
            kids += toolbar(fr, ui.get("tabname", ""))
            kids.append(T(fr, "Nothing here yet", 380, 800))
        if st["tabs"] and not fr.kb:
            n = len(st["tabs"])
            cur = "Chats" if ui["screen"] != "tab" else ui.get("tabname")
            for i, name in enumerate(st["tabs"]):
                x = i * (1080 // n)
                kids.append(Node("FrameLayout", None, fr.rect(x, cbot, 1080 // n, 150), click=True, key="tab:" + name,
                                 desc=name, selected=(name == cur), kids=[
                                     T(fr, name, x + 1080 // n // 2 - len(name) * 11, cbot + 84, h=44)]))
        return self.stack(self.main(fr, root(fr, "%s:%s" % (ui["screen"], ui["tid"] if ui["screen"] == "thread" else ""), kids)))

    # ---- actions
    def tap(self, key):
        ui = self.ui
        if key.startswith("thread:"):
            self.go("thread", tid=int(key[7:]))
        elif key == "nav:up":
            self.back()
        elif key == "nav:search":
            self.go("search", query="")
            ui["off"].pop("list:results", None)
        elif key == "btn:new":
            self.go("new", to="")
            ui["off"].pop("list:results", None)
        elif key == "btn:send" and ui["screen"] == "thread":
            self._send()
        elif key.startswith("tab:"):
            if key[4:] == self.style["tabs"][0]:
                self.go("list")
            else:
                self.go("tab", tabname=key[4:])

    def _send(self):
        tid = self.ui["tid"]
        text = self.draft(tid).strip()
        if not text:
            return
        send(self.data, tid, text)
        self.ui["drafts"][str(tid)] = ""
        self.ui["off"].pop("list:msgs", None)
        self.dev.emit("send", app=self.name, tid=tid, to=self.thread(tid)["name"], text=text)

    def get_text(self, key):
        if key == "field:compose":
            return self.draft(self.ui["tid"])
        return self.ui["to"] if key == "field:to" else self.ui["query"]

    def set_text(self, key, value):
        if key == "field:compose":
            self.ui["drafts"][str(self.ui["tid"])] = value
        elif key == "field:to":
            self.ui["to"] = value
            self.ui["off"].pop("list:results", None)
        elif key == "field:search":
            self.ui["query"] = value
            self.ui["off"].pop("list:results", None)

    def enter(self, key):
        if key == "field:compose" and self.style["enter_sends"]:
            self._send()
            return True
        if key in ("field:search", "field:to"):
            self.dev.kb = False
            return True
        return False

    def back(self):
        if self.ui["screen"] == "list":
            return False
        self.go("list")
        return True


class Chat(Messages):
    name = "Chat"
    pkg = "org.simphone.chat"
    ood = True
    style = {"title": "Chats", "list": "ListView", "row": "RelativeLayout", "row_h": 170,
             "hint": "Message", "send": ("desc", "Send"), "fab": ("desc", "New chat"),
             "search": "Search", "tabs": ["Chats", "Calls", "Profile"], "enter_sends": True, "new": "New chat",
             "to": "Search name"}
