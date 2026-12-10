"""Notes, and Tasks (the eval-only to-do app: same skills, another layout with checkboxes and bottom tabs)."""
from ..core import Node
from ..ui import B, E, IB, T, dialog, root, row, rows, toolbar
from .base import App


def save(data, nid, title, body):
    """Create (nid None) or change an item (also used to compute the expected end state)."""
    if nid is None:
        n = {"id": max([n["id"] for n in data["notes"]] + [0]) + 1, "title": title.strip(), "body": body.strip(),
             "flag": False}
        data["notes"].insert(0, n)
    else:
        n = next(n for n in data["notes"] if n["id"] == nid)
        n["title"], n["body"] = title.strip(), body.strip()
    return n["id"]


def delete(data, nid):
    data["notes"] = [n for n in data["notes"] if n["id"] != nid]


class Notes(App):
    name = "Notes"
    pkg = "org.simphone.notes"
    style = {"title": "Notes", "item": "note", "new": ("desc", "New note"), "t_hint": "Title", "b_hint": "Note",
             "new_title": "New note", "edit_title": "Edit note", "delete": "Delete", "dlg": "Delete note?",
             "tabs": None, "check": False, "row": "LinearLayout", "list": "RecyclerView", "save": "Save",
             "saved": "Note saved", "flag": "Pin note"}

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"notes": []}   # {"id","title","body","flag"}; flag: pinned (Notes) or done (Tasks)
        self.ui.update(screen="list", nid=None, form={"title": "", "body": ""}, error=False, dlg=False, tab=0)
        self.save_bottom = False
        self.style = dict(self.style)

    def get(self, nid):
        for n in self.data["notes"]:
            if n["id"] == nid:
                return n
        return None

    def shown(self):
        ns = self.data["notes"]
        if self.style["tabs"]:
            return [n for n in ns if n["flag"] == (self.ui["tab"] == 1)]
        return [n for n in ns if n["flag"]] + [n for n in ns if not n["flag"]]

    def content(self):
        out = []
        for n in self.data["notes"]:
            out += [n["title"], n["body"]]
        return [x for x in out if x]

    def windows(self, fr):
        st, ui = self.style, self.ui
        cbot = fr.cbot - (150 if st["tabs"] else 0)
        kids = []
        if ui["screen"] == "list":
            kids += toolbar(fr, st["title"])
            ns = self.shown()
            rh = 150 if st["check"] else 190

            def mk(i, y):
                n = ns[i]
                k = []
                x = 48
                if st["check"]:
                    k.append(Node("CheckBox", None, fr.rect(30, y + 30, 96, 96), click=True, checkable=True,
                                  checked=n["flag"], key="check:%d" % n["id"], desc="Done"))
                    x = 150
                elif fr.dense:
                    k.append(Node("ImageView", None, fr.rect(960, y + 40, 72, 72), desc="Note"))
                k.append(T(fr, n["title"], x, y + 30, h=60, maxw=760))
                if n["body"] and not st["check"]:
                    k.append(T(fr, n["body"], x, y + 100, h=48, maxw=880))
                if n["flag"] and not st["check"]:
                    k.append(Node("ImageView", None, fr.rect(880, y + 40, 60, 60), desc="Pinned"))
                return row(fr, "note:%d" % n["id"], y, rh, k, cls=st["row"])
            kids.append(rows(fr, "list:notes", fr.ctop, cbot, len(ns), self.off("list:notes"), rh, mk, cls=st["list"]))
            if st["new"][0] == "text":
                kids.append(B(fr, st["new"][1], 700, cbot - 170, 340, 130, "btn:new"))
            else:
                kids.append(IB(fr, st["new"][1], 900, cbot - 180, "btn:new", size=140))
        else:
            new = ui["nid"] is None
            acts = [] if new else [(st["delete"], "btn:delete")]
            kids += toolbar(fr, st["new_title"] if new else st["edit_title"], up=True, actions=acts)
            y = fr.ctop + 10
            kids.append(E(fr, st["t_hint"], ui["form"]["title"], 48, y, 984, 116, "field:title", ui["focus"],
                          error="Required" if ui["error"] else None))
            kids.append(E(fr, st["b_hint"], ui["form"]["body"], 48, y + 140, 984, 420, "field:body", ui["focus"],
                          meta={"multiline": True}))
            if self.save_bottom:
                kids.append(B(fr, st["save"], 390, cbot - 150, 300, 120, "btn:save"))
            else:
                kids.append(B(fr, st["save"], 640 if acts else 860, fr.sb + 16, 196, 100, "btn:save"))
        if st["tabs"] and not fr.kb and ui["screen"] == "list":
            n = len(st["tabs"])
            for i, name in enumerate(st["tabs"]):
                x = i * (1080 // n)
                kids.append(Node("FrameLayout", None, fr.rect(x, cbot, 1080 // n, 150), click=True, key="tab:%d" % i,
                                 desc=name, selected=(i == ui["tab"]), kids=[
                                     T(fr, name, x + 1080 // n // 2 - len(name) * 11, cbot + 84, h=44)]))
        main = self.main(fr, root(fr, "%s:%s" % (ui["screen"], ui["nid"] if ui["screen"] != "list" else ""), kids))
        dlg = None
        if ui["dlg"]:
            dlg = dialog(fr, self.pkg, st["dlg"], ["This can't be undone."],
                         [("Cancel", "dlg:cancel"), ("Delete", "dlg:delete")])
        return self.stack(main, dlg)

    def tap(self, key):
        ui = self.ui
        if key.startswith("note:"):
            n = self.get(int(key[5:]))
            self.go("edit", nid=n["id"], form={"title": n["title"], "body": n["body"]}, error=False)
        elif key.startswith("check:"):
            n = self.get(int(key[6:]))
            n["flag"] = not n["flag"]
        elif key.startswith("tab:"):
            ui["tab"] = int(key[4:])
            ui["off"].pop("list:notes", None)
        elif key == "nav:up":
            self.back()
        elif key == "btn:new":
            self.go("edit", nid=None, form={"title": "", "body": ""}, error=False)
        elif key == "btn:delete":
            ui["dlg"] = True
            self.dev.kb = False
        elif key == "dlg:cancel":
            ui["dlg"] = False
        elif key == "dlg:delete":
            n = self.get(ui["nid"])
            delete(self.data, n["id"])
            ui["dlg"] = False
            self.dev.emit("delete", app=self.name, id=n["id"], title=n["title"])
            self.go("list", nid=None)
        elif key == "btn:save":
            if not ui["form"]["title"].strip():
                ui["error"] = True
                return
            nid = save(self.data, ui["nid"], ui["form"]["title"], ui["form"]["body"])
            self.dev.emit("save", app=self.name, id=nid)
            self.dev.toast = self.style["saved"]
            self.go("list", nid=None)

    def get_text(self, key):
        return self.ui["form"].get(key[6:], "")

    def set_text(self, key, value):
        self.ui["form"][key[6:]] = value
        if key == "field:title" and value.strip():
            self.ui["error"] = False

    def back(self):
        if self.ui["dlg"]:
            self.ui["dlg"] = False
            return True
        if self.ui["screen"] == "list":
            return False
        self.go("list", nid=None)
        return True


class Tasks(Notes):
    name = "Tasks"
    pkg = "org.simphone.tasks"
    ood = True
    style = {"title": "My tasks", "item": "task", "new": ("text", "Add task"), "t_hint": "Task name",
             "b_hint": "Details", "new_title": "New task", "edit_title": "Task", "delete": "Delete task",
             "dlg": "Delete task?", "tabs": ["Open", "Done"], "check": True, "row": "RelativeLayout",
             "list": "ListView", "save": "Done", "saved": "Task saved", "flag": "Done"}
