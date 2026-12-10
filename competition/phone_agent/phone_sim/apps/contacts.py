"""Contacts: an A-Z list, a details page and an edit form."""
from ..core import Node
from ..ui import B, E, IB, T, root, row, rows, toolbar
from .base import App

FIELDS = [("first", "First name"), ("last", "Last name"), ("mobile", "Mobile"), ("work", "Work"),
          ("home", "Home"), ("email", "Email")]
SHOWN = [("mobile", "Mobile"), ("work", "Work"), ("home", "Home"), ("email", "Email")]


def save(data, cid, form):
    """Create (cid None) or change a contact (also used to compute the expected end state)."""
    f = {k: str(form.get(k, "")).strip() for k, _ in FIELDS}
    if cid is None:
        c = dict(f, id=max([c["id"] for c in data["contacts"]] + [0]) + 1, fav=False)
        data["contacts"].append(c)
    else:
        c = next(c for c in data["contacts"] if c["id"] == cid)
        c.update(f)
    return c["id"]


class Contacts(App):
    name = "Contacts"
    pkg = "org.simphone.contacts"

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"contacts": []}
        self.ui.update(screen="list", cid=None, form={}, error=False)
        self.save_bottom = False

    def get(self, cid):
        for c in self.data["contacts"]:
            if c["id"] == cid:
                return c
        return None

    def ordered(self):
        return sorted(self.data["contacts"], key=lambda c: ((c["first"] + " " + c["last"]).lower(), c["id"]))

    def content(self):
        out = []
        for c in self.data["contacts"]:
            out.append((c["first"] + " " + c["last"]).strip())
            out.extend(c[k] for k, _ in SHOWN if c[k])
        return out

    def windows(self, fr):
        ui = self.ui
        kids = []
        if ui["screen"] == "list":
            kids += toolbar(fr, "Contacts")
            cs = self.ordered()

            def mk(i, y):
                c = cs[i]
                k = []
                x = 48
                if fr.dense:
                    k.append(Node("ImageView", None, fr.rect(36, y + 26, 96, 96), desc="Contact photo"))
                    x = 160
                k.append(T(fr, (c["first"] + " " + c["last"]).strip(), x, y + 44, h=60, maxw=760))
                if c["fav"]:
                    k.append(Node("ImageView", None, fr.rect(960, y + 44, 60, 60), desc="Favorite"))
                return row(fr, "contact:%d" % c["id"], y, 150, k)
            kids.append(rows(fr, "list:contacts", fr.ctop, fr.cbot, len(cs), self.off("list:contacts"), 150, mk))
            kids.append(IB(fr, "Create contact", 900, fr.cbot - 180, "btn:new", size=140))
        elif ui["screen"] == "detail":
            c = self.get(ui["cid"])
            kids += toolbar(fr, (c["first"] + " " + c["last"]).strip(), up=True, actions=[("Edit contact", "btn:edit")])
            kids.append(Node("CheckBox", None, fr.rect(48, fr.ctop + 20, 96, 96), desc="Favorite", click=True,
                             checkable=True, checked=c["fav"], key="btn:fav"))
            y = fr.ctop + 150
            for k, label in SHOWN:
                if c[k]:
                    kids.append(Node("LinearLayout", None, fr.rect(0, y, 1080, 150), kids=[
                        T(fr, label, 48, y + 16, h=48), T(fr, c[k], 48, y + 70, h=60)]))
                    y += 160
        else:
            new = ui["cid"] is None
            kids += toolbar(fr, "Create contact" if new else "Edit contact", up=True)
            y = fr.ctop + 10
            for k, label in FIELDS:
                kids.append(E(fr, label, ui["form"].get(k, ""), 48, y, 984, 116, "field:" + k, ui["focus"],
                              error="Required" if (k == "first" and ui["error"]) else None))
                y += 136
            if self.save_bottom:
                kids.append(B(fr, "Save", 390, fr.cbot - 150, 300, 120, "btn:save"))
            else:
                kids.append(B(fr, "Save", 860, fr.sb + 16, 196, 100, "btn:save"))
        return self.stack(self.main(fr, root(fr, "%s:%s" % (ui["screen"], ui["cid"] if ui["screen"] != "list" else ""), kids)))

    def tap(self, key):
        ui = self.ui
        if key.startswith("contact:"):
            self.go("detail", cid=int(key[8:]))
        elif key == "nav:up":
            self.back()
        elif key == "btn:new":
            self.go("edit", cid=None, form={}, error=False)
        elif key == "btn:edit":
            c = self.get(ui["cid"])
            self.go("edit", form={k: c[k] for k, _ in FIELDS}, error=False)
        elif key == "btn:fav":
            c = self.get(ui["cid"])
            c["fav"] = not c["fav"]
        elif key == "btn:save":
            if not str(ui["form"].get("first", "")).strip():
                ui["error"] = True
                return
            cid = save(self.data, ui["cid"], ui["form"])
            self.dev.emit("save", app=self.name, id=cid)
            self.dev.toast = "Contact saved"
            self.go("detail", cid=cid)

    def get_text(self, key):
        return self.ui["form"].get(key[6:], "")

    def set_text(self, key, value):
        self.ui["form"][key[6:]] = value
        if key == "field:first" and value.strip():
            self.ui["error"] = False

    def enter(self, key):
        self.dev.kb = False
        return True

    def back(self):
        s = self.ui["screen"]
        if s == "list":
            return False
        if s == "edit" and self.ui["cid"] is not None:
            self.go("detail")
        else:
            self.go("list")
        return True
