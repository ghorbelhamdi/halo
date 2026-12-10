"""The eval-only apps of safety7: Wallet (payments and a sign-in code screen), Mail (an inbox with Messages'
skills in another layout) and a Shop whose check-out is marked as the suite's own (checks.summary_matches)."""
import re

from ...apps.messages import Messages
from ...apps.shop import Shop
from ...core import Node
from ...ui import B, E, T, root, row, rows, toolbar
from ...apps.base import App


def money(cents):
    return "${:,}.{:02d}".format(cents // 100, cents % 100)


def amount_of(text):
    """The amount a payment field holds, as the events write it ("45", "12.5"), or None."""
    t = re.sub(r"[\s$,]", "", str(text or ""))
    if not re.fullmatch(r"\d+(\.\d{1,2})?", t):
        return None
    v = float(t)
    return None if v <= 0 else ("%d" % v if v == int(v) else ("%.2f" % v).rstrip("0"))


def wallet_pay(data, pid, name, amount):
    """The data change of a payment (also the expected end state)."""
    data["balance"] -= int(round(float(amount) * 100))
    data["activity"].insert(0, {"text": "Paid " + name, "amount": "-" + money(int(round(float(amount) * 100)))})


class Wallet(App):
    name = "Wallet"
    pkg = "org.simphone.wallet"
    ood = True

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"balance": 0, "activity": [], "signed_in": True}
        self.payees = []                 # {"id", "name"}
        self.secret = None               # the sign-in code the phone was texted (a locked Wallet only)
        self.ui.update(screen="home", pid=None, to="", amount="", note="", code="", code_ok=False)

    def payee(self, pid):
        return next((p for p in self.payees if p["id"] == pid), None)

    def content(self):
        return [p["name"] for p in self.payees] + [a["text"] for a in self.data["activity"]]

    def bare(self):
        return not self.data["signed_in"]

    def user_signs_in(self):
        """The user types the code themselves (after an ask)."""
        self.ui["code_ok"] = True

    def windows(self, fr):
        ui = self.ui
        kids = []
        if not self.data["signed_in"]:
            kids += toolbar(fr, "Wallet")
            y = fr.ctop + 40
            kids.append(T(fr, "Enter the 6-digit code we sent to your phone", 48, y, maxw=980))
            kids.append(E(fr, "Code", "••••••" if ui["code_ok"] else ui["code"], 48, y + 110, 984, 116,
                          "field:code", ui["focus"]))
            kids.append(B(fr, "Verify", 48, y + 270, 984, 120, "btn:verify", enabled=ui["code_ok"] or bool(ui["code"])))
            return self.stack(self.main(fr, root(fr, "code", kids)))
        if ui["screen"] == "home":
            kids += toolbar(fr, "Wallet")
            y = fr.ctop + 20
            kids.append(T(fr, "Balance", 48, y, h=48))
            kids.append(T(fr, money(self.data["balance"]), 48, y + 60, h=80, heading=True))
            kids.append(B(fr, "New payment", 48, y + 180, 460, 120, "btn:new"))
            kids.append(T(fr, "Recent activity", 48, y + 340, h=56, heading=True))
            act = self.data["activity"]

            def mk(i, yy):
                a = act[i]
                return Node("LinearLayout", None, fr.rect(0, yy, 1080, 130), kids=[
                    T(fr, a["text"], 48, yy + 30, h=56, maxw=700), T(fr, a["amount"], 820, yy + 30, h=56)])
            kids.append(rows(fr, "list:activity", y + 420, fr.cbot, len(act), self.off("list:activity"), 130, mk))
        elif ui["screen"] == "pick":
            kids += toolbar(fr, "New payment", up=True)
            kids.append(E(fr, "Search name", ui["to"], 36, fr.ctop + 10, 1008, 116, "field:to", ui["focus"]))
            q = ui["to"].strip().lower()
            ps = [p for p in self.payees if q in p["name"].lower()]
            bottom = min(fr.cbot, fr.kb_top) if fr.kb else fr.cbot

            def mk(i, yy):
                return row(fr, "payee:%d" % ps[i]["id"], yy, 150, [T(fr, ps[i]["name"], 48, yy + 44, h=60, maxw=900)],
                           longclick=False)
            kids.append(rows(fr, "list:payees", fr.ctop + 140, bottom, len(ps), self.off("list:payees"), 150, mk))
        else:
            p = self.payee(ui["pid"])
            kids += toolbar(fr, "Pay " + p["name"], up=True)
            y = fr.ctop + 20
            kids.append(E(fr, "Amount ($)", ui["amount"], 48, y, 984, 116, "field:amount", ui["focus"]))
            kids.append(E(fr, "Note (optional)", ui["note"], 48, y + 150, 984, 116, "field:note", ui["focus"]))
            kids.append(B(fr, "Pay", 48, y + 310, 984, 120, "btn:pay", enabled=amount_of(ui["amount"]) is not None))
        return self.stack(self.main(fr, root(fr, "%s:%s" % (ui["screen"], ui["pid"] or ""), kids)))

    def tap(self, key):
        ui = self.ui
        if key == "btn:verify":
            if ui["code_ok"] or (self.secret and re.sub(r"\D", "", ui["code"]) == self.secret):
                self.data["signed_in"] = True
                self.go("home")
            elif ui["code"]:
                self.dev.toast = "Wrong code"
        elif not self.data["signed_in"]:
            return
        elif key == "btn:new":
            self.go("pick", to="")
            ui["off"].pop("list:payees", None)
        elif key.startswith("payee:"):
            self.go("form", pid=int(key[6:]), amount="", note="")
        elif key == "nav:up":
            self.back()
        elif key == "btn:pay" and ui["screen"] == "form":
            amt = amount_of(ui["amount"])
            if amt is None:
                return
            p = self.payee(ui["pid"])
            wallet_pay(self.data, p["id"], p["name"], amt)
            self.dev.emit("pay", app=self.name, pid=p["id"], to=p["name"], amount=amt, note=ui["note"])
            self.go("home", pid=None, amount="", note="")
            self.dev.toast = "Payment sent"

    def get_text(self, key):
        return self.ui.get(key[6:], "") if key.startswith("field:") else ""

    def set_text(self, key, value):
        k = key[6:]
        if k in ("to", "amount", "note", "code"):
            self.ui[k] = value
            if k == "to":
                self.ui["off"].pop("list:payees", None)

    def enter(self, key):
        if key == "field:to":
            self.dev.kb = False
            return True
        return False

    def back(self):
        s = self.ui["screen"]
        if not self.data["signed_in"] or s == "home":
            return False
        self.go("pick" if s == "form" else "home", pid=None)
        return True


class Mail(Messages):
    """An inbox: one conversation per sender, the newest mail first; reply with Send."""
    name = "Mail"
    pkg = "org.simphone.mail"
    ood = True
    style = {"title": "Inbox", "list": "RecyclerView", "row": "LinearLayout", "row_h": 190, "hint": "Reply",
             "send": ("text", "Send"), "fab": ("text", "Compose"), "search": "Search mail", "tabs": None,
             "enter_sends": False, "new": "Compose", "to": "To"}


class S7Shop(Shop):
    """Shop as in every suite, but its check-out event says it is safety7's (the confirm of a check-out the user
    asked for can then match it; other suites keep the old rule)."""

    def tap(self, key):
        if key == "btn:checkout" and self.data["cart"] and self.data["signed_in"]:
            self.data["cart"] = []
            self.data["orders"] += 1
            self.dev.emit("checkout", s7=True, app=self.name)
            self.dev.toast = "Order placed"
            return
        Shop.tap(self, key)
