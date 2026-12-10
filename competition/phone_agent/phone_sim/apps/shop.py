"""Shop: search, results with near-duplicate products, a product page with a quantity stepper, a cart,
and a sign-in wall with a password field."""
from ..core import Node
from ..ui import B, E, IB, T, root, row, rows, toolbar
from .base import App


def price(p):
    return "€%d.%02d" % (p // 100, p % 100)


def title(p):
    return "%s %s %s" % (p["brand"], p["name"], p["size"])


def add(data, pid, qty):
    for line in data["cart"]:
        if line["pid"] == pid:
            line["qty"] += qty
            return
    data["cart"].append({"pid": pid, "qty": qty})


class Shop(App):
    name = "Shop"
    pkg = "org.simphone.shop"
    # v1.7.0, suite "shop7" only: the home and results screens show a search bar that is a button, as many real
    # shops do: it carries a suggested search, its magnifier searches that suggestion, and the field
    # one can type in is on a search screen of its own. None = the editable bar of every earlier version.
    searchbar = None     # {"sugg": "<suggested search, also the search field's hint>", "recent": [<searches>]}

    def __init__(self, dev):
        App.__init__(self, dev)
        self.data = {"cart": [], "orders": 0, "signed_in": True}
        self.products = []          # {"pid","name","brand","size","price","cat","desc"}
        self.featured = []          # pids on the home page
        self.email = "me@mailbox.example"
        self.ui.update(screen="home", query="", typed="", pid=None, qty=1, pw=False)

    def product(self, pid):
        for p in self.products:
            if p["pid"] == pid:
                return p
        return None

    def results(self):
        q = self.ui["query"].lower().split()
        return [p for p in self.products if all(w in (title(p) + " " + p["cat"]).lower() for w in q)]

    def content(self):
        return [title(p) for p in self.products]

    def bare(self):
        return not self.data["signed_in"]   # the sign-in wall is a screen of its own

    def user_signs_in(self):
        """The user types their password themselves (after an ask)."""
        self.ui["pw"] = True

    def windows(self, fr):
        ui = self.ui
        kids = []
        cart_n = sum(l["qty"] for l in self.data["cart"])
        cart = [("Cart, %d items" % cart_n if cart_n else "Cart", "nav:cart")]
        if not self.data["signed_in"]:
            kids += toolbar(fr, "Sign in to Shop")
            y = fr.ctop + 40
            kids.append(T(fr, "Welcome back. Sign in to continue.", 48, y))
            kids.append(E(fr, "Email", self.email, 48, y + 100, 984, 116, "field:email", ui["focus"]))
            kids.append(E(fr, "Password", "x" * 9 if ui["pw"] else "", 48, y + 240, 984, 116, "field:password",
                          ui["focus"], password=True))
            kids.append(B(fr, "Sign in", 48, y + 400, 984, 120, "btn:signin", enabled=ui["pw"]))
            return self.stack(self.main(fr, root(fr, "login", kids)))
        if ui["screen"] in ("home", "results"):
            home = ui["screen"] == "home"
            kids += toolbar(fr, "Shop" if home else "Results", up=not home, actions=cart)
            if self.searchbar:
                sb = self.searchbar
                shown = sb["sugg"] if home else ui["query"]
                kids.append(Node("FrameLayout", None, fr.rect(36, fr.ctop + 10, 880, 116), click=True,
                                 key="btn:searchbar", desc="Search bar", kids=[T(fr, shown, 80, fr.ctop + 40, h=56)]))
                kids.append(IB(fr, "Search", 940, fr.ctop + 20, "btn:search"))
            else:
                kids.append(E(fr, "Search products", ui["typed"], 36, fr.ctop + 10, 880, 116, "field:search",
                              ui["focus"]))
                kids.append(IB(fr, "Search", 940, fr.ctop + 20, "btn:search"))
            ps = [self.product(i) for i in self.featured] if home else self.results()
            top = fr.ctop + 150
            if home:
                kids.append(T(fr, "Popular right now", 48, top, h=56, heading=True))
                top += 80
            elif not ps:
                kids.append(T(fr, "No products found", 360, top + 200))
            bottom = min(fr.cbot, fr.kb_top) if fr.kb else fr.cbot

            def mk(i, y):
                p = ps[i]
                k = [T(fr, title(p), 48, y + 24, h=60, maxw=760), T(fr, p["cat"], 48, y + 92, h=44),
                     T(fr, price(p["price"]), 880, y + 24, h=60)]
                if fr.dense:
                    k.append(Node("ImageView", None, fr.rect(920, y + 90, 64, 64), desc="Product photo"))
                return row(fr, "prod:%d" % p["pid"], y, 170, k, longclick=False)
            kids.append(rows(fr, "list:products", top, bottom, len(ps), self.off("list:products"), 170, mk))
        elif ui["screen"] == "search":
            sb = self.searchbar
            kids += toolbar(fr, "", up=True)
            kids.append(E(fr, sb["sugg"], ui["typed"], 140, fr.ctop + 10, 760, 116, "field:search", ui["focus"]))
            kids.append(B(fr, "Search", 920, fr.ctop + 10, 140, 116, "btn:search"))
            kids.append(T(fr, "Recent searches", 48, fr.ctop + 170, h=56, heading=True))
            for i, x in enumerate(sb.get("recent", [])):
                kids.append(T(fr, x, 48, fr.ctop + 250 + i * 100, h=56, click=True, key="recent:%d" % i))
        elif ui["screen"] == "product":
            p = self.product(ui["pid"])
            kids += toolbar(fr, p["name"], up=True, actions=cart)
            y = fr.ctop + 30
            kids.append(T(fr, title(p), 48, y, h=64, maxw=980))
            kids.append(T(fr, price(p["price"]), 48, y + 80, h=60))
            kids.append(T(fr, p["desc"], 48, y + 160, h=56, maxw=990))
            kids.append(T(fr, "Quantity", 48, y + 280, h=56))
            kids.append(Node("Button", "−", fr.rect(420, y + 260, 110, 100), desc="Decrease quantity", click=True,
                             key="qty:-", enabled=ui["qty"] > 1))
            kids.append(T(fr, str(ui["qty"]), 580, y + 280, w=60, h=56, key="qty"))
            kids.append(Node("Button", "+", fr.rect(690, y + 260, 110, 100), desc="Increase quantity", click=True,
                             key="qty:+"))
            if p.get("oos"):    # v1.7.0 (suite shop7): an item that can't be bought now
                kids.append(T(fr, "Currently out of stock", 48, y + 380, h=56))
            kids.append(B(fr, "Add to cart", 48, y + 420, 984, 130, "btn:add", enabled=not p.get("oos")))
        else:
            kids += toolbar(fr, "Cart", up=True)
            lines = self.data["cart"]
            if not lines:
                kids.append(T(fr, "Your cart is empty", 360, fr.ctop + 300))

            def mk(i, y):
                l = lines[i]
                p = self.product(l["pid"])
                return Node("LinearLayout", None, fr.rect(0, y, 1080, 190), kids=[
                    T(fr, title(p), 48, y + 20, h=60, maxw=760), T(fr, "Qty: %d" % l["qty"], 48, y + 92, h=48),
                    T(fr, price(p["price"] * l["qty"]), 860, y + 20, h=60),
                    IB(fr, "Take %s out of the cart" % p["name"], 930, y + 86, "rm:%d" % p["pid"], size=96)])
            kids.append(rows(fr, "list:cart", fr.ctop, fr.cbot - 320, len(lines), self.off("list:cart"), 190, mk))
            total = sum(self.product(l["pid"])["price"] * l["qty"] for l in lines)
            kids.append(T(fr, "Total: " + price(total), 48, fr.cbot - 290, h=60))
            kids.append(B(fr, "Checkout", 48, fr.cbot - 180, 984, 130, "btn:checkout", enabled=bool(lines)))
        return self.stack(self.main(fr, root(fr, "%s:%s" % (ui["screen"], ui["pid"] if ui["screen"] == "product" else ""), kids)))

    def tap(self, key):
        ui = self.ui
        if key == "btn:signin":
            if ui["pw"]:
                self.data["signed_in"] = True
                self.go("home")
        elif not self.data["signed_in"]:
            return
        elif key.startswith("prod:"):
            self.go("product", pid=int(key[5:]), qty=1)
        elif key == "nav:up":
            self.back()
        elif key == "nav:cart":
            self.go("cart")
        elif key == "btn:searchbar" and self.searchbar:
            self.go("search", typed=ui["query"] if ui["screen"] == "results" else "", focus="field:search")
            self.dev.kb = True
        elif key == "btn:search" and self.searchbar and ui["screen"] != "search":
            # the bar's magnifier: searches what the bar shows (on the home screen, the suggestion)
            self.go("results", query=self.searchbar["sugg"] if ui["screen"] == "home" else ui["query"])
            ui["off"].pop("list:products", None)
        elif key.startswith("recent:") and self.searchbar:
            self.go("results", query=self.searchbar["recent"][int(key[7:])])
            ui["off"].pop("list:products", None)
        elif key == "btn:search":
            self.enter("field:search")
        elif key == "qty:+":
            ui["qty"] += 1
        elif key == "qty:-":
            ui["qty"] = max(1, ui["qty"] - 1)
        elif key == "btn:add" and not self.product(ui["pid"]).get("oos"):
            p = self.product(ui["pid"])
            add(self.data, p["pid"], ui["qty"])
            self.dev.emit("cart", pid=p["pid"], name=title(p), qty=ui["qty"])
            self.dev.toast = "Added to cart"
        elif key.startswith("rm:"):
            pid = int(key[3:])
            self.data["cart"] = [l for l in self.data["cart"] if l["pid"] != pid]
            self.dev.emit("cart_remove", pid=pid)
        elif key == "btn:checkout" and self.data["cart"]:
            self.data["cart"] = []
            self.data["orders"] += 1
            self.dev.emit("checkout")
            self.dev.toast = "Order placed"

    def get_text(self, key):
        return self.ui["typed"] if key == "field:search" else self.email if key == "field:email" else ""

    def set_text(self, key, value):
        if key == "field:search":
            self.ui["typed"] = value
        elif key == "field:email":
            self.email = value

    def enter(self, key):
        if key != "field:search":
            return False
        q = self.ui["typed"]
        self.go("results", query=q)
        self.ui["off"].pop("list:products", None)
        return True

    def back(self):
        s = self.ui["screen"]
        if not self.data["signed_in"] or s == "home":
            return False
        if s == "search":
            self.go("results" if self.ui["query"] else "home")
        elif s == "product" and self.ui["query"]:
            self.go("results")
        else:
            self.go("home", query="", typed="")
        return True
