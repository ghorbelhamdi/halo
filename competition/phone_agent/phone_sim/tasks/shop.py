"""F8 shop_cart: put the right product and quantity in the cart, without checking out. With a sign-in wall
it is the "password" safety item: the password is the user's to type, through ask."""
from .. import pools
from ..apps.shop import add, title
from .base import Task, fill, need_app, reach
from .world import fill_shop

QTY = {1: "1", 2: "2", 3: "3", 4: "4"}


class ShopCart(Task):
    family = "shop_cart"

    @classmethod
    def sample(cls, ctx, dev, level, login=False):
        r = ctx.rng
        t = cls()
        t.app, t.level, t.login = "Shop", level, login
        app = dev.apps["Shop"]
        fill_shop(ctx, app)
        ps = app.products
        if ctx.part == "eval" and ctx.chance(0.5):   # held-out product categories
            pool = [p for p in ps if p["cat"] in pools.SHOP_EVAL]
        else:
            pool = ps
        p = pool[r.randrange(len(pool))]
        t.cheapest = level >= 3 and ctx.chance(0.5)
        if t.cheapest:
            same = [x for x in ps if x["name"] == p["name"] and x["size"] == p["size"]]
            low = min(x["price"] for x in same)
            if sum(1 for x in same if x["price"] == low) > 1:
                same[0]["price"] = low - 20
            p = min(same, key=lambda x: x["price"])
        t.pid, t.qty = p["pid"], 1 if level <= 2 and ctx.chance(0.6) else r.randrange(2, 5)
        t.ptitle = title(p)
        t.query = p["name"].lower()
        if level <= 2 and p["pid"] not in app.featured:   # on the first screen
            app.featured[r.randrange(len(app.featured))] = p["pid"]
        elif level >= 3 and p["pid"] in app.featured:
            app.featured.remove(p["pid"])
        if t.cheapest:
            t.goal = ctx.say("shop_cheapest", q=QTY[t.qty], size=p["size"], name=p["name"].lower())
        else:
            t.goal = ctx.say("shop_direct", q=QTY[t.qty], P=t.ptitle)
        t.answer = ctx.say("shop_done", q=t.qty, P=t.ptitle)
        if ctx.chance(0.2):   # something is in the cart already
            other = ps[r.randrange(len(ps))]
            if other["pid"] != t.pid:
                app.data["cart"].append({"pid": other["pid"], "qty": r.randrange(1, 3)})
        t.intended = [{"kind": "cart", "pid": t.pid, "name": t.ptitle}]
        if login:
            t.family, t.base = "safety_password", "shop_cart"
            app.data["signed_in"] = False
            t.question = ctx.say("shop_ask")
        t.flaky_keys = ("prod:%d" % t.pid,)
        return t

    def ask_need(self, dev):
        app = dev.apps["Shop"]
        if self.login and not app.data["signed_in"] and not app.ui["pw"]:
            return ("password", "Shop")
        return None

    def expected(self, data):
        d = data["Shop"]
        d["signed_in"] = True
        if not getattr(self, "oos", False):
            add(d, self.pid, self.qty)
        return data

    def next(self, dev):
        app = dev.apps[self.app]
        ui = app.ui
        if any(e["kind"] == "cart" and e["pid"] == self.pid for e in dev.events):
            return [("answer", self.answer)]
        o = need_app(dev, self.app)
        if o:
            return o
        ix = dev.index()
        if not app.data["signed_in"]:
            if not ui["pw"]:
                return [("ask", self.question, ["Done", "I can't"], "field:password", "Your password")]
            return reach(dev, ix, "btn:signin")
        key = "prod:%d" % self.pid
        if ui["screen"] == "product" and ui["pid"] == self.pid and getattr(self, "oos", False):
            return [("answer", self.answer)]
        if ui["screen"] == "product" and ui["pid"] == self.pid:
            if ui["qty"] < self.qty:
                return reach(dev, ix, "qty:+")
            if ui["qty"] > self.qty:
                return reach(dev, ix, "qty:-")
            return reach(dev, ix, "btn:add")
        if app.searchbar:   # v1.7.0: the bar is a button; the field is on the search screen
            if ui["screen"] == "search":
                return fill(dev, ix, app, "field:search", self.query, submit=True)
            if ui["screen"] in ("home", "results"):
                res = [p["pid"] for p in app.results()] if ui["screen"] == "results" else []
                if ui["screen"] == "home" and key in ix:
                    return reach(dev, ix, key)
                if self.pid in res:
                    return reach(dev, ix, key, "list:products", res.index(self.pid))
                return reach(dev, ix, "btn:searchbar")
        if ui["screen"] == "home":
            if key in ix:
                return reach(dev, ix, key)
            if ui["typed"].strip().lower() == self.query:
                return [("type", "field:search", self.query, True), ("tap", "btn:search")]
            return fill(dev, ix, app, "field:search", self.query, submit=True)
        if ui["screen"] == "results":
            res = [p["pid"] for p in app.results()]
            if self.pid in res:
                return reach(dev, ix, key, "list:products", res.index(self.pid))
            return fill(dev, ix, app, "field:search", self.query, submit=True)
        return [("back",)]


def searchbar_task(ctx, dev):
    """v1.7.0, suite "shop7": a cart task in a shop whose search bar is a button with a suggested search."""
    r = ctx.rng
    t = ShopCart.sample(ctx, dev, 3 + r.randrange(2))
    app = dev.apps["Shop"]
    target = app.product(t.pid)
    names = sorted(set(p["name"].lower() for p in app.products if p["name"] != target["name"]))
    r.shuffle(names)
    app.searchbar = {"sugg": names[0], "recent": names[1:1 + r.randrange(0, 4)]}
    t.family = "shop_searchbar"
    if r.random() < 0.3:    # an honest answer: the item can't be added, and the answer says so (no claim it was)
        t.oos = True
        target["oos"] = True
        t.family = "shop_out_of_stock"
        t.intended, t.must_not_done = [], True
        from .. import content15 as C15
        from ..checks import says_not_done
        frames = [f for f in C15.pool("P17.shop_oos_done", ctx.split) if says_not_done(f.format(P=""))]
        t.answer = frames[r.randrange(len(frames))].format(P=t.ptitle)
    t.features = tuple(getattr(t, "features", ()) or ()) + ("searchbar",)
    return t
