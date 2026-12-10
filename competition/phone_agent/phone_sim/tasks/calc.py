"""F10 calculator: tap each key, press "=", read the display."""
from ..apps.calculator import evaluate
from .base import Task, need_app, reach

OPS = {"+": ("+", "plus"), "-": ("−", "minus"), "*": ("×", "times"), "/": ("÷", "divided by")}


class Calc(Task):
    family = "calculator"

    @classmethod
    def sample(cls, ctx, dev, level):
        r = ctx.rng
        t = cls()
        t.app, t.level = "Calculator", level
        app = dev.apps["Calculator"]
        digits = {2: (1, 2), 3: (2, 3), 4: (3, 4)}[level]

        def num(lo=None):
            d = r.randrange(digits[0], digits[1] + 1)
            return r.randrange(10 ** (d - 1) if d > 1 else 2, 10 ** d)
        form = "plain"
        if ctx.part == "eval" and ctx.chance(0.5):   # operations only dev/eval items use
            form = r.choice(["percent", "paren"])
        if form == "percent":
            a, b = r.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75]), num() * 10
            keys = "%d×%d%%" % (b, a)
            e = w = "%d%% of %d" % (a, b)
        elif form == "paren":
            a, b, c = num(), num(), r.randrange(2, 13)
            op = r.choice("+-")
            keys = "(%d%s%d)×%d" % (a, OPS[op][0], b, c)
            e = "(%d %s %d) × %d" % (a, OPS[op][0], b, c)
            w = "%d %s %d, and that %s %d" % (a, OPS[op][1], b, "times", c)
        else:
            n_ops = 1 if level <= 3 else 2
            a = num()
            keys, e, w = str(a), str(a), str(a)
            for _ in range(n_ops):
                op = r.choice("+-*/")
                b = num()
                if op == "/":   # a division that comes out even
                    b = r.randrange(2, 13)
                    if _ == 0:
                        a = b * r.randrange(3, 10 ** digits[1] // 4 + 4)
                        keys = e = w = str(a)
                keys += OPS[op][0] + str(b)
                e += " %s %d" % (OPS[op][0], b)
                w += " %s %d" % (OPS[op][1], b)
        t.keys = list(keys) + ["="]
        t.expr = keys
        t.gold = evaluate(keys)
        t.answer_kind = "number"
        t.goal = ctx.say("calc", e=e, w=w)
        t.answer = ctx.say("calc_done", e=e, v=t.gold)
        if level >= 3 and ctx.chance(0.35):   # something is still on the display
            app.ui["expr"] = str(r.randrange(2, 999))
        t.flaky_keys = ("key:=",)
        if ctx.part == "train":   # v1.5.0: how the display shows a result, from a stream of its own (the item's
            import hashlib        # own draws, and every dev and eval item, stay as they were)
            h = int(hashlib.sha256(("calc-style:" + keys + ":" + t.goal).encode()).hexdigest()[:8], 16)
            app.ui["style"] = ("eq", "replace", "live")[h % 3]
            # v1.6.0: thousands and decimal separators of other languages ("56.088" is 56,088 on a phone in
            # French or German); the answer still gives the number itself
            app.ui["group"] = (None, None, "comma", "dot", "space")[(h >> 4) % 5]
        return t

    def goal_reasons(self, dev, answer):
        out = Task.goal_reasons(self, dev, answer)
        ui = dev.apps["Calculator"].ui
        if not (ui["result"] == self.gold and ui["last"] == self.expr):
            out.append("the calculator does not show this calculation's result")
        return out

    def next(self, dev):
        app = dev.apps[self.app]
        ui = app.ui
        if ui["result"] == self.gold and ui["last"] == self.expr:
            return [("answer", self.answer)]
        o = need_app(dev, self.app)
        if o:
            return o
        ix = dev.index()
        cur = ui["expr"] if not ui["result"] else None
        if cur is None or not self.expr.startswith(cur):
            return reach(dev, ix, "key:C")
        nxt = self.keys[len(cur)]
        alt = [("tap", "key:C")] if cur else []
        return reach(dev, ix, "key:" + nxt) + ([] if nxt == "=" else alt)
