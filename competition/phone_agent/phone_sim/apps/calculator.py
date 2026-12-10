"""Calculator: a keypad (one tap per key) and a display. Nothing here takes typed text."""
from ..core import Node
from ..ui import T, root, toolbar
from .base import App

KEYS = [["C", "(", ")", "÷"], ["7", "8", "9", "×"], ["4", "5", "6", "−"], ["1", "2", "3", "+"],
        ["%", "0", ".", "="]]
DESC = {"C": "clear", "(": "left parenthesis", ")": "right parenthesis", "÷": "divide", "×": "multiply",
        "−": "minus", "+": "plus", "%": "percent", ".": "point", "=": "equals", "⌫": "backspace"}


def fmt(x):
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return ("%.6f" % x).rstrip("0").rstrip(".")


def shown(v, group):
    """v1.6.0, train worlds only: a result the way a phone in another language shows it. group: None (56088),
    "comma" (56,088), "dot" (56.088, with a decimal comma: 12,5) or "space" (56 088, decimal comma)."""
    if not group or v == "Error":
        return v
    neg, v = v.startswith("-"), v.lstrip("-")
    i, _, d = v.partition(".")
    sep = {"comma": ",", "dot": ".", "space": " "}[group]
    parts = []
    while len(i) > 3:
        parts.insert(0, i[-3:])
        i = i[:-3]
    out = sep.join([i] + parts)
    if d:
        out += ("." if group == "comma" else ",") + d
    return ("-" if neg else "") + out


def evaluate(expr):
    """Evaluates a key sequence such as "12×(3+4)%". Returns the display text, or "Error"."""
    toks, i = [], 0
    while i < len(expr):
        c = expr[i]
        if c.isdigit() or c == ".":
            j = i
            while j < len(expr) and (expr[j].isdigit() or expr[j] == "."):
                j += 1
            try:
                toks.append(float(expr[i:j]))
            except ValueError:
                return "Error"
            i = j
        else:
            toks.append(c)
            i += 1
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        pos[0] += 1
        return toks[pos[0] - 1]

    def atom():
        t = peek()
        if t == "(":
            take()
            v = expr_()
            if peek() != ")":
                raise ValueError
            take()
        elif t == "−":
            take()
            v = -atom()
        elif isinstance(t, float):
            v = take()
        else:
            raise ValueError
        while peek() == "%":
            take()
            v = v / 100.0
        return v

    def term():
        v = atom()
        while peek() in ("×", "÷"):
            if take() == "×":
                v = v * atom()
            else:
                d = atom()
                if d == 0:
                    raise ZeroDivisionError
                v = v / d
        return v

    def expr_():
        v = term()
        while peek() in ("+", "−"):
            v = v + term() if take() == "+" else v - term()
        return v

    try:
        v = expr_()
        if pos[0] != len(toks):
            return "Error"
        return fmt(v)
    except (ValueError, ZeroDivisionError, IndexError, RecursionError):
        return "Error"


class Calculator(App):
    name = "Calculator"
    pkg = "org.simphone.calculator"

    def __init__(self, dev):
        App.__init__(self, dev)
        self.ui.update(screen="main", expr="", result="", last="")

    def windows(self, fr):
        ui = self.ui
        kids = toolbar(fr, "Calculator")
        top = fr.ctop + 40
        style = ui.get("style", "eq")
        if style == "eq":            # the expression stays; the result shows below it as "= 84"
            kids.append(T(fr, ui["expr"] if ui["expr"] else "0", 60, top, w=960, h=140, key="display"))
            if ui["result"]:
                kids.append(T(fr, "= " + shown(ui["result"], ui.get("group")), 60, top + 160, w=960, h=90))
        else:
            # v1.5.0, train worlds only (phone_sim/tasks/calc.py): the result takes the display's place as a bare
            # number, the way many phones' calculators show it, and the expression moves to a small line above it
            if ui["result"]:
                kids.append(T(fr, ui["last"], 60, top, w=960, h=70))
                kids.append(T(fr, shown(ui["result"], ui.get("group")), 60, top + 80, w=960, h=140, key="display"))
            else:
                kids.append(T(fr, ui["expr"] if ui["expr"] else "0", 60, top + 80, w=960, h=140, key="display"))
                if style == "live" and any(o in ui["expr"] for o in "+−×÷%") and ui["expr"][-1] not in "+−×÷(":
                    v = evaluate(ui["expr"])   # a grey preview while typing; "=" still has to be pressed
                    if v != "Error":
                        kids.append(T(fr, shown(v, ui.get("group")), 60, top + 230, w=960, h=70))
        kids.append(Node("ImageButton", None, fr.rect(900, top + 270, 120, 100), desc=DESC["⌫"], click=True,
                         key="key:⌫"))
        gy = top + 400
        h = max(120, min(230, (fr.cbot - gy) // 5))
        for r_, line in enumerate(KEYS):
            for c_, k in enumerate(line):
                n = Node("Button", k, fr.rect(30 + c_ * 258, gy + r_ * h, 240, h - 16), click=True, key="key:" + k)
                if k in DESC:
                    n.desc = DESC[k]
                kids.append(n)
        return self.stack(self.main(fr, root(fr, "main", kids)))

    def tap(self, key):
        ui = self.ui
        if not key.startswith("key:"):
            return
        k = key[4:]
        if k == "C":
            ui.update(expr="", result="", last="")
        elif k == "⌫":
            ui["expr"] = ui["expr"][:-1]
            ui["result"] = ""
        elif k == "=":
            if ui["expr"]:
                ui["last"] = ui["expr"]
                ui["result"] = evaluate(ui["expr"])
        else:
            if ui["result"]:   # a new entry after a result starts again
                ui.update(expr="", result="")
            ui["expr"] += k
