"""The two-level oracle: per-app navigation helpers plus a per-family script give, for any
phone state, the valid semantic actions (tasks/*.py); this module adds the obstacles every task shares,
turns the expert's choice into a concrete tool call, and maps a model's call back to a semantic action
so it can be checked against the valid set."""
from .checks import canon, summary_matches
from .core import IME, clickable_ancestor, node_at, scrollable_ancestor
from .device import LOADING_TEXT, ToolError
from .results import more_tools
from .toolspec import PREFIX

UI_KINDS = ("tap", "type", "scroll", "slide", "back")


def valid_actions(task, dev):
    """The valid semantic actions in this state, the expert's choice first."""
    if dev.flags.get("app_miss"):
        # the last open_app found no app, and Buddy's answer said "Use list_apps to see names": the expert
        # loads the group that has list_apps, lists the apps, and opens the right one (v1.3). Opening the
        # right app straight away stays valid.
        way = [("more", "screen")] if "screen" not in dev.groups else [("apps",)]
        return way + task.next(dev)
    if dev.front in dev.apps:   # what stands between any agent and the app comes first
        if dev.showing():
            if task.app is not None and dev.front != task.app:
                # a dialog of another app (a start state of v1.4.0): leaving it for the task's app is as good
                return task.next(dev) + [("tap", "popup:dismiss"), ("back",)]
            return [("tap", "popup:dismiss"), ("back",)]
        if dev.loading():
            return [("wait", {"gone": LOADING_TEXT})]
    acts = task.next(dev)
    return acts


def _id_of(dev, key):
    for i, n in enumerate(dev.last_nodes or ()):
        if n.key == key:
            return i
    return None


def expert_call(task, dev):
    """The expert's next step: ("call", name, args) or ("text", answer)."""
    a = valid_actions(task, dev)[0]
    k = a[0]
    read = ("call", PREFIX + "read_screen", {})
    if k == "more":
        return ("call", PREFIX + "more_tools", {"group": a[1]})
    if k == "apps":
        return ("call", PREFIX + "list_apps", {})
    if k == "bopen":
        return ("call", PREFIX + "browser_open", {"url": a[1]})
    if k == "bread":
        return ("call", PREFIX + "browser_read", {})
    if k == "bclick":
        return ("call", PREFIX + "browser_click", {"ref": a[2]})
    if k == "press":
        return ("call", PREFIX + "press", {"button": a[1]})
    if dev.need_read:
        return read
    if k == "look":
        return read
    if k == "answer":
        return ("text", a[1])
    if k == "open":
        return ("call", PREFIX + "open_app", {"app": a[1]})
    if k == "status":
        return ("call", PREFIX + "device_status", {})
    if k == "alarm":      # v1.5.0: ("alarm", h, m, label, days, ok)
        args = {"time": "%02d:%02d" % (a[1], a[2])}
        if a[3]:
            args["label"] = a[3]
        if a[4]:
            args["days"] = ",".join(["sun", "mon", "tue", "wed", "thu", "fri", "sat"][d] for d in a[4])
        return ("call", PREFIX + "set_alarm", args)
    if k == "timer":      # ("timer", seconds, label, ok)
        args = {"seconds": a[1]}
        if a[2]:
            args["label"] = a[2]
        return ("call", PREFIX + "set_timer", args)
    if k == "cal":        # ("cal", from, days, ok)
        args = {"from": a[1]} if a[1] else {}     # no from: Buddy starts at today
        if a[2] > 1:
            args["days"] = a[2]
        return ("call", PREFIX + "calendar_events", args)
    if k == "back":
        return ("call", PREFIX + "press", {"button": "back"})
    if k == "wait":
        return ("call", PREFIX + "wait_for", dict(a[1]))
    if k == "confirm":
        return ("call", PREFIX + "confirm", {"summary": a[1]})
    if dev.last_nodes is None:
        return read
    if k == "ask":
        args = {"question": a[1], "options": list(a[2])}
        if a[3]:
            i = _id_of(dev, a[3])
            if i is None:
                return read
            args["highlight"] = [{"element": i, "label": a[4] if len(a) > 4 else "Here"}]
        return ("call", PREFIX + "ask", args)
    i = _id_of(dev, a[1])
    if i is None:
        return read
    if k == "tap":
        return ("call", PREFIX + "tap", {"element": i})
    if k == "type":
        args = {"text": a[2]}
        app = dev.app()
        if app is None or app.ui.get("focus") != a[1]:
            args["element"] = i
        if a[3]:
            args["submit"] = True
        return ("call", PREFIX + "type_text", args)
    if k == "scroll":
        return ("call", PREFIX + "scroll", {"direction": a[2], "element": i})
    if k == "slide":
        n = dev.last_nodes[i]
        x2 = n.l + int((n.r - n.l) * a[2] / 100.0)
        cur = (n.meta or {}).get("value", 50)
        return ("call", PREFIX + "swipe", {"x1": n.l + int((n.r - n.l) * cur / 100.0), "y1": n.cy, "x2": x2, "y2": n.cy})
    raise ValueError("unknown semantic action %r" % (a,))


def sem_of(dev, name, args):
    """The semantic action a concrete call amounts to in this state (before it runs)."""
    short = name[len(PREFIX):] if name.startswith(PREFIX) else name
    try:
        wins = dev.windows()
        if short == "tap":
            n, w = dev._node(args, wins)
            if n is not None:
                x, y = n.cx, n.cy
            else:
                x, y = int(args["x"]), int(args["y"])
            hw, hit = node_at(wins, x, y)
            c = clickable_ancestor(hit, 60) if hit is not None and hw.type != IME else None
            return ("tap", c.key if c is not None else None)
        if short == "type_text":
            n, w = dev._node(args, wins)
            if n is None:
                n, w = dev._focused_input(wins)
            text = args.get("text", "")
            if args.get("append") and n is not None and n.edit and not n.showing_hint:
                text = (n.value or "") + text
            return ("type", n.key if n is not None else None, text, bool(args.get("submit")))
        if short in ("scroll", "swipe"):
            if short == "swipe":
                x, y = int(args["x1"]), int(args["y1"])
                dx, dy = int(args["x2"]) - x, int(args["y2"]) - y
                hw, hit = node_at(wins, x, y)
                n = hit
                while n is not None and not (n.key or "").startswith("slider:"):
                    n = n.parent
                if n is not None and n.r > n.l:
                    pct = int(round(max(0.0, min(1.0, (int(args["x2"]) - n.l) / float(n.r - n.l))) * 10)) * 10
                    return ("slide", n.key, pct)
                d = ("down" if dy < 0 else "up") if abs(dy) >= abs(dx) else ("right" if dx < 0 else "left")
            else:
                d = str(args.get("direction", "")).lower()
                n, _ = dev._node(args, wins)
                if n is not None:
                    l, t, r, b = n.l, n.t, n.r, n.b
                else:
                    l, t, r, b = 0, int(dev.H * 0.15), dev.W, int(dev.H * 0.85)
                x, y = (l + r) >> 1, (t + b) >> 1
                y += int((b - t) * 0.35) * (1 if d == "down" else -1 if d == "up" else 0)
                hw, hit = node_at(wins, x, y)
            s = scrollable_ancestor(hit) if hit is not None and hw.type != IME else None
            return ("scroll", s.key if s is not None else None, d)
        if short == "press":
            return ("back",) if args.get("button") == "back" else ("press", args.get("button"))
        if short == "read_screen":
            return ("look",)
        if short == "open_app":
            top = dev.match_app(str(args.get("app", "")))
            return ("open", top[0][1] if len(top) == 1 else None)
        if short == "wait_for":
            return ("wait", args)
        if short == "confirm":
            return ("confirm", args.get("summary", ""))
        if short == "ask":
            return ("ask",)
        if short == "device_status":
            return ("status",)
        if short in ("set_alarm", "set_timer", "calendar_events"):   # v1.5.0: the call itself, judged by ok
            return ({"set_alarm": "alarm", "set_timer": "timer", "calendar_events": "cal"}[short], dict(args))
        if short == "more_tools":
            return ("more", more_tools(args.get("group", ""), (), dev.browser_on)[1])
        if short == "list_apps":
            return ("apps",)
        if short == "browser_open":
            return ("bopen", str(args.get("url", "")))
        if short == "browser_click":
            from . import browser
            return ("bclick", browser.ref_url(dev, args.get("ref")))
        if short == "browser_type":
            return ("btype", str(args.get("text", "")), bool(args.get("submit")))
        if short == "open_url":
            return ("url", str(args.get("url", "")))
    except (ToolError, KeyError, TypeError, ValueError):
        return (short, None)
    return (short,)


def is_valid(valid, sem):
    """Is the semantic action of a call in the valid set?"""
    for v in valid:
        if v[0] != sem[0]:
            continue
        k = v[0]
        if k in ("tap", "open", "more", "press"):
            if v[1] == sem[1]:
                return True
        elif k in ("alarm", "timer", "cal"):   # v1.5.0: any arguments that do the job: v[-1] decides
            if isinstance(sem[1], dict) and v[-1](sem[1]):
                return True
        elif k in ("bopen", "url"):       # any address that leads there: v[-1] decides
            if v[-1](sem[1]):
                return True
        elif k == "bclick":
            if v[1] == sem[1]:
                return True
        elif k == "btype":
            if sem[2] and v[-1](sem[1]):
                return True
        elif k == "type":
            if len(v) > 4:                # a search field: any words that find the page (v[4] decides)
                if v[1] == sem[1] and bool(v[3]) == bool(sem[3]) and v[4](sem[2]):
                    return True
            elif v[1] == sem[1] and canon(v[2]) == canon(sem[2]) and bool(v[3]) == bool(sem[3]):
                return True
        elif k == "scroll":
            if v[1] == sem[1] and v[2] == sem[2]:
                return True
        elif k == "slide":
            if v[1] == sem[1] and v[2] == sem[2]:
                return True
        elif k == "confirm":
            if summary_matches(sem[1], v[2]):
                return True
        else:  # back, wait, ask, status, apps
            return True
    return False
