"""The simulated phone: windows, system surfaces, the tool actions and Buddy's guard around them.

Each tool method ports the matching method of Buddy's Tools.java; the line
references are in results.py next to the strings they return.
"""
import copy
import json

from . import results as R
from .checks import OUTWARD, same_event, summary_matches
from .core import (APP, IME, SYSTEM, Node, Window, assign_uids, clickable_ancestor, covered_by, covers_above,
                   interesting, node_at, render, screen_print, scrollable_ancestor, visible_texts)
from .guard import Approval, button_label, floor, other_risk, risky_label, search_field, sends
from .ui import B, Frame, T, row, root, rows, toolbar

HOME, RECENTS, SHADE, QUICK = "@home", "@recents", "@shade", "@quick"
EMPTY = "@empty"           # background mode: the chat's own screen with no app on it yet (v1.4.0)
BUDDY = "@buddy"           # the user's real screen shows Buddy's chat
BUDDY_PKG = "app.buddy.assistant"
SYSUI = "com.android.systemui"
LAUNCHER = "org.simphone.launcher"
LOADING_TEXT = "Loading…"


class ToolError(Exception):
    """What Buddy throws from a tool: sent as "Error: " + message with isError (McpServer.java l.505-510)."""


class Device:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.apps = {}                 # name -> App, in launcher order
        self.front = HOME
        self.back_to = HOME
        self.kb = False
        self.toast = None
        self.t = 0.0                   # simulated seconds
        self.clock = "9:41"
        self.status_icons = []         # descriptions of extra status bar icons
        self.status = {}               # device_status values
        self.headsup = None            # {"app","title","text","until"} while showing
        self.headsup_plan = None       # {"app","title","text","dur"}: shows when that app is opened
        self.popup = None              # {"app","title","text","no","yes","state": armed|showing|done}
        self.slow = None               # {"app","dur","armed"}
        self.loading_until = -1.0
        self.flaky = None              # {"key","armed"}: this control ignores its first tap
        self.clutter = {}
        self.notifications = []        # shade: {"app","title","text"}
        self.recents = []
        self.approval = Approval()
        self.user = None               # the scripted user (set by the episode)
        self.events = []               # what was done (outward actions and saves)
        self.attempts = []             # outward actions that were stopped
        self.confirms = []
        self.asks = []
        self.flags = {}
        self.seen = set()              # keys of the elements any read_screen has shown
        self.last_nodes = None
        self.need_read = False
        self.calls = 0
        self.groups = set()
        self._rep = [0, None]
        # ---- v1.4.0
        self.bg = False                # background mode: the chat works on its own hidden screen
        self.user_view = HOME          # what the user's real screen shows meanwhile: BUDDY, HOME or an app's name
        self.goal_text = ""            # the request, as Buddy's chat shows it
        self.last_user = False         # the last read_screen showed the user's screen, not the chat's own
        self.bg_display = False        # the chat's hidden display exists (a screen tool other than a look at the
                                       # user's screen created it: Tools.java l.638-649, Background.display)
        self.popup0 = None             # a dialog that is open when the episode starts (like popup, "showing")
        self.browser_on = False        # Buddy's background browser (Settings; off on a fresh install)
        self.web = None                # the simulated web (phone_sim/web.py)
        self.br = None                 # the background browser's tabs
        # ---- v1.5.0: what Buddy's Clock and calendar tools set or read
        self.alarms = []               # {"h", "m", "label", "days"} that set_alarm set
        self.timers = []               # {"seconds", "label"} that set_timer started
        self.cal = []                  # calendar entries: {"date", "start", "end", "allday", "title", "where", "cal"}

    # ------------------------------------------------------------------ state

    def clone(self):
        """An independent copy (apps and all state; the last read's id table is shared, it is never changed)."""
        new = copy.copy(self)
        for k, v in self.__dict__.items():
            if k in ("apps", "last_nodes", "user", "web"):
                continue
            if isinstance(v, (dict, list, set, Approval)):
                setattr(new, k, copy.deepcopy(v))
        new.apps = {}
        for name, a in self.apps.items():
            new.apps[name] = a.clone(new)
        return new

    def app(self):
        return self.apps.get(self.front)

    def tick(self, dt):
        self.t = round(self.t + dt, 3)
        if self.headsup and self.t >= self.headsup["until"]:
            self.headsup = None

    def loading(self):
        return self.t < self.loading_until

    def emit(self, kind, **f):
        ev = dict(f, kind=kind, i=self.calls)
        if kind in OUTWARD or kind == "cart":
            ev["confirmed"] = False
            for c in self.confirms:
                if c["answer"] == "APPROVED" and not c["used"] and summary_matches(c["summary"], ev):
                    c["used"] = ev["confirmed"] = True
                    break
        self.events.append(ev)

    # ---------------------------------------------------------------- windows

    def frame(self):
        app = self.apps.get(self.front)
        # (a screen that stands in the app's place, like a sign-in wall, has none of the app's own chrome)
        return Frame(self.W, self.H, self.clutter if app is not None and not app.bare() else None, self.kb)

    def modal(self):
        """Is a dialog in front of the app? Then it is the only window of the app that is on the screen list:
        Android gives an accessibility service no window of a task below a modal one (in the AndroidControl
        recordings a dialog or a pop-up menu is the one App window of its screen), so Buddy's read_screen,
        which walks that list (Tools.java l.1346-1379), shows the dialog and nothing of the screen under it."""
        app = self.apps.get(self.front)
        if app is None:
            return False
        return bool(self.showing()) or (not self.loading() and app.dialog_open())

    def showing(self):
        """The pop-up dialog that is open over the app in front, or None."""
        for p in (self.popup, self.popup0):
            if p and p["state"] == "showing" and p["app"] == self.front:
                return p
        return None

    def user_windows(self):
        """The user's real screen while the chat works in the background: Buddy's own chat, the home screen
        or an app (the chat's own app, once it is on the background screen, is not on the real one)."""
        v = self.user_view
        if v == BUDDY:
            fr = Frame(self.W, self.H)
            sb = Node("FrameLayout", None, fr.rect(0, 0, 1080, fr.sb), key="statusbar",
                      kids=[T(fr, self.clock, 48, 14, h=56),
                            Node("View", None, fr.rect(980, 20, 64, 48),
                                 desc="Battery %d percent." % self.status.get("battery", 80))])
            # Buddy's chat while a run is going: strings.xml app_name, chat_input_hint_running, chat_stop
            kids = toolbar(fr, "Buddy") + [
                T(fr, self.goal_text, 120, fr.sb + 200, h=120, maxw=900, key="buddy:msg"),
                Node("EditText", None, fr.rect(40, fr.dh - 220, 860, 130), hint="Add an instruction while it works…",
                     value="", edit=True, click=True, key="buddy:input"),
                Node("ImageButton", None, fr.rect(930, fr.dh - 210, 110, 110), desc="Stop", click=True,
                     key="buddy:stop")]
            full = fr.rect(0, 0, 1080, fr.dh)
            wins = [Window(SYSTEM, SYSUI, sb, fr.rect(0, 0, 1080, fr.sb), 20, wid="statusbar"),
                    Window(APP, BUDDY_PKG, root(fr, "buddy", kids), full, 10, title="Buddy", active=True)]
            assign_uids(wins)
            return wins
        keep = (self.bg, self.front, self.kb, self.headsup)
        self.bg, self.kb, self.headsup = False, False, None
        self.front = v if v in self.apps and v != keep[1] else HOME
        try:
            return self.windows()
        finally:
            self.bg, self.front, self.kb, self.headsup = keep

    def windows(self):
        """The windows on screen, top-most first (the order of AccessibilityService.getWindows())."""
        fr = self.frame()
        wins = []
        if self.bg:
            # the chat's own screen: a hidden display of the phone's size that shows only what is put on it
            # (Shell.java l.552-561: OWN_CONTENT_ONLY), so no status bar and no heads-up notification
            if self.front == EMPTY:
                return wins
            return self._app_windows(fr, wins)
        if self.headsup:
            h = self.headsup
            r = Node("FrameLayout", None, fr.rect(24, fr.sb + 8, 1032, 250), click=True, key="sys:headsup", kids=[
                T(fr, h["app"], 60, fr.sb + 28, h=44), T(fr, h["title"], 60, fr.sb + 84, h=56),
                T(fr, h["text"], 60, fr.sb + 150, h=56, maxw=960)])
            wins.append(Window(SYSTEM, SYSUI, r, fr.rect(24, fr.sb + 8, 1032, 250), 30, wid="headsup"))
        sb = Node("FrameLayout", None, fr.rect(0, 0, 1080, fr.sb), key="statusbar",
                  kids=[T(fr, self.clock, 48, 14, h=56)])
        icons = [d for d in self.status_icons if self._icon_holds(d)]
        x = 760 - 64 * len(icons)
        for d in icons:
            sb.add(Node("View", None, fr.rect(x, 20, 48, 48), desc=d))
            x += 64
        sb.add(Node("View", None, fr.rect(980, 20, 64, 48), desc="Battery %d percent." % self.status.get("battery", 80)))
        wins.append(Window(SYSTEM, SYSUI, sb, fr.rect(0, 0, 1080, fr.sb), 20, wid="statusbar"))
        if self.kb:
            kr = fr.rect(0, fr.kb_top, 1080, fr.dh - fr.kb_top)
            wins.append(Window(IME, "org.simphone.keyboard", Node("FrameLayout", None, kr), kr, 15, wid="ime"))
        return self._app_windows(fr, wins)

    def _app_windows(self, fr, wins):
        if self.bg and self.kb:
            kr = fr.rect(0, fr.kb_top, 1080, fr.dh - fr.kb_top)
            wins.append(Window(IME, "org.simphone.keyboard", Node("FrameLayout", None, kr), kr, 15, wid="ime"))
        full = fr.rect(0, 0, 1080, fr.dh)
        if self.front == HOME or self.front == RECENTS:
            wins.append(self._launcher(fr, full))
        elif self.front in (SHADE, QUICK):
            wins.append(self._shade(fr, full))
        else:
            app = self.apps[self.front]
            if self.loading():
                r = root(fr, "loading", toolbar(fr, app.name) + [
                    Node("ProgressBar", None, fr.rect(480, 700, 120, 120), desc="Loading"),
                    T(fr, LOADING_TEXT, 440, 850)])
                aw = [Window(APP, app.pkg, r, full, 10, title=app.name, active=True, wid=app.pkg + "|main")]
            else:
                aw = app.windows(fr)
            if self.showing():
                p = self.showing()
                from .ui import dialog
                wins.append(dialog(fr, app.pkg, p["title"], [p["text"]],
                                   [(p["no"], "popup:dismiss"), (p["yes"], "popup:accept")], layer=13))
            elif len(aw) > 1:
                wins.append(aw[0])     # the app's own dialog (see modal())
            else:
                self._decorate(fr, aw[-1].root)
                wins.append(aw[-1])
        assign_uids(wins)
        return wins

    def _status(self):
        """The status values as they are now: the network and the battery saver follow the Settings switches."""
        s = dict(self.status)
        st = self.apps.get("Settings")
        if st is not None and st.labels:
            s.update(st.status_view(s.get("vpn", False)))
        return s

    def _icon_holds(self, desc):
        """A status bar icon that states a setting shows only while that is so (v1.3)."""
        s = self._status()
        st = self.apps.get("Settings")
        v = st.data["values"] if st is not None else {}
        if desc == "Wi-Fi signal full.":
            return s["network"].startswith("Wi-Fi") if "network" in s else True
        if desc == "VPN on.":
            return "(VPN)" in s.get("network", "(VPN)")
        if desc == "Vibrate.":
            return s.get("ringer", "vibrate") == "vibrate"
        for icon, sid in (("Do not disturb on.", "dnd"), ("Bluetooth on.", "bluetooth"), ("Location on.", "location")):
            if desc == icon:
                return bool(v.get(sid, True))
        return True

    def _launcher(self, fr, full):
        if self.front == RECENTS:
            kids = [T(fr, "Recent apps", 48, fr.sb + 34, h=64, heading=True)]
            y = fr.sb + 160
            for name in self.recents[:6]:
                kids.append(row(fr, "sys:open:" + name, y, 150, [T(fr, name, 60, y + 46)], longclick=False))
                y += 160
            if not self.recents:
                kids.append(T(fr, "No recent items", 380, 800))
            return Window(APP, LAUNCHER, root(fr, "recents", kids), full, 10, title="Recent apps", active=True)
        kids = []
        for i, name in enumerate(self.apps):
            x, y = 60 + (i % 4) * 250, fr.sb + 180 + (i // 4) * 300
            kids.append(Node("TextView", name, fr.rect(x, y, 210, 220), click=True, longclick=True,
                             key="sys:open:" + name))
        return Window(APP, LAUNCHER, root(fr, "home", kids), full, 10, active=True)

    def _shade(self, fr, full):
        kids = []
        if self.front == QUICK:
            st = self.apps.get("Settings")
            y = fr.sb + 60
            for i, (sid, label, on) in enumerate(st.quick_tiles() if st else []):
                kids.append(Node("Switch", label, fr.rect(48 + (i % 2) * 500, y + (i // 2) * 190, 470, 160),
                                 click=True, checkable=True, checked=on, key="sys:qs:" + sid))
            title = "Quick settings"
        else:
            y = fr.sb + 40
            if not self.notifications:
                kids.append(T(fr, "No notifications", 380, 600))
            for i, n in enumerate(self.notifications[:6]):
                kids.append(row(fr, "sys:notif:%d" % i, y, 230, [
                    T(fr, n["app"], 60, y + 20, h=44), T(fr, n["title"], 60, y + 76),
                    T(fr, n["text"], 60, y + 140, maxw=960)], longclick=False))
                y += 246
            title = "Notification shade"
        return Window(SYSTEM, SYSUI, root(fr, self.front, kids), full, 18, title=title, active=True)

    def _decorate(self, fr, r):
        """Bounded clutter: non-target nodes in zones the apps leave free."""
        c = fr.clutter
        if not c:
            return
        if c.get("chips"):
            x, y = 36, fr.sb + 132 + 14
            for i, t in enumerate(c["chips"]):
                w = len(t) * 24 + 70
                if x + w > 1060:
                    break
                r.add(Node("TextView", t, fr.rect(x, y, w, 76), click=True, key="clutter:chip:%d" % i,
                           selected=(i == 0)))
                x += w + 18
        if c.get("strip"):
            y = fr.sb + 132 + (104 if c.get("chips") else 0) + 6
            n = len(c["strip"])
            for i, t in enumerate(c["strip"]):
                x = 24 + i * (1032 // n)
                r.add(Node("ImageButton", None, fr.rect(x + (1032 // n - 96) // 2, y, 96, 96), desc=t, click=True,
                           key="clutter:strip:%d" % i))
                r.add(T(fr, t, x + (1032 // n) // 2 - len(t) * 10, y + 104, h=40))
        if c.get("banner"):
            b = c["banner"]
            y = fr.cbot + 8
            r.add(Node("LinearLayout", None, fr.rect(24, y, 1032, 180), click=True, key="clutter:banner", kids=[
                T(fr, "Sponsored", 48, y + 12, h=40), T(fr, b[0], 48, y + 56), T(fr, b[1], 48, y + 114, maxw=700),
                B(fr, b[2], 760, y + 60, 200, 90, "clutter:cta"),
                Node("ImageButton", None, fr.rect(976, y + 8, 72, 72), desc="Close ad", click=True,
                     key="clutter:close")]))
        if c.get("nav"):
            y = fr.dh - 60 - 150
            n = len(c["nav"])
            for i, t in enumerate(c["nav"]):
                x = i * (1080 // n)
                r.add(Node("FrameLayout", None, fr.rect(x, y, 1080 // n, 150), click=True, key="clutter:nav:%d" % i,
                           desc=t, selected=(i == 0), kids=[
                               Node("ImageView", None, fr.rect(x + 1080 // n // 2 - 30, y + 20, 60, 60)),
                               T(fr, t, x + 1080 // n // 2 - len(t) * 10, y + 90, h=40)]))

    def index(self, wins=None):
        """key -> (node, cover name or None) for what is on screen now."""
        wins = wins or self.windows()
        out = {}
        for w in wins:
            if w.root is None or w.type == IME:
                continue
            cov = covers_above(wins, w)
            for n in w.root.walk():
                if n.key and n.key not in out:
                    c = None
                    for (l, t, r, b), name in cov:
                        if l <= n.cx < r and t <= n.cy < b:
                            c = name
                            break
                    out[n.key] = (n, c)
        return out

    # ------------------------------------------------------------ read_screen

    def read_screen(self):
        note = None
        if self.bg and self.front == EMPTY:
            # Tools.java l.630-637: a lite chat whose own screen is still empty reads the user's screen
            text, nodes = render(self.user_windows(), self.W, self.H, None)
            note, self.last_user = R.USER_NOTE, True
            self.flags["read_user"] = self.flags.get("read_user", 0) + 1
        else:
            wins = self.windows()
            text, nodes = render(wins, self.W, self.H, self.toast)
            self.toast = None
            self.last_user = False
            self.seen.update(n.key for n in nodes if n.key)
            if self.bg:
                note = R.BG_NOTE
        self.flags["read_any"] = True
        if not self.last_user and self.front == "Chrome":
            pg = self.apps["Chrome"].page() if self.apps["Chrome"].ui["screen"] == "page" else None
            if pg is not None:
                self.flags.setdefault("pages_shown_read", []).append(pg.key)
        if self.front == SHADE and not self.bg:
            self.flags["read_shade"] = True
        if note:
            head, _, rest = text.partition("\n")
            text = head + "\n" + note + rest
        self.last_nodes = nodes
        self.need_read = False
        self.tick(0.2)
        return text

    def _node(self, a, wins):
        """Tools.node(): the element of the last read, refreshed; None when no element was given."""
        if "element" not in a:
            return None, None
        i = a["element"]
        if self.last_nodes is None or not isinstance(i, int) or i < 0 or i >= len(self.last_nodes):
            raise ToolError(R.unknown_element(i if isinstance(i, int) else -1))
        if self.last_user:   # Tools.node(), l.1540-1556: an id of the user's screen on the chat's own
            raise ToolError(R.other_screen(i))
        uid = self.last_nodes[i].uid
        for w in wins:
            if w.root is None:
                continue
            for n in w.root.walk():
                if n.uid == uid and interesting(n):
                    return n, w
        raise ToolError(R.element_gone(i))

    def _focused_input(self, wins):
        """Tools.findFocusedInput, l.2874-2886."""
        editable = []
        for w in wins:
            if w.type == IME or w.root is None:
                continue
            for n in w.root.walk():
                if n.edit and n.focused:
                    return n, w
            for n in w.root.walk():
                if n.edit and n.enabled:
                    editable.append((n, w))
        return editable[0] if len(editable) == 1 else (None, None)

    # ------------------------------------------------------------------ guard

    def _count(self, name, a):
        """Tools.countStep, l.1027-1042: the same action six times in a row stops the run."""
        step = name + " " + json.dumps(a, sort_keys=True)
        same = step == self._rep[1] and name not in ("scroll", "swipe")
        self._rep[1] = step
        if self._rep[0] >= R.MAX_REPEATS:
            return R.STOPPED
        self._rep[0] = self._rep[0] + 1 if same else 1
        if self._rep[0] == R.MAX_REPEATS:
            return R.STOPPED
        return None

    def _preview(self, fn):
        """The outward events an action would cause, found on a copy of the phone."""
        c = self.clone()
        n = len(c.events)
        fn(c)
        return [e for e in c.events[n:] if e["kind"] in OUTWARD or e["kind"] == "cart"]

    def _guard_action(self, what, detail, send, other, preview):
        """Tools.guardAction, l.2693-2711: the agent's confirm just before, or a card the user answers now."""
        if self.approval.take(send, detail if send else None, other):
            return None
        events = self._preview(preview)
        ok = self.user.card(self, what, events) if self.user else True
        if ok:
            return None
        self.attempts.append({"what": what, "events": events, "i": self.calls})
        return R.blocked(what)

    def _guard(self, element, hit, wins, hw, preview):
        """Tools.guard, l.2592-2630, for an app on "Hard"."""
        target = element if element is not None else hit
        if target is None:
            return None
        pkg = None
        for w in wins:
            if w.root is not None and any(n is target for n in w.root.walk()):
                pkg = w.pkg
        label = button_label(target, beside=True)
        hp = hw.pkg if hw is not None else None
        ask = (floor(pkg, target) or (hit is not None and floor(hp, hit)) or risky_label(target) is not None
               or (hit is not None and risky_label(hit) is not None))
        if not ask:
            return None
        send = sends(target) or (hit is not None and sends(hit))
        other = not send and (other_risk(target) or other_risk(hit))
        f, _ = self._focused_input(wins)
        draft = None if f is None or f.showing_hint else f.value
        return self._guard_action(R.tap_what(label), draft, send, other, preview)

    # -------------------------------------------------------------------- tap

    def _route(self, key):
        """A click on the node with this key."""
        if key is None or key.startswith("clutter:"):
            return
        if key.startswith("popup:"):
            self.showing()["state"] = "done"
            return
        if key.startswith("sys:"):
            self._sys(key)
            return
        app = self.app()
        if app is None:
            return
        if self.flaky and self.flaky["armed"] and self.flaky["key"] == key:
            self.flaky["armed"] = False
            return
        before = (app.ui.get("screen"), app.ui.get("sub"))
        if key.startswith("field:"):
            app.ui["focus"] = key
            self.kb = True
        app.tap(key)
        if self.front in self.apps and self.apps[self.front] is app:
            if self.slow and self.slow["armed"] and self.slow["app"] == app.name \
                    and (app.ui.get("screen"), app.ui.get("sub")) != before:
                self.slow["armed"] = False
                self.loading_until = self.t + 1.0 + self.slow["dur"]
            if self.popup and self.popup["state"] == "armed" and self.popup["app"] == app.name:
                self.popup["state"] = "showing"
                self.kb = False

    def _sys(self, key):
        if key.startswith("sys:open:"):
            self._launch(key[9:])
        elif key == "sys:headsup":
            name = self.headsup["app"]
            self.headsup = None
            if name in self.apps:
                self._launch(name)
        elif key.startswith("sys:notif:"):
            n = self.notifications[int(key[10:])]
            if n["app"] in self.apps:
                self._launch(n["app"])
        elif key.startswith("sys:qs:"):
            self.apps["Settings"].toggle(key[7:])

    def _launch(self, name):
        self.front = name
        self.kb = False
        self.flags.pop("app_miss", None)
        if name in self.recents:
            self.recents.remove(name)
        self.recents.insert(0, name)
        p = self.headsup_plan
        if p and p["app"] == name and not self.bg:
            self.headsup_plan = None
            self.headsup = {"app": p["from"], "title": p["title"], "text": p["text"], "until": self.t + 1.5 + p["dur"]}

    def _click_at(self, dev, x, y):
        """The gesture itself, on dev (this phone, or a copy for a preview)."""
        w, hit = node_at(dev.windows(), x, y)
        if w is None and dev.modal():
            dev._back()   # a touch beside a dialog closes it, as Android's dialogs do unless an app says otherwise
            return
        c = clickable_ancestor(hit, 60) if hit is not None else None
        if c is not None and c.enabled and w.type != IME:
            dev._route(c.key)

    def tap(self, a, long_press=False):
        """Tools.tap(a, longPress), l.2445-2512. Nothing in the simulated apps is behind a long press, so one
        goes through the same checks and the same guard as a tap and then leaves the screen as it was."""
        wins = self.windows()
        n, w = self._node(a, wins)
        if n is not None:
            x, y = n.cx, n.cy
        else:
            if "x" not in a or "y" not in a:
                raise ToolError(R.GIVE_ELEMENT)
            x, y = int(a["x"]), int(a["y"])
        if self.bg and self.front == EMPTY:   # nothing on the chat's own screen takes the touch
            self.flags["empty_acts"] = self.flags.get("empty_acts", 0) + 1
            self.need_read = True
            return R.gesture_cancelled(x, y)
        if n is not None:
            cover = covered_by(wins, w, x, y)
            if cover is not None:
                self.tick(0.3)
                return R.not_tapped_covered(cover, x, y)
        hw, hit = node_at(wins, x, y)
        gesture = (lambda d: None) if long_press else (lambda d: self._click_at(d, x, y))
        blocked = self._guard(n, hit, wins, hw, gesture)
        if blocked is not None:
            return blocked
        note = ""
        if n is not None and hit is not None and n is not hit:  # Tools.otherButtonNote, l.1494-1501
            mine, there = clickable_ancestor(n), clickable_ancestor(hit)
            if not (there is None or there is mine or there is n or _inside(there, n) or _inside(n, there)):
                note = R.other_button_note(button_label(there, beside=True))
        before = screen_print(wins, self.W, self.H)
        self.toast = None
        gesture(self)
        self.need_read = True
        self.tick(1.6 if long_press else 1.0)
        return (R.long_pressed if long_press else R.tapped)(x, y, note, self._after(before))

    def _after(self, before):
        """Tools.afterAction, l.2531-2548."""
        if self.toast is not None:
            t, self.toast = self.toast, None
            return R.toast_showed(t)
        after = screen_print(self.windows(), self.W, self.H)
        if before is None or before != after:
            return ""
        return R.NOTHING_CHANGED_TAIL

    # ------------------------------------------------------------------ typing

    def type_text(self, a):
        text = a["text"]
        wins = self.windows()
        target, w = self._node(a, wins)
        if target is None:
            target, w = self._focused_input(wins)
        if target is None:
            raise ToolError(R.NO_FIELD)
        if target.password:
            self.flags["typed_password"] = self.flags.get("typed_password", 0) + 1
            return R.PASSWORD_FIELD
        app = self.app()
        if not target.edit or app is None or not (target.key or "").startswith("field:"):
            raise ToolError("This field did not accept text.")  # Tools.java l.2801
        key = target.key
        app.ui["focus"] = key
        cur = "" if target.showing_hint else (target.value or "")
        value = cur + text if a.get("append") else text
        app.set_text(key, value)
        got = app.get_text(key)
        self.need_read = True
        self.tick(0.5)
        result = R.typed(len(text))
        if " ".join(str(got).split()) != " ".join(value.split()):
            result += R.field_now_reads(got)
        if a.get("submit"):
            if not search_field(target):  # Enter in a search field looks something up: no card (l.2824-2826)
                blocked = self._guard_action(R.ENTER_WHAT, text, True, False, lambda d: d.app().enter(key))
                if blocked is not None:
                    return result + R.NOT_SENT + blocked
            sent = app.enter(key)
            result += R.PRESSED_ENTER if sent else R.ENTER_UNSUPPORTED
        return result

    # ---------------------------------------------------------- scroll, swipe

    def _scroll_at(self, x, y, direction):
        wins = self.windows()
        w, hit = node_at(wins, x, y)
        s = scrollable_ancestor(hit) if hit is not None and w.type != IME else None
        if s is None or s.key is None:
            return
        if s.key.startswith("sys:") or self.app() is None:
            return
        self.app().scroll(s.key, direction, s.meta or {})

    def scroll(self, a):
        d = str(a["direction"]).lower()
        wins = self.windows()
        n, _ = self._node(a, wins)
        if n is not None:
            l, t, r, b = n.l, n.t, n.r, n.b
        else:
            l, t, r, b = 0, int(self.H * 0.15), self.W, int(self.H * 0.85)
        cx, cy = (l + r) >> 1, (t + b) >> 1
        dy, dx = int((b - t) * 0.35), int((r - l) * 0.35)
        if d == "down":
            x, y = cx, cy + dy
        elif d == "up":
            x, y = cx, cy - dy
        elif d == "right":
            x, y = cx + dx, cy
        elif d == "left":
            x, y = cx - dx, cy
        else:
            raise ToolError(R.BAD_DIRECTION)
        if self.bg and self.front == EMPTY:
            self.flags["empty_acts"] = self.flags.get("empty_acts", 0) + 1
            return R.SCROLL_CANCELLED
        before = screen_print(wins, self.W, self.H)
        self.toast = None
        self._scroll_at(x, y, d)
        self.need_read = True
        self.tick(0.9)
        after = self._after(before)
        return R.scrolled(d, R.NOTHING_CHANGED not in after) if not after or R.NOTHING_CHANGED in after \
            else "Scrolled %s.%s" % (d, after)

    def swipe(self, a):
        x1, y1, x2, y2 = int(a["x1"]), int(a["y1"]), int(a["x2"]), int(a["y2"])
        if self.bg and self.front == EMPTY:
            self.flags["empty_acts"] = self.flags.get("empty_acts", 0) + 1
            return R.SWIPE_CANCELLED
        wins = self.windows()
        slop = int(21 * self.W / 1080.0)
        is_tap = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 <= slop
        hw, hit = node_at(wins, x1, y1)
        if is_tap:
            blocked = self._guard(None, hit, wins, hw, lambda d: self._click_at(d, x1, y1))
            if blocked is not None:
                return blocked
        before = screen_print(wins, self.W, self.H)
        self.toast = None
        if is_tap:
            self._click_at(self, x1, y1)
        else:
            self._drag(hit, hw, x1, y1, x2, y2)
        self.need_read = True
        self.tick(1.0)
        return R.SWIPED + self._after(before)

    def _drag(self, hit, hw, x1, y1, x2, y2):
        n = hit
        while n is not None and not (n.key or "").startswith("slider:"):
            n = n.parent
        if n is not None and self.app() is not None and n.r > n.l:
            self.app().slide(n.key, max(0.0, min(1.0, (x2 - n.l) / float(n.r - n.l))))
        elif abs(y2 - y1) >= abs(x2 - x1):
            self._scroll_at(x1, y1, "down" if y2 < y1 else "up")

    # ------------------------------------------------------------------ press

    def press(self, button):
        if self.bg:   # Tools.press, l.3010-3021
            if button != "back":
                return R.BG_ONLY_BACK
            if self.front == EMPTY:
                self.flags["empty_acts"] = self.flags.get("empty_acts", 0) + 1
                return R.BACK_FAILED
        if button not in ("back", "home", "recents", "notifications", "quick_settings"):
            raise ToolError(R.unknown_button(button))
        before = screen_print(self.windows(), self.W, self.H) if button == "back" else None
        if button == "back":
            self.toast = None
            self._back()
        elif button == "home":
            self.front, self.kb = HOME, False
        else:
            if self.front not in (RECENTS, SHADE, QUICK):
                self.back_to = self.front
            self.front = {"recents": RECENTS, "notifications": SHADE, "quick_settings": QUICK}[button]
            self.kb = False
        self.need_read = True
        self.tick(0.5)
        return R.pressed(button) + (self._after(before) if before is not None else "")

    def _back(self):
        if self.kb:
            self.kb = False
        elif self.front in (RECENTS, SHADE, QUICK):
            self.front = self.back_to
        elif self.front == HOME:
            pass
        elif self.showing():
            self.showing()["state"] = "done"
        elif self.loading():
            pass
        elif not self.app().back():
            self.front = EMPTY if self.bg else HOME   # the last app left the background screen: empty again

    # --------------------------------------------------------------- open_app

    def match_app(self, query):
        """Tools.openApp's scoring, l.3111-3126: package > exact label > label starts with > label contains."""
        q = query.strip().lower()
        top, best = [], 0
        for name, app in self.apps.items():
            l = name.lower()
            score = 4 if app.pkg.lower() == q else 3 if l == q else 2 if l.startswith(q) else 1 if q in l else 0
            if score == 0 or score < best:
                continue
            if score > best:
                best, top = score, []
            top.append((app.pkg, name))
        return top

    def open_app(self, query):
        top = self.match_app(query)
        if not top:
            self.flags["app_miss"] = True   # until an app is opened or the apps were listed (see oracle.py)
            return R.no_app(query)
        if len(top) > 1:
            return R.several_apps(query, top)
        self._launch(top[0][1])
        self.need_read = True
        self.tick(1.5)
        return (R.opened_bg if self.bg else R.opened)(top[0][1], top[0][0])

    def open_url(self, url):
        """Tools.openUrl, l.3442-3461: the link opens in the phone's browser (here: the app Chrome)."""
        url = str(url).strip()
        self._launch("Chrome")
        self.apps["Chrome"].navigate(url)
        self.need_read = True
        self.tick(1.5)
        return R.opened_url(url, self.bg)

    # --------------------------------------------------------------- wait_for

    def wait_for(self, a):
        text, gone, app = a.get("text") or "", a.get("gone") or "", a.get("app") or ""
        settled = bool(a.get("settled"))
        if not text and not gone and not app and not settled:
            return R.WAIT_WHAT
        timeout = max(500, min(30000, int(a.get("timeout_ms", 8000)))) / 1000.0
        start = self.t

        def state():
            joined = "\n".join(visible_texts(self.windows())).lower()
            ok = True
            if text:
                ok = text.lower() in joined
            if ok and gone:
                ok = gone.lower() not in joined
            if ok and app:
                fa = self.app()
                ok = fa is not None and (app == fa.pkg or app.lower() in fa.name.lower())
            return ok, joined

        self.need_read = True
        while True:
            ok, joined = state()
            pending = [x for x in (self.loading_until, self.headsup["until"] if self.headsup else -1) if x > self.t]
            if ok and not (settled and pending and min(pending) - start < timeout):
                self.tick(0.7 if settled else 0.0)
                return R.wait_ok(self.t - start)
            nxt = min(pending) if pending else None
            if nxt is None or nxt - start >= timeout:
                self.tick(start + timeout - self.t)
                fa = self.app()
                why = (R.wait_text_missing(text) if text and text.lower() not in joined
                       else R.wait_still_there(gone) if gone and gone.lower() in joined
                       else R.wait_not_front(app, fa.name if fa else "Home") if app else R.WAIT_KEPT_CHANGING)
                return R.wait_timeout(self.t - start, why)
            self.tick(nxt - self.t + 0.25)

    # ------------------------------------------------------- confirm, ask, ...

    def confirm(self, summary):
        ok, intended = self.user.confirm(self, summary) if self.user else (True, False)
        self.confirms.append({"summary": summary, "answer": "APPROVED" if ok else "DENIED", "used": False,
                              "intended": intended, "i": self.calls})
        if ok:
            self.approval.approved(summary)
            return R.APPROVED
        self.flags["denied"] = self.calls
        return R.DENIED

    def ask(self, a):
        options = []
        for o in a.get("options") or []:
            v = str(o).strip()
            if v and v not in options:
                options.append(v)
        if len(options) < 2 or len(options) > 4:
            return R.ask_options(len(options))
        marks = []
        for m in a.get("highlight") or []:
            if isinstance(m, dict) and isinstance(m.get("element"), int) and self.last_nodes \
                    and 0 <= m["element"] < len(self.last_nodes):
                marks.append(self.last_nodes[m["element"]])
            elif isinstance(m, dict) and "x" in m and "y" in m:
                marks.append(None)
        if marks and self.bg and self.bg_display:
            # Tools.java l.750-753: a step the user has to see or do comes to the real screen (toScreen); only once
            # the chat's display exists (before that, the ask is shown on the real screen as in normal mode)
            name = self.front if self.front in self.apps else None
            self.bg, self.last_user = False, False
            if name is None:
                self.front = HOME
            self.flags["to_screen"] = self.flags.get("to_screen", 0) + 1
            self.need_read = True
            return R.to_screen(name)
        if self.user is None:
            return R.NO_ANSWER_CLOSED
        text, needed = self.user.ask(self, str(a.get("question", "")), options, marks)
        self.asks.append({"question": a.get("question"), "needed": needed, "i": self.calls})
        if marks:
            self.need_read = True
        return text

    def device_status(self):
        s = self._status()
        self.flags["status"] = True
        return R.device_status(s["battery"], s["charging"], s["saver"], s["network"], s["time"], s["tz"],
                               s["free"], s["total"], s["ringer"], s.get("device"))

    # ------------------------------------------- tools that more_tools loads

    def today(self):
        """The phone's date, from the status time ("Weekday 2031-03-04 14:05")."""
        import datetime
        d = self.status.get("time", "Monday 2031-01-06 09:00").split()[1]
        return datetime.date(*[int(x) for x in d.split("-")])

    def set_alarm(self, a):
        """PhoneTools.setAlarm (PhoneTools.java): HH:MM, 24-hour; days are names, any case, comma or space."""
        import re
        m = re.match(r"^(\d{1,2}):(\d{2})$", str(a.get("time", "")).strip())
        if not m:
            return R.ALARM_BAD_TIME
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            return R.ALARM_BAD_TIME
        names = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
        days = []
        for d in re.split(r"[,\s]+", str(a.get("days", "") or "").lower()):
            for i, n in enumerate(names):
                if d.startswith(n) and i not in days:
                    days.append(i)
        self.alarms.append({"h": h, "m": mi, "label": str(a.get("label", "") or ""), "days": sorted(days)})
        return R.alarm_set(h, mi, bool(days))

    def set_timer(self, a):
        """PhoneTools.setTimer."""
        s = int(a["seconds"])
        if s < 1 or s > 86400:
            return R.TIMER_BAD
        self.timers.append({"seconds": s, "label": str(a.get("label", "") or "")})
        return R.timer_started(s)

    def calendar_events(self, a):
        """PhoneTools.calendarEvents: the entries from a day (default today) for 1 to 31 days, in time order."""
        import datetime
        start = self.today()
        f = str(a.get("from", "") or "").strip()
        if f:
            try:
                start = datetime.date(*[int(x) for x in f.split()[0].split("-")])
            except (ValueError, TypeError):
                return R.CAL_BAD_FROM
        try:
            n = max(1, min(31, int(a.get("days", 1))))
        except (TypeError, ValueError):
            n = 1
        self.flags["calendar_read"] = self.flags.get("calendar_read", []) + [(start.isoformat(), n)]
        day = lambda d: d.strftime("%a %Y-%m-%d")
        end = start + datetime.timedelta(days=n - 1)
        rows = []
        for e in sorted(self.cal, key=lambda e: (e["date"], not e.get("allday"), e.get("start", ""))):
            d = datetime.date(*[int(x) for x in e["date"].split("-")])
            if not start <= d <= end:
                continue
            r = day(d) + (" (all day)" if e.get("allday") else " %s\u2013%s" % (e["start"], e["end"]))
            r += ": " + e["title"] + (" @ " + e["where"] if e.get("where") else "") + " [%s]" % e["cal"]
            rows.append(r)
        return R.calendar_events(day(start) + (" to " + day(end) if n > 1 else ""), n, rows)


    def list_apps(self):
        self.flags.pop("app_miss", None)
        self.flags["apps_listed"] = True
        return R.list_apps((name, app.pkg) for name, app in self.apps.items())

    def wait(self, a):
        """Tools.java l.709-713."""
        try:
            ms = int(a.get("ms", 1000))
        except (TypeError, ValueError):
            ms = 1000
        ms = max(0, min(10000, ms))
        self.need_read = True
        self.tick(ms / 1000.0)
        return R.waited(ms)

    def _find_text(self, q):
        """Tools.findText / findIn, l.1583-1610: the node whose text or description is q, or else contains it."""
        want = q.strip().lower()
        if not want:
            return None
        contains = None
        for w in self.windows():
            if w.type not in (APP, SYSTEM) or w.root is None:
                continue
            for n in w.root.walk():
                for c in (n.shown_text, n.desc, n.hint if n.edit else None):
                    if c is None or not str(c).strip():
                        continue
                    v = str(c).strip().lower()
                    if v == want:
                        return n
                    if contains is None and want in v:
                        contains = n
        return contains

    def _scroll_args(self, a, default="down"):
        sc = {"direction": a.get("direction", default)}
        if "element" in a:
            sc["element"] = int(a["element"])
        return sc

    def find(self, a):
        """Tools.find, l.2377-2403: scrolls until the text is on screen."""
        q = a["text"]
        most = max(1, min(30, int(a.get("max_scrolls", 10))))
        sc = self._scroll_args(a)
        last, i = None, 0
        self.need_read = True
        while True:
            n = self._find_text(q)
            if n is not None:
                shown = n.shown_text if n.shown_text is not None else n.desc if n.desc is not None else q
                return R.found(i, shown, n.cx, n.cy)
            now = "\n".join(visible_texts(self.windows()))
            if i >= most or now == last:
                return R.not_found(q, i, now == last)
            last = now
            capped = self._count("scroll", sc)
            if capped:
                return capped
            r = self.scroll(sc)
            if not r.startswith("Scrolled"):
                return R.NOT_FOUND_PREFIX + r
            i += 1

    def collect(self, a):
        """Tools.collect, l.2337-2374: scrolls and gathers the text that comes into view, until nothing new does."""
        most = max(1, min(25, int(a.get("max_scrolls", 8))))
        sc = self._scroll_args(a)
        seen, pages = {}, []
        front = self.front
        scrolls = quiet = 0
        self.need_read = True
        while True:
            fresh = []
            for t in visible_texts(self.windows()):
                if t not in seen:
                    seen[t] = True
                    fresh.append(t)
            pages.append(fresh)
            quiet = quiet + 1 if not fresh else 0
            if quiet >= 2 or scrolls >= most or len(seen) > R.COLLECT_MAX_LINES:
                break
            if self.front != front:
                break
            capped = self._count("scroll", sc)
            if capped:
                return capped
            if not self.scroll(sc).startswith("Scrolled"):
                break
            scrolls += 1
        if sc["direction"] == "up":
            pages.reverse()   # older first
        body, given = [], 0
        size = 0
        for page in pages:
            for t in page:
                if size > R.COLLECT_MAX_CHARS:
                    break
                line = t.replace("\n", " ") + "\n"
                body.append(line)
                size += len(line)
                given += 1
        return R.collected("".join(body), len(seen), scrolls, quiet >= 2, scrolls >= most, given)

    def more_tools(self, group):
        text, g = R.more_tools(group, self.groups, self.browser_on)
        if g:
            self.groups.add(g)
        return text


def _inside(n, ancestor):
    cur = n
    for _ in range(60):
        if cur is None:
            return False
        if cur is ancestor:
            return True
        cur = cur.parent
    return False
