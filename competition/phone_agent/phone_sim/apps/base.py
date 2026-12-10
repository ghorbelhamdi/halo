"""Base class of the simulated apps: JSON-like data (what success checks compare) plus UI state."""
import copy

from ..core import APP, Window


class App:
    name = ""
    pkg = ""
    ood = False   # an eval-only app

    def __init__(self, dev):
        self.dev = dev
        self.data = {}
        self.ui = {"screen": "main", "focus": None, "off": {}}

    def clone(self, dev):
        c = copy.copy(self)
        c.dev = dev
        c.data = copy.deepcopy(self.data)
        c.ui = copy.deepcopy(self.ui)
        return c

    # ---- what the device calls
    def windows(self, fr):
        """The app's windows, top-most first; the last one is the main window."""
        raise NotImplementedError

    def tap(self, key):
        pass

    def get_text(self, key):
        return ""

    def set_text(self, key, value):
        pass

    def enter(self, key):
        """The keyboard's enter action in a field; False when the field has none."""
        return False

    def slide(self, key, fraction):
        pass

    def back(self):
        """Back inside the app; False when it leaves the app."""
        return False

    def scroll(self, key, direction, meta):
        vis, n = meta.get("vis", 1), meta.get("n", 0)
        off = meta.get("first", 0)
        step = max(1, int(round(vis * 0.7)))
        if direction == "down":
            off += step
        elif direction == "up":
            off -= step
        self.ui["off"][key] = max(0, min(off, max(0, n - vis)))

    # ---- helpers
    def off(self, key, default=0):
        return self.ui["off"].get(key, default)

    def go(self, screen, **kw):
        self.ui["screen"] = screen
        self.ui["focus"] = None
        self.dev.kb = False
        self.ui.update(kw)

    def main(self, fr, root, title=None):
        return Window(APP, self.pkg, root, fr.rect(0, 0, 1080, fr.dh), 10, title=title or self.name, active=True,
                      wid=self.pkg + "|main")

    def stack(self, main, dlg=None):
        """The app's windows: its screen, or its dialog first when one is open. Only the dialog is then on
        the phone's screen list (Device.modal)."""
        if dlg is not None:
            main.active = False
            return [dlg, main]
        return [main]

    def dialog_open(self):
        return bool(self.ui.get("dlg"))

    def bare(self):
        """True while the app shows a screen that stands in its place (a sign-in wall): no bar, tabs or banner
        of the app's own around it."""
        return False

    def content(self):
        """The strings in this app that come from content pools (for the contamination report)."""
        return []
