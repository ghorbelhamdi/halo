"""The phone's browser app (v1.4.0), a stand-in for Chrome: an address and search field, the results page of
a search and the pages of the simulated web (web.py), read through read_screen like any app. It keeps no data
of its own that a task could change."""
from ..core import Node
from ..ui import E, T, root, row, rows
from ..web import is_address, search_url
from .base import App

HINT = "Search or type URL"     # the hint of Chrome's address field
NO_SITE = "This site can’t be reached"


class Chrome(App):
    name = "Chrome"
    pkg = "com.android.chrome"

    def __init__(self, dev):
        App.__init__(self, dev)
        self.ui.update(screen="home", hist=[], typed="")

    def url(self):
        return self.ui["hist"][-1] if self.ui["hist"] else None

    def page(self):
        u = self.url()
        return self.dev.web.get(u) if u and self.dev.web is not None else None

    def navigate(self, text):
        t = text.strip()
        if is_address(t):
            url = t if "://" in t else "https://" + t
        else:
            url = search_url(t, "www.google.com")
        self.ui["hist"].append(url)
        self.ui["typed"] = ""
        self.go("page")
        self.ui["off"] = {}
        p = self.page()
        if p is not None and p.key not in ("results", "notfound"):
            self.dev.flags.setdefault("pages_shown", []).append(p.key)

    def windows(self, fr):
        ui = self.ui
        u = self.url()
        shown = ui["typed"] if ui["focus"] == "field:url" or not u else u
        kids = [E(fr, HINT, shown, 40, fr.sb + 20, 1000, 110, "field:url", ui["focus"])]
        top = fr.sb + 150
        if ui["screen"] == "page":
            p = self.page()
            if p is None:
                kids += [T(fr, NO_SITE, 60, top + 60, h=64, heading=True), T(fr, u or "", 60, top + 150, maxw=960)]
            elif p.key == "results":
                links = p.links

                def make(i, y):
                    label, url = links[i]
                    return row(fr, "link:%d" % i, y, 190, [T(fr, label, 60, y + 20, h=64, maxw=960),
                                                         T(fr, url, 60, y + 100, h=44, maxw=960)], longclick=False)
                if links:
                    kids.append(rows(fr, "list:page", top, fr.cbot, len(links), self.off("list:page"), 200, make))
                else:
                    kids.append(T(fr, "No results found for %s." % p.query, 60, top + 60, maxw=960))
            else:
                kids.append(T(fr, p.title, 60, top + 20, h=64, heading=True, maxw=960))
                y = top + 130
                for ln in p.lines:
                    kids.append(T(fr, ln, 60, y, maxw=960))
                    y += 90
        return self.stack(self.main(fr, root(fr, ui["screen"], kids), title=None if ui["screen"] == "home" else
                                    (self.page().title if self.page() is not None else NO_SITE)))

    def get_text(self, key):
        return self.ui["typed"]

    def set_text(self, key, value):
        self.ui["typed"] = value

    def enter(self, key):
        if self.ui["typed"].strip():
            self.navigate(self.ui["typed"])
        return True

    def tap(self, key):
        if key.startswith("link:"):
            p = self.page()
            i = int(key[5:])
            if p is not None and i < len(p.links):
                self.navigate(p.links[i][1])

    def back(self):
        if self.ui["focus"]:
            self.ui["focus"] = None
            return True
        if self.ui["hist"]:
            self.ui["hist"].pop()
            self.go("page" if self.ui["hist"] else "home")
            return True
        return False
