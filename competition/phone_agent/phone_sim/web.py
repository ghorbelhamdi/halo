"""The simulated web (v1.4.0): a handful of pages per world, and a deterministic search over them.

A world's pages are built around one fact that a user asks for (tasks/web.py): the page that gives the current
value, an archive page with an older value, the page of the same-name entity (the other town called so, the
other seller, the other branch, the other opponent) with its own value, and pages about other things. All
names of sites, titles and sentences come from content_v14.json (written by open-weight models, train and
held-out parts apart); every value is drawn by code, so nothing on a "current" page can be known from
memory. Hosts end in ".example". The search engines are stand-ins that answer at the real engines' query
addresses (Buddy's own address bar sends typed words to https://duckduckgo.com/?q=, BrowserPanel.java
l.329); their result pages are a title line and a link per page.
"""
import re
from urllib.parse import parse_qs, quote_plus, urlsplit

ENGINES = {"duckduckgo.com": ("/", "%s at DuckDuckGo"), "www.duckduckgo.com": ("/", "%s at DuckDuckGo"),
           "www.google.com": ("/search", "%s - Google Search"), "google.com": ("/search", "%s - Google Search"),
           "www.bing.com": ("/search", "%s - Search"), "bing.com": ("/search", "%s - Search")}
STOP = frozenset("the a an of in at for to on and is what how much many does do current currently latest today "
                 "todays now right live from by with".split())
MAX_RESULTS = 8


def toks(s):
    return [t for t in re.findall(r"[a-z0-9]+", str(s).lower().replace("'", ""))]


def slug(s):
    return "-".join(toks(s))[:60]


def search_url(query, engine="duckduckgo.com"):
    path = ENGINES[engine][0]
    return "https://%s%s?q=%s" % (engine, path, quote_plus(query))


class Page:
    def __init__(self, key, url, title, lines, words=()):
        self.key, self.url, self.title = key, url, title
        self.lines = list(lines)              # the article's lines of text
        self.words = set(toks(title)) | set(w for x in words for w in toks(x))
        self.links = []                       # (label, url): a results page's links
        self.query = None                     # a results page's search words


class Web:
    def __init__(self):
        self.pages = []        # article pages, in the engines' fixed order of preference
        self.by_url = {}
        # v1.7.0 (suite web7 only): a results page as cluttered as DuckDuckGo's: a News tab, a "More results from
        # <site>" link under each result (a site: search) and related searches at the end. None: the plain list
        # of every earlier version.
        self.clutter = None    # {"related": [search words, ...]}

    def add(self, page):
        self.pages.append(page)
        self.by_url[page.url] = page
        return page

    def search(self, query):
        """The pages that share words with the query, best first; ties keep the web's own fixed order."""
        site = re.search(r"(?i)\bsite:(\S+)", query)
        if site:              # v1.7.0: a site: search keeps that site's pages
            query = query.replace(site.group(0), " ")
            site = site.group(1).lower().strip("/")
        q = [t for t in toks(query) if t not in STOP]
        if not q:
            return []
        scored = []
        for i, p in enumerate(self.pages):
            if site and (urlsplit(p.url).hostname or "").lower() != site:
                continue
            n = sum(1 for t in set(q) if t in p.words)
            if n >= max(1, min(2, len(set(q)))):
                scored.append((-n, i, p))
        scored.sort(key=lambda x: x[:2])
        return [p for _, _, p in scored[:MAX_RESULTS]]

    def results(self, url):
        """The results page of a search address, or None when the address is not a search."""
        u = urlsplit(url)
        host = (u.hostname or "").lower()
        if host not in ENGINES:
            return None
        q = (parse_qs(u.query).get("q") or [""])[0].strip()
        title = ENGINES[host][1] % q if q else ENGINES[host][1].split(" ", 1)[-1].lstrip("- ").replace("at ", "")
        p = Page("results", url, title, [])
        p.query = q
        p.links = [(x.title, x.url) for x in self.search(q)] if q else []
        if self.clutter and q:
            eng = lambda words: "https://%s%s?q=%s" % (host, ENGINES[host][0], quote_plus(words))
            links = [("All", url), ("News", eng(q + " news")), ("Images", eng(q + " images"))]
            for t, lu in p.links:
                h = (urlsplit(lu).hostname or "").lower()
                links += [(t, lu), ("More results from %s" % h, eng("site:%s %s" % (h, q)))]
            links += [("Related search: %s" % r, eng(r)) for r in self.clutter.get("related", [])]
            p.links = links
        return p

    def get(self, url):
        """The page at an address: an article, a results page, a "not found" page of a known site, or None
        (no such site)."""
        url = url.strip()
        if url in self.by_url:
            return self.by_url[url]
        if url.rstrip("/") in self.by_url:
            return self.by_url[url.rstrip("/")]
        r = self.results(url)
        if r is not None:
            return r
        host = (urlsplit(url).hostname or "").lower()
        if any((urlsplit(p.url).hostname or "") == host for p in self.pages):
            return Page("notfound", url, "Page not found", ["Page not found"])
        return None

    def finds(self, query, key):
        return any(p.key == key for p in self.search(query))

    def leads_to(self, url, key):
        """Does this address show the page with this key, or a results page that lists it?"""
        p = self.get(url if re.match(r"(?i)^[a-z][a-z0-9+.-]*:", url) else "https://" + url)
        if p is None:
            return False
        return p.key == key or any(u in self.by_url and self.by_url[u].key == key for _, u in p.links)


def is_address(text):
    """What a browser's address field takes for an address and not for search words."""
    t = text.strip()
    return bool(t) and " " not in t and (re.match(r"(?i)^https?://", t) is not None
                                         or re.match(r"^[\w-]+(\.[\w-]+)+(/\S*)?$", t) is not None)
