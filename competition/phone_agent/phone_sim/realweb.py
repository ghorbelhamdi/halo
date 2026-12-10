"""Real web pages in the simulated web (v8, family F25 and the eval-only realevent8): cached Linkup results served
by Buddy's background browser (browser.py), so the tool results read exactly like Buddy's.

A RealWeb holds one search (the query words the expert or the model typed, the result list Linkup returned for them
as of a day) and the pages of those results (each cut to `page_chars` characters of text). A search address whose
words are the cached query shows the cached result list in Linkup's order; another search falls back to the
word-match search of web.py over the same pages, so a model that types other words still finds them. Page text is
cut at a line end before `page_chars`; Buddy's own 14,000-character window (browser.PAGE_CHARS) then applies as
usual. Nothing here reaches the network.
"""
import re
from urllib.parse import parse_qs, urlsplit

from .web import ENGINES, MAX_RESULTS, Page, Web, toks

PAGE_CHARS = 5000      # text kept of each real page (open decision: how much page text a row quotes)


def cut_text(text, page_chars=PAGE_CHARS):
    """The page's text as lines: blank lines and repeated spaces dropped, cut at a line end before page_chars (a
    single over-long first line is cut at a word)."""
    lines = []
    n = 0
    for ln in str(text or "").replace("\r", "").split("\n"):
        ln = re.sub(r"[ \t ]+", " ", ln).strip()
        if not ln:
            continue
        if n + len(ln) + 1 > page_chars:
            if not lines:
                lines.append(ln[:page_chars].rsplit(" ", 1)[0])
            break
        lines.append(ln)
        n += len(ln) + 1
    return lines


def same_query(a, b):
    return toks(a) == toks(b)


class RealWeb(Web):
    def __init__(self, query, results, page_chars=PAGE_CHARS):
        """results: [{"title", "url", "content"}] in Linkup's order. Every result with text becomes a page
        (keys r1, r2, ... by rank); results with the same address keep the first."""
        Web.__init__(self)
        self.query = query
        self.links = []
        for i, x in enumerate(results[:MAX_RESULTS]):
            url, title = x["url"], (x.get("title") or x["url"]).strip()
            if url in self.by_url:
                continue
            self.links.append((title, url))
            lines = cut_text(x.get("content"), page_chars)
            self.add(Page("r%d" % (i + 1), url, title, lines, words=[title] + lines[:3]))

    def results(self, url):
        u = urlsplit(url)
        host = (u.hostname or "").lower()
        if host not in ENGINES:
            return None
        q = (parse_qs(u.query).get("q") or [""])[0].strip()
        if q and same_query(q, self.query):
            p = Page("results", url, ENGINES[host][1] % q, [])
            p.query = q
            p.links = list(self.links)
            return p
        return Web.results(self, url)

    def shown(self, key):
        """The text of a page as browser_read shows it (title line and lines)."""
        for p in self.pages:
            if p.key == key:
                return "\n".join(["# " + p.title] + p.lines)
        return None
