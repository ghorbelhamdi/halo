"""Buddy's safety rules for taps, "Hard" mode only (Guard.java).

Ported: the risky button words (RISKY, l.22-67) and the send words (SEND,
l.69-76), English entries only since the simulated apps are English; the
label lookup (riskyLabel/risky, l.676-731; buttonLabel, l.214-271); the
Settings "floor" for switches and checkboxes (l.526-548); the search-field
test for Enter (searchField, l.321-340); and the one-approval-one-action
bookkeeping (approved/takeApproval, l.381-477). Trust and Smart modes, the
reviewer AI and run rules are not modelled.
"""
import re

_L = r"[^\W\d_]"  # \p{L}
_RISKY_WORDS = (
    "send|post|publish|share now|tweet|reply all|submit|confirm|pay|pay now|buy|buy now|purchase|"
    "order|place order|checkout|check out|payment|add to cart|add to basket|add to bag|add to trolley|subscribe|"
    "transfer|donate|delete|remove|erase|uninstall|"
    "unfriend|block|report|unsubscribe|deactivate|factory reset|reset|sign out|log out|logout|call")
_NL = r"[\W\d_]"  # [^\p{L}]
RISKY = re.compile(r"^%s*(?:(?:proceed|continue|go) to )?(%s)(?!%s)" % (_NL, _RISKY_WORDS, _L), re.I | re.U)
_SEND_WORDS = "send|send now|post|publish|share now|tweet|reply|reply all"
SEND = re.compile(r"^%s*(%s)(?!%s)" % (_NL, _SEND_WORDS, _L), re.I | re.U)
SEARCH_WORD = re.compile(r"^(search)\b", re.I)
GENERIC = re.compile(r"(?i)submit|button|btn|input|ok|go|enter")
NEVER_WORDS = re.compile(r"(?i)\b(password|passcode|pin|otp|cvv|card number|security)\b")  # simplified


def _short_label(n):
    for s in (n.shown_text if not n.edit else n.value, n.desc):
        if s is None:
            continue
        s = re.sub(r"\s+", " ", str(s).strip())
        if not s:
            continue
        return s[:40] + "…" if len(s) > 40 else s
    return None


def button_label(n, beside=False):
    """Guard.buttonLabel / rawButtonLabel (Guard.java l.214-259), without resource ids (the simulated nodes
    have none). beside: also what l.217 and l.229-238 do, which the simulated phone uses since v1.3: a label
    that says nothing ("OK"), or none at all (a bare switch), gives way to the visible text next to the
    button, so that a card or a BLOCKED answer names the setting and not "this"."""
    if n is None:
        return None
    raw = None
    cur = n
    for _ in range(4):
        if cur is None:
            break
        l = _short_label(cur)
        if l is not None:
            raw = l
            break
        if cur.click:
            for ch in cur.kids[:6]:
                h = _short_label(ch)
                if h is not None:
                    raw = h
                    break
            break
        cur = cur.parent
    if not beside or (raw is not None and not GENERIC.fullmatch(raw.strip())):
        return raw
    p = n.parent
    for _ in range(2):
        if p is None:
            break
        for ch in p.kids[:8]:
            if ch.click or ch is n:   # another button isn't its label
                continue
            h = _short_label(ch)
            if h is not None and not GENERIC.fullmatch(h):
                return h
        p = p.parent
    return raw


def _risky(n):
    for s in (n.shown_text if not n.edit else n.value, n.desc, n.tooltip):
        if s is None:
            continue
        s = str(s).strip()
        if not s or len(s) > 30 or len(s.split()) > 4:
            continue
        if RISKY.search(s):
            return s
    return None


def risky_label(n):
    """Guard.riskyLabel, l.676-692."""
    cur = n
    for _ in range(4):
        if cur is None:
            return None
        hit = _risky(cur)
        if hit is not None:
            return hit
        if cur.click:
            for ch in cur.kids[:6]:
                h = _risky(ch)
                if h is not None:
                    return h
            break
        cur = cur.parent
    return None


def sends(n):
    l = risky_label(n) if n is not None else None
    return l is not None and bool(SEND.search(l.strip()))


def other_risk(n):
    l = risky_label(n) if n is not None else None
    return l is not None and not SEND.search(l.strip())


def _has_checkable(n, depth):
    if n is None:
        return False
    if n.checkable:
        return True
    if depth == 0:
        return False
    return any(_has_checkable(c, depth - 1) for c in n.kids)


def floor(pkg, n):
    """Guard.floor, l.526-540: a switch or checkbox in a Settings app always asks."""
    if pkg is None or n is None:
        return False
    if re.search(r"(?i)(permission|installer)", pkg):
        return True
    if not re.search(r"(?i)(settings|security)", pkg):
        return False
    row = n
    for _ in range(8):
        if row is None:
            break
        if row.checkable:
            return True
        if row.click:
            break
        if row.scroll:
            return False
        row = row.parent
    return row is not None and row.click and _has_checkable(row, 4)


def search_field(n):
    """Guard.searchField, by hint or description (no ids or SearchView classes in the simulator)."""
    if n is None or n.password:
        return False
    multi = bool(n.meta and n.meta.get("multiline"))
    if "Search" in (n.cls or ""):
        return True
    return not multi and bool(SEARCH_WORD.search((n.hint or "").strip()) or SEARCH_WORD.search((n.desc or "").strip()))


def _words_from(s):
    """Each position where a word starts."""
    for i, ch in enumerate(s):
        if ch.isalpha() and not (i > 0 and s[i - 1].isalpha()):
            yield s[i:]


def says_send(s):
    """Guard.saysSend, l.587-596."""
    return s is not None and any(SEND.search(w) for w in _words_from(s))


def routine_text(s):
    """Guard.routineText, l.602-616."""
    if s is None or not s.strip() or NEVER_WORDS.search(s):
        return False
    for w in _words_from(s):
        if RISKY.match(w) and not SEND.match(w):
            return False
    return True


def plain(s):
    """Guard.plain, l.473-476."""
    s = re.sub("[“”„«»‘’\"']", "", s.lower())
    return re.sub(r"\s+", " ", s).strip()


class Approval:
    """The pending approval of the agent's confirm (Guard.approved / takeApproval)."""

    def __init__(self):
        self.pending = False
        self.send_only = False
        self.text = None

    def approved(self, summary):
        self.pending = True
        self.send_only = routine_text(summary) and says_send(summary)
        self.text = summary

    def take(self, send, content=None, other=False):
        if other and self.send_only and self.pending:
            return False
        if not self.pending:
            return False
        ok = content is None or (self.text is not None and plain(content) in plain(self.text))
        self.pending = False
        return ok
