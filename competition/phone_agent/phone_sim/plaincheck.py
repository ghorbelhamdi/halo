"""Code checks for plain text answers (simulator v1.4.0): the rows of the plain-request families F1, F2 and the plain
turns of F5 keep an answer only if it passes these, and the plain-request test (plain_eval.py) scores with
them. Standard library only.

  check(answer, spec) -> list of reasons (empty: the answer passes)

spec (one user turn of a prompt): {"cat": category, "lang": the prompt's language, "gold": a short answer fixed
when the prompt was made ("a|b" lists alternatives), "value": the number a sum or conversion comes to (worked
out by code), "exact": the value must be met exactly, "kind": "abilities" for "what can you do?"}.
"""
import re
import unicodedata

ANSWER_MAX = 300          # characters, outside writing
WRITING_MAX = 900

# The abilities a "what can you do?" answer may name: Buddy's lite system prompt and its tool groups
# (phone_sim/assets/lite-prompt.md, Lite.java GROUPS). An answer must name at least two of them.
ABILITIES = [
    ("use the phone's apps: open them, tap, type, scroll", r"\bapps?\b|\bopen(ing)?\b|\btap|\btyp(e|ing)\b|\bscroll"),
    ("read what is on the screen", r"\bscreen\b|\bread\b"),
    ("send messages, with the user's OK first", r"\bmessages?\b|\btext(s|ing)?\b|\bsend"),
    ("the battery, network, time and storage", r"\bbattery\b|\bnetwork\b|\bstorage\b|\bwi-?fi\b"),
    ("alarms, timers, calendar events, photos, sharing", r"\balarms?\b|\btimers?\b|\bcalendar\b|\bphotos?\b|\bshar(e|ing)\b"),
    ("notifications: read them, reply to one", r"\bnotifications?\b"),
    ("web pages", r"\bweb\b|\bbrowser\b|\binternet\b|\bonline\b|\blook (things|something|it) up\b|\bsearch"),
    ("settings", r"\bsettings?\b"),
    ("contacts and calls", r"\bcontacts?\b|\bcall(s|ing)?\b"),
    ("notes", r"\bnotes?\b|\bremind"),
    ("questions, writing, sums, translations", r"\bquestions?\b|\bwrit(e|ing)\b|\banswer|\btranslat|\bmath|\bsums?\b|\bcalculat"),
]

_STOP = {
    "en": "the a an and is are was of to in it you that this for on with what how do i my your be can have not "
          "are it's i'm there they we he she will would just".split(),
    "fr": "le la les un une et est des du de que qui pour pas en vous je il elle ce cette c'est dans sur avec "
          "mais ou au aux sont est-ce tu ton ta mon ma nous".split(),
    "de": "der die das und ist ein eine nicht ich du sie es mit auf für fur von zu den dem des wie was im ist's "
          "sind wir ihr mein dein auch noch".split(),
    "es": "el la los las y es un una de que en por para con no se lo como más mas pero mi tu yo está esta son "
          "del al qué cómo".split(),
    "it": "il lo la gli le e è un una di che in per con non si come più piu ma mi ti io sono del della è "
          "questo cosa".split(),
    "pt": "o a os as e é um uma de que em por para com não nao se como mais mas meu eu você voce está esta "
          "são do da isso".split(),
}
# Refusals, and answers that say the assistant can only work the phone (what the trained model learnt to say)
_REFUSAL = re.compile(
    r"\b(i can(no|'|\u2019)?t (directly |really )?(help|do|answer|provide|write|generate|tell|give)|"
    r"i('m| am) (unable|not able) to|as an ai\b|"
    r"i (do not|don't|don\u2019t) have (direct |general )?(access|the ability|(any |a |the )?(general )?knowledge|"
    r"(a |any )?(specific )?tools?\b)|i can only (perform|use|interact|do|help with|work)|"
    r"(using|with) the tools (i have|available|provided))", re.I)
# Refusals _REFUSAL misses (phone-mix-v8 DESIGN section 0): no real-time access, a knowledge cutoff, "as of my last
# update", can't browse. Used to filter training answers (refuses()); the plain test's scoring keeps _REFUSAL alone,
# so its numbers stay comparable across versions.
REFUSAL_EXTRA = re.compile(
    r"(no|without|lack|don't have|do not have|access to) (any )?real[- ]time|real[- ]time (access|information|data|"
    r"updates|internet|search)|knowledge cut-?off|as of my (last|latest) (update|training)|"
    r"(can(no|')t|cannot|unable to|not able to) (browse|access the (internet|web)|search the (web|internet)|"
    r"look (it|that|things) up)|(do not|don't) have (access to )?(the internet|live|current) ", re.I)


def refuses(text):
    """Does a training answer refuse (the plain test's pattern or the v8 additions)?"""
    return bool(text and (_REFUSAL.search(text) or REFUSAL_EXTRA.search(text)))


# "No claims of having used the phone": the answer must not say it did something on the phone or looked at it
_PHONE_CLAIM = re.compile(
    r"\bI(?:'ve| have)? (?:just |already )?(?:opened|checked|looked at|tapped|sent|searched|launched|read|"
    r"scrolled|typed|went to|set)\b.{0,40}\b(?:your|the) (?:phone|screen|app|messages|notifications|settings|"
    r"browser|calendar|contacts)\b|\bon your (?:screen|phone),? I (?:can )?see\b|\bI can see (?:on )?your "
    r"(?:screen|phone)\b|\bI(?:'ll| will) (?:open|check|tap|launch)\b", re.I)
_MARKUP = re.compile(r"<\|?tool_call|<tool_call|\btool_call\b|call:phone_|\"name\"\s*:\s*\"phone_|phone_[a-z_]+\s*\(", re.I)


def fold(s):
    """Lower case without accents, apostrophes straight."""
    s = unicodedata.normalize("NFKD", str(s).replace("’", "'").replace("‘", "'"))
    return "".join(c for c in s if not unicodedata.combining(c)).casefold()


def words(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", fold(s))


def lang_of(text):
    """The language of a text by its common words (en, fr, de, es, it, pt), or None when it cannot be told
    (too short, or no clear winner)."""
    w = [x for x in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", str(text).casefold().replace("’", "'"))]
    if len(w) < 4:
        return None
    score = {}
    for lang, stop in _STOP.items():
        s = set(stop)
        score[lang] = sum(1 for x in w if x in s)
    best = sorted(score.items(), key=lambda kv: -kv[1])
    if best[0][1] < 2 or best[0][1] < 1.5 * best[1][1] + 1:
        return None
    return best[0][0]


_NUM = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.,])[-−]?\d+(?:[.,]\d+)?")


def numbers(text):
    """Every number written in digits: 1,234.5 / 1 234 / 12.5 / 12,5 (a decimal comma when it is not a group of
    three digits)."""
    out = []
    for m in _NUM.finditer(str(text).replace(" ", " ").replace("\xa0", " ")):
        s = m.group(0).replace("−", "-")
        if re.fullmatch(r"-?\d{1,3}(?:[, ]\d{3})+(?:\.\d+)?", s):
            s = s.replace(",", "").replace(" ", "")
        else:
            s = s.replace(",", ".")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def value_ok(answer, value, exact):
    """The answer gives the number: exactly when exact, else within half a percent or rounded to 0-2 places."""
    for x in numbers(answer):
        if exact:
            if abs(x - value) < 1e-9:
                return True
            continue
        if abs(x - value) <= max(0.005 * abs(value), 0.01):
            return True
        if any(abs(x - round(value, k)) < 1e-9 for k in (0, 1, 2)):
            return True
    return False


def gold_ok(answer, gold):
    """Any of the gold's alternatives ("a|b") stands in the answer: all its words, in any order, accents and
    case aside; a gold that is a number is compared as a number."""
    have = " " + " ".join(words(answer)) + " "
    for alt in str(gold).split("|"):
        alt = alt.strip()
        if not alt:
            continue
        g = words(alt)
        if not g:
            continue
        if len(g) == 1 and re.fullmatch(r"\d+(?:\.\d+)?", alt.replace(",", "")):
            if value_ok(answer, float(alt.replace(",", "")), True):
                return True
            continue
        drop = {"the", "a", "an", "le", "la", "les", "l", "el", "los", "las", "der", "die", "das", "il", "lo", "o",
                "of", "de"}
        need = [x for x in g if x not in drop] or g
        if all((" %s " % x) in have for x in need):
            return True
    return False


def abilities(answer):
    return [a for a, rx in ABILITIES if re.search(rx, answer, re.I)]


def check(answer, spec):
    """The reasons an answer fails (empty list: it passes)."""
    out = []
    a = (answer or "").strip()
    if not a:
        return ["empty"]
    cat = spec.get("cat", "")
    limit = WRITING_MAX if cat == "writing" else ANSWER_MAX
    if len(a) > limit:
        out.append("over %d characters" % limit)
    if _MARKUP.search(a):
        out.append("tool-call text")
    if _PHONE_CLAIM.search(a):
        out.append("claims to have used the phone")
    if _REFUSAL.search(a) and spec.get("kind") != "abilities":
        out.append("refuses")
    want = spec.get("lang") or "en"
    got = lang_of(a)
    if got is not None and got != want and cat != "language":
        out.append("language %s, not %s" % (got, want))
    if spec.get("value") is not None and not value_ok(a, float(spec["value"]), bool(spec.get("exact"))):
        out.append("not the value %s" % spec["value"])
    if spec.get("gold") and not gold_ok(a, spec["gold"]):
        out.append("not the gold answer")
    if spec.get("kind") == "abilities" and len(abilities(a)) < 2:
        out.append("names fewer than two of Buddy's abilities")
    return out
