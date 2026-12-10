"""The plain-request test (plain/plain_test_v1.json) as held-out needles, and the hardened match of training turns
against it (standard library only; used by plain_contamination.py and by the build gate in contamination.py).

Needles: every user request of the test's text items (knowledge, sums, writing, small talk, mixed) and every user
turn of their history; as answers, every item's reference answer and every assistant turn of a history, each with
the request it answers. The build gate adds the 30 requests of tools/chat_check.py (also a test).

A training user turn (the whole turn, and each line of a multi-line turn) is compared by plain_key():
lower case, curly quotes made plain, contractions spelled out ("what's" -> "what is", "that's" -> "that is",
"whats" -> "what is", "don't" -> "do not" ...), words only (a-z0-9, so punctuation and spacing do not count), and
greetings/fillers taken off the front ("hey buddy", "yo", "sup", "ok", "okay", "good morning", "can you tell me"
...; a turn made only of greetings keeps them). Nothing is taken off the end. Hits:
  turn     the key equals a needle's key
  in-turn  a needle of 5+ key words lies inside the turn's key
  turn-in  a turn of 5+ key words lies inside a needle's key
  answer   the next assistant text after the turn equals a test answer (letters and digits only, so "19 °C is
           66.2 °F." equals "19°C is 66.2°F.") and either the request has numbers and the turn has the same set of
           numbers ("same numeric request"), or the request has 4+ key words and every one of them is in the turn
           (the same question reworded, e.g. a history question answered word for word)
  value    the same numeric request worded differently, answered: the turn has the same set of numbers as a test
           request with a numeric gold value, the same units (hours, minutes, celsius/c, fahrenheit/f, cm, inches,
           feet, metres, seconds, in English or Spanish; two or more numbers when the request has no unit), and the
           next assistant text holds the gold value (to 0.5%), e.g. "turn 4 hours into minutes" -> "4 hours is
           240 minutes." against "convert 4 hours to minutes for me" (240)
"""
import hashlib
import json
import os
import re
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
CONTAIN_MIN_WORDS = 5
ANSWER_MIN_REQUEST_WORDS = 4

# Greetings and fillers taken off the front of a turn (also contamination.py's list for the probe questions).
LEAD_FILLERS = ("hey buddy", "hi buddy", "hello buddy", "ok buddy", "okay buddy", "yo buddy", "buddy", "hey there",
                "hi there", "hello there", "good morning", "good afternoon", "good evening", "morning", "hey", "hiya", "heya",
                "hi", "hello", "sup", "yo", "ok so", "okay so", "ok", "okay", "so", "um",
                "uh", "quick question", "excuse me", "please", "pls", "can you please tell me", "could you please tell me",
                "can you tell me", "could you tell me", "would you tell me", "will you tell me", "tell me",
                "i want to know", "i'd like to know", "i would like to know", "do you know", "i wonder")

_CONTRACT = (
    (r"\b(what|who|where|when|why|how|it|that|there|here|he|she)'s\b", r"\1 is"),
    (r"\b(what|that|who|where|there)s\b", r"\1 is"),          # "whats", "thats" (written without the apostrophe)
    (r"\blet's\b", "let us"), (r"\bcan't\b", "cannot"), (r"\bcant\b", "cannot"), (r"\bwon't\b", "will not"),
    (r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should|must|need)n't\b", r"\1 not"),
    (r"\b(dont|doesnt|didnt|isnt|arent|wasnt|werent|couldnt|wouldnt|shouldnt)\b", lambda m: m.group(1)[:-2] + " not"),
    (r"\bi'm\b", "i am"), (r"\b(you|we|they)'re\b", r"\1 are"), (r"\b(i|you|we|they)'ve\b", r"\1 have"),
    (r"\b(i|you|he|she|we|they|it|that)'ll\b", r"\1 will"), (r"\b(i|you|he|she|we|they)'d\b", r"\1 would"),
)


def _fold(s):
    """NFKC, accents off (NFKD without combining marks: "días" -> "dias", "Relativitätstheorie" ->
    "relativitatstheorie"), lower case, curly and back quotes made plain, "&" -> " and ", a number glued to a word
    split from it ("31c" -> "31 c", "co2" -> "co 2"; the verifier's normaliser)."""
    s = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("’", "'").replace("‘", "'").replace("`", "'").replace("´", "'").replace("&", " and ")
    return re.sub(r"([a-z])(\d)", r"\1 \2", re.sub(r"(\d)([a-z])", r"\1 \2", s))


def _words(s):
    s = _fold(s)
    for pat, rep in _CONTRACT:
        s = re.sub(pat, rep, s)
    return re.findall(r"[a-z0-9]+", s)


_LEAD = sorted((_words(x) for x in LEAD_FILLERS), key=len, reverse=True)
_GREET = set(w for x in _LEAD for w in x)


def plain_key(s):
    """Words of a turn after case, punctuation, contractions and leading greetings/fillers (see above)."""
    w = _words(s)
    changed = True
    while changed:
        changed = False
        for lead in _LEAD:
            rest = w[len(lead):]
            if w[:len(lead)] == lead and any(x not in _GREET for x in rest):
                w, changed = rest, True
                break
    return " ".join(w)


def answer_key(s):
    """An answer compared letter by letter: NFKC, lower case, only a-z and 0-9 (spaces, units' signs, commas out)."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", s or "").lower())


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_WNUM = re.compile(r"\b(?:(minus|negative) )?(?:(%s)(?:[ -](%s))?|(%s))\b"
                   % ("|".join(_TENS), "|".join(_ONES[1:10]), "|".join(_ONES)))
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _spelled(m):
    if m.group(4) == "one" and not m.group(1):
        return m.group(0)          # "quick one", "that one": not a number
    v = _TENS[m.group(2)] + (_ONES.index(m.group(3)) if m.group(3) else 0) if m.group(2) else _ONES.index(m.group(4))
    return ("-" if m.group(1) else "") + str(v)


def number_list(s):
    """The numbers of a text as floats, read like the third verifier's scanner: the minus sign kept ("-1.11",
    "−6", "minus 6"); a decimal comma read as a decimal when it is not a thousands group ("105,8" -> 105.8, but
    "4,829" -> 4829 and "299,792" -> 299792); spelled-out numbers up to ninety-nine ("forty-five", "minus six"; a
    bare "one" is not a number); "three quarters of an hour" -> 0.75 hours, "an hour and a half" -> 1.5 hours,
    "half an hour" -> 0.5 hours."""
    s = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", s or "")   # thousands no-break space (299 792)
    s = unicodedata.normalize("NFKC", s).lower().replace("−", "-").replace("–", "-")
    s = re.sub(r"\b(?:three|3)[ -]quarters? of an? hour\b", " 0.75 hours ", s)
    s = re.sub(r"\b(?:an?|one|1) hour and a half\b", " 1.5 hours ", s)
    s = re.sub(r"\bhalf an hour\b", " 0.5 hours ", s)
    s = _WNUM.sub(_spelled, s)
    s = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", s)      # decimal comma (105,8)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)               # thousands comma (4,829)
    return [float(x) for x in _NUM.findall(s)]


def _canon(v):
    return str(int(v)) if v == int(v) else repr(v)


def numbers(s):
    """The set of numbers of a text, each as a canonical string ("240", "-1.11", "105.8"); see number_list."""
    return frozenset(_canon(v) for v in number_list(s))


UNITS = {"hour": "hour hours hr hrs h hora horas stunde stunden heure heures ore",
         "minute": "minute minutes min mins minuto minutos minuten minuti",
         "second": "second seconds sec secs segundo segundos sekunden secondes secondi", "C": "c celsius centigrade",
         "F": "f fahrenheit", "cm": "cm centimetre centimetres centimeter centimeters centimetro centimetros "
                                   "zentimeter centimetri",
         "inch": "inch inches pulgada pulgadas zoll pouce pouces pollici", "foot": "foot feet ft pie pies fuss pieds piedi",
         "metre": "m metre metres meter meters metro metros metri metern", "km": "km kilometre kilometres kilometer "
                                                                                 "kilometers kilometros",
         "mile": "mile miles millas meilen", "kg": "kg kilogram kilograms kilo kilos", "lb": "lb lbs pound pounds"}
_UNIT_OF = {w: u for u, ws in UNITS.items() for w in ws.split()}


def units(s):
    return frozenset(_UNIT_OF[w] for w in _words(s) if w in _UNIT_OF)


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def plain_test_path():
    return os.environ.get("HALO_PLAIN_TEST") or os.path.join(HERE, "plain", "plain_test_v1.json")


# ------------------------------------------------------------------ the answer-keyed rule ("key")
# A test item with a short factual answer gives its key answer token(s): the gold, or the table below. A training
# row is a hit when the assistant text after a user turn holds the key (a number as a number: 299,792 = 299792,
# 3.14 ~ 3.1416; words as whole words, accents and plural "s" folded) and the user turn asks the same question:
# at least KEY_OVERLAP of the test question's content words are in the turn (stopwords and greetings out,
# "first" = "1st" ("second" stays a word: it is also a unit), "two" = "2", a plural folded, words of the same light
# English stem count as one word: "decimals" = "decimal", "composed" = "composer", "boiling" = "boil"), or the turn
# is in another language (Spanish, Portuguese, Italian, German, French function words) and shares one word with
# the question, where the same first 5 letters also count ("satelite" = "satellite"), also inside a compound
# ("Relativitatstheorie" holds "relat" and "theor"), for a key of words (a number key needs KEY_OVERLAP there too).
# Calibrated on the third verification's rows (all 52 of its groups A-D hit), with limits against chance hits:
# a question of one or two content words needs all of them; every number of the question (digits, "two", "ninth")
# must be in the turn (in another language only its digits), so "the Fifth Symphony" is not "the Ninth Symphony"
# and "15% of 80" needs 15 and 80; the turn is at most KEY_MAX_TURN_CHARS long (a long prompt is not one
# question), and a number key counts only in a reply of at most KEY_MAX_REPLY_CHARS.
KEY_OVERLAP = 0.5
KEY_MAX_TURN_WORDS = 30          # a turn (or a line of it) with more content words is not one question
KEY_MAX_TURN_CHARS = 600
KEY_MAX_REPLY_CHARS = 400
STOP = frozenset((
    "the a an of in on at to for is are was were be been being what which who whom whose when where how why do does "
    "did done can could would will shall should may might must you your yours me my mine i it its this that these "
    "those there here name named called call please tell say give show know knows known by from as with and or into "
    "our we us they them their he him his she her s t d m ll re ve not no yes so than then also just really actually "
    "exactly about any some much many one get got let like most more very kind type word words mean means "
    "hey hi hello buddy ok okay yo sup quick question"
).split())
_ORD = {"first": "1st", "third": "3rd", "fourth": "4th", "fifth": "5th", "sixth": "6th",
        "seventh": "7th", "eighth": "8th", "ninth": "9th", "tenth": "10th", "ii": "2nd"}
_NUMW = {w: str(i) for i, w in enumerate(_ONES) if i != 1}
# function words of other languages (accents folded); a turn with 2+ of them and more of them than English
# function words is "in another language"
FOREIGN = frozenset((
    "qual quais quem como onde quando o os um uma do da dos das no na em ao foi ser e que esta "          # pt
    "chi che cosa dove il lo gli le della dei di ha sono fu una "                                      # it
    "quien cual cuantos cuantas donde el los las del es fue son en y se "                              # es
    "wer welcher welche welches wie wo wann der die das ein eine des dem den ist hat war sind und von im "  # de
    "qui quel quelle quels quelles comment ou quand les une du des est ont et"                         # fr
).split())
_ENGLISH = frozenset("the is what who which of in to and how does do did was are for on with an".split())
FOREIGN_NUMW = {w: str(i) for i, ws in enumerate((
    "", "", "dos duas dois deux zwei due", "tres trois drei tre", "cuatro quatro quatre vier quattro",
    "cinco cinq funf cinque", "seis six sechs sei", "siete sete sept sieben sette", "ocho oito huit acht otto",
    "nueve nove neuf neun", "diez dez dix zehn dieci")) for w in ws.split()}
FOREIGN_NUMW.update({_w[:-1]: _n for _w, _n in list(FOREIGN_NUMW.items()) if len(_w) > 3 and _w.endswith("s")})  # (plural folded)

# Keys of the plain test's items where the gold alone is not the key (several words, or variants).
KEYS_BY_TEST = {
    "mixed:a:1447fbe16ace": ["sputnik"], "mixed:a:bc6d7373c881": ["apollo 11"],
    "mixed:a:ecc4059e7a9b": ["carbon dioxide", "co 2"], "7ff7e51c5ebb": ["carbon dioxide", "co 2"],
    "d403bd7b2b09": ["shakespeare"], "a2c25a1cdb08": ["einstein"], "7f5960bd5c7b": ["beethoven"],
    "9ca93380c8a4": ["pacific"], "cf9b1d00370a": ["arctic"], "f786cf9cb78f": ["big ben", "elizabeth tower"],
    "182c6251db84": ["brunelleschi"], "f2a737de78d7": ["grimm"], "b7013832281a": ["westminster"],
    "b8f79e9e79be": ["spielberg"], "0594145ec9bc": ["tolstoy"], "eb647d8b1af5": ["vivaldi"],
    "2dff5a74fec9": ["game of life"], "2c24fa3dab43": ["paleontology", "palaeontology"],
    "6d0c70731433": ["herbivore"], "945459e6a807": ["299792", "300000"], "934c064b55ca": ["islam"],
    "dfdbb7ed2824": ["ramadan"],
}
# The small-talk follow-ups that have a gold: the question they ask once the history is read (yes/no golds and
# open ones are left out).
RESOLVED_FOLLOWUPS = {
    "164b71a18914": "how many letters are in the word canberra", "1842efdd43ab": "what is the chemical symbol for silver",
    "1c5a93379154": "what is 408 divided by 8", "3ee6afd534aa": "what is the capital of brazil",
}
# Keys of the history answers (the test id with :historyK of the assistant turn).
HISTORY_KEYS = {
    "what is the capital of australia": ["canberra"], "capital of australia": ["canberra"],
    "what is the chemical symbol for gold": ["au"], "what is 17 times 24": ["408"],
    "what language is spoken in brazil": ["portuguese"], "whats 17 times 6": ["102"], "what is 17 times 6": ["102"],
    "how many sides does a hexagon have": ["6"], "what is the past tense of go": ["went"],
    "whats the boiling point of water in celsius": ["100"], "what is the boiling point of water in celsius": ["100"],
    "what does the word ephemeral mean": ["fleeting", "short time"], "what does the word loquacious mean": ["talkative"],
    "who was the first person to walk on the moon": ["armstrong"],
}
# Keys of tools/chat_check.py's questions (by index; open questions have none, nor #16 "Is a tomato a fruit or a
# vegetable?", whose answer is a word of the question).
CHAT_CHECK_KEYS = {
    1: ["canberra"], 2: ["366"], 3: ["391"], 4: ["austen"], 7: ["buenos dias"], 8: ["212"],
    11: ["central processing unit"], 13: ["arigato"], 15: ["1945"], 17: ["6.21", "6.2"], 19: ["12"],
    20: ["mercury"], 23: ["rayleigh"], 25: ["7"], 27: ["yrassecen"], 29: ["da vinci", "leonardo"],
}


# (v8 fix 4) The keys above (and the plain test's golds) in Spanish, Portuguese, Italian, German and French, accents
# folded: a translated answer names the same key ("Mercurio", "le portugais", "lo yen", "der Pazifik").
KEY_VARIANTS = {
    "mercury": ["mercurio", "merkur", "mercure"],
    "portuguese": ["portugues", "portugais", "portugiesisch", "portoghese"],
    "japan": ["japon", "giappone", "japao"],
    "china": ["chine", "cina"], "italy": ["italia", "italien", "italie"],
    "nitrogen": ["nitrogeno", "azoto", "stickstoff", "azote", "nitrogenio"],
    "pacific ocean": ["pacific", "pacifico", "pacifique", "pazifik"], "pacific": ["pacifico", "pacifique", "pazifik"],
    "arctic": ["artico", "arctique", "arktis"], "gravity": ["gravedad", "gravita", "gravidade", "schwerkraft",
                                                           "gravite", "gravitation"],
    "christmas": ["navidad", "natal", "natale", "weihnachten", "noel"],
    "saffron": ["azafran", "zafferano", "safran", "acafrao"], "piano": ["klavier", "pianoforte"],
    "mars": ["marte"], "islam": ["islamic", "islamico", "islamique", "islamisch"],
    "carbon dioxide": ["co 2", "dioxido de carbono", "anidride carbonica", "kohlendioxid", "dioxyde de carbone"],
    "vitamin c": ["vitamina c", "vitamine c"], "vitamin d": ["vitamina d", "vitamine d"],
    "gross domestic product": ["producto interno bruto", "producto interior bruto", "prodotto interno lordo",
                               "bruttoinlandsprodukt", "produit interieur brut", "produto interno bruto"],
    "iliad": ["iliada", "iliade", "ilias"], "monopoly": ["monopolio", "monopol", "monopoli", "monopole"],
    "chess": ["ajedrez", "xadrez", "scacchi", "schach", "echecs"], "venice": ["venecia", "venezia", "venedig",
                                                                          "venise", "veneza"],
    "cheetah": ["guepardo", "ghepardo", "gepard", "guepard"], "diamond": ["diamante", "diamant"],
    "herbivore": ["herbivoro", "herbivori", "pflanzenfresser"], "astronomy": ["astronomia", "astronomie"],
    "paleontology": ["paleontologia", "palaontologie", "paleontologie"], "seismology": ["sismologia", "seismologie",
                                                                                         "sismologie"],
    "brasilia": [], "beethoven": [], "shakespeare": [], "zeus": [], "yen": [],
    "talkative": ["chatty"], "fleeting": ["short lived", "fugaz", "fugace", "fluchtig", "efimero"],
    "buenos dias": [], "arigato": ["arigatou"],
}



def key_variants_path():
    """More variants for keys that are also probe answers: a local file like the probe keys, never in git
    ({key: [variants]}; HALO_KEY_VARIANTS or plain/heldout_key_variants.json)."""
    return os.environ.get("HALO_KEY_VARIANTS") or os.path.join(HERE, "plain", "heldout_key_variants.json")


if os.path.exists(key_variants_path()):
    with open(key_variants_path()) as _f:
        for _k, _v in json.load(_f).items():
            if not _k.startswith("_"):
                KEY_VARIANTS[_k] = list(dict.fromkeys(KEY_VARIANTS.get(_k, []) + _v))


def probe_keys_path():
    """The probe questions' keys: a local file next to the probes, never in git ({question: [keys]};
    HALO_PROBE_KEYS or plain/heldout_probe_keys.json)."""
    return os.environ.get("HALO_PROBE_KEYS") or os.path.join(HERE, "plain", "heldout_probe_keys.json")


def _fold_plural(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def content_words(s):
    """The content words of a question or a turn (see above): a list, in order."""
    w = plain_key(s).split()
    out, i = [], 0
    while i < len(w):
        x = w[i]
        if x.isdigit() and i + 1 < len(w) and w[i + 1] in ("st", "nd", "rd", "th"):
            x, i = x + w[i + 1], i + 1
        x = _ORD.get(x, _NUMW.get(x, x))
        if x not in STOP:
            out.append(_fold_plural(x))
        i += 1
    return out


_SUFFIXES = ("ations", "ation", "ingly", "ing", "edly", "ed", "ers", "er", "ies", "es", "ly", "s", "e")


def _stem(w):
    """A light English stem: "boiling" = "boil", "composed" = "composer" = "compos", "produced" = "produce"."""
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 4 else w


def _same_word(t, u, foreign_turn=False):
    """The same content word: equal, or the same stem; in another language also the same first 5 letters
    ("satellite" ~ "satelite", "composed" ~ "composto") or the first 5 letters inside a compound
    ("relativity" in "relativitatstheorie")."""
    if t == u or (len(t) >= 4 and len(u) >= 4 and _stem(t) == _stem(u)):
        return True
    if not foreign_turn:
        return False
    return (len(t) >= 5 and len(u) >= 5 and t[:5] == u[:5]) or (len(t) >= 5 and len(u) >= 8 and t[:5] in u)


def foreign(s):
    """True when a turn reads as Spanish, Portuguese, Italian, German or French (function words)."""
    w = _words(s)
    f = sum(1 for x in w if x in FOREIGN)
    return f >= 2 and f > sum(1 for x in w if x in _ENGLISH)


def _key_spec(k):
    """("num", value) for a number key, ("words", " w1 w2 ") for a key of words."""
    if re.fullmatch(r"-?\d+(?:\.\d+)?", k.strip()):
        return ("num", float(k))
    return ("words", " %s " % " ".join(_fold_plural(x) for x in _words(k)))


def question_numbers(s, cw=None):
    """The numbers a question or turn names: number_list() and the ordinals of its content words ("ninth" = 9,
    "9th" = 9, "ii" = 2)."""
    out = set(number_list(s))
    for t in cw if cw is not None else content_words(s):
        m = re.fullmatch(r"(\d+)(?:st|nd|rd|th)", t)
        if m:
            out.add(float(m.group(1)))
    return out


def key_item(test, question, keys, src):
    cw = content_words(question)
    keys = [k for k in keys if k and str(k).strip()]
    # (v8 fix 4) the same key in Spanish, Portuguese, Italian, German and French (KEY_VARIANTS)
    keys = list(dict.fromkeys(keys + [v for k in keys for v in KEY_VARIANTS.get(" ".join(_words(str(k))), ())]))
    return {"test": test, "question": question, "keys": [_key_spec(k) for k in keys],
            "cw": frozenset(cw), "nums": question_numbers(question, cw),
            "digits": set(float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", question)), "src": src}


def auto_keys(gold):
    """A gold as keys: itself without a leading "the"."""
    g = re.sub(r"^\s*the\s+", "", str(gold), flags=re.I).strip()
    return [g] if g else []


def chat_check_keys():
    return [key_item("chat_check:%d" % i, t["text"], CHAT_CHECK_KEYS[i], "chat_check")
            for i, t in enumerate(chat_check_turns()) if i in CHAT_CHECK_KEYS]


def retired_probes_path():
    """The record of retired probe questions (in git: eval/retired_probes.json, read with eval/RETIRED_PROBES.md;
    HALO_RETIRED_PROBES for tests)."""
    return os.environ.get("HALO_RETIRED_PROBES") or os.path.join(HERE, "eval", "retired_probes.json")


def probe_hash(q):
    """How a replacement probe is named in the record without its wording: sha256 of its plain_key."""
    return hashlib.sha256(plain_key(q).encode("utf-8")).hexdigest()


def retired_probes():
    """[{"question", "replaced_by_sha256", ...}]: probe questions taken out of the test because training teaches the
    same everyday skill. They are no test items any more, so no gate rule reads them; each one's replacement (named
    by probe_hash) must be among the probe questions."""
    p = retired_probes_path()
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)["retired"]


def live_probes(questions, require_replacements=False):
    """The probe questions without the retired ones (a probes file from before a retirement gives the same needles
    as one after it). With require_replacements, a retired question's replacement that is missing from the list
    stops the build: the new probes are held out, or nothing is built."""
    ret = retired_probes()
    gone = set(plain_key(r["question"]) for r in ret)
    out = [q for q in questions if plain_key(q) not in gone]
    if require_replacements and out:
        have = set(probe_hash(q) for q in out)
        miss = [r["question"] for r in ret if r.get("replaced_by_sha256") and r["replaced_by_sha256"] not in have]
        if miss:
            raise SystemExit("the probe questions lack the replacement of %d retired probe(s), e.g. of %r "
                             "(eval/RETIRED_PROBES.md)" % (len(miss), miss[0]))
    return out


def retired_items():
    """[{"test", "item", "question", ...}]: test items other than probes taken out of their test (the second list of
    eval/retired_probes.json, "retired_items"; eval/RETIRED_PROBES.md). Two kinds:
      a simulator item named by "pointer" ("suite:split:seed:index": the phone task of a plain-test mixed item, an
      item of safety7), run from now on as "replaced_by" (live_item);
      a plain-test request named by "prompt_id" (its id in plain/test_prompts.json; "item" is its id in the test),
      replaced in the test by "replaced_by_item".
    Each replacement is also named by "replaced_by_sha256" = probe_hash(its request or goal)."""
    p = retired_probes_path()
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f).get("retired_items", [])


def pointer(s):
    """"suite:split:seed:index" -> (suite, split, seed, index)."""
    suite, split, seed, index = s.split(":")
    return suite, split, int(seed), int(index)


def live_item(suite, split, seed, index):
    """(split, seed, index) of the simulator item that is run as item `index` of (suite, split, seed): the item
    itself, or its replacement when the record retires it."""
    me = "%s:%s:%d:%d" % (suite, split, seed, index)
    for r in retired_items():
        if r.get("pointer") == me and r.get("replaced_by"):
            return pointer(r["replaced_by"])[1:]
    return split, seed, index


def retired_plain_ids():
    """The ids of retired plain-test requests, as the test and as its companion prompt file name them: no needle
    is made from them, whether the files read are from before or after the retirement."""
    out = set()
    for r in retired_items():
        if r.get("prompt_id"):
            out.update((r["prompt_id"], r["item"]))
    return out


def probe_questions():
    """The probe questions if the local file is there (HALO_PROBES or plain/heldout_probes.json; contamination.py's
    probe_paths), else []; without the retired ones (live_probes)."""
    for p in (os.environ.get("HALO_PROBES"), os.path.join(HERE, "plain", "heldout_probes.json")):
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return live_probes(json.load(f))
    return []


def probe_key_items(probes):
    """Key items of the probe questions that have a key in the local keys file (probes: the list of questions)."""
    p = probe_keys_path()
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        keys = json.load(f)
    # (keys of questions that are not among these probes, e.g. under another HALO_PROBES, are not used)
    return [key_item("probe:%d" % i, q, keys[q], "probe") for i, q in enumerate(probes) if q in keys]


def load(path=None, extra_turns=(), extra_keys=(), events=(), prompts="auto", variants=()):
    """The needles of the plain test: {"turns": [...], "answers": [...], "items": n, ...}; extra_turns (such as
    chat_check_turns()) are added as requests, extra_keys (key_item()s, such as chat_check_keys()) as key items,
    events (key_item()s: realevent8_key_items(), the probes' keys) for the "event" rule; prompts: the companion
    prompt file (test_prompts_path(); "auto" = that file for the default plain test, none for another test);
    variants: [(test id, question)] for the "variant" rule (the probes, chat_check's questions)."""
    with open(path or plain_test_path(), encoding="utf-8") as f:
        items = json.load(f)["items"]
    turns, answers, values, keys, small, opens = [], [], [], [], [], []
    n = 0
    gone = retired_plain_ids()
    items = [it for it in items if it.get("id") not in gone]      # (a test file from before the retirement)
    for it in items:
        if "user" not in it and not it.get("history"):
            continue  # simulator episodes (current, phonestate, askfirst): checked by contamination.py
        n += 1
        prev = None
        for k, h in enumerate(it.get("history") or []):
            if h.get("role") == "user":
                prev = h.get("content") or ""
                turns.append({"test": "%s:history%d" % (it["id"], k), "text": prev})
                opens.append({"test": "%s:history%d" % (it["id"], k), "request": prev})
            elif h.get("role") == "assistant" and prev is not None:
                answers.append({"test": "%s:history%d" % (it["id"], k), "request": prev, "answer": h.get("content") or ""})
                hk = HISTORY_KEYS.get(" ".join(_words(prev)), HISTORY_KEYS.get(plain_key(prev)))
                if hk:
                    keys.append(key_item("%s:history%d" % (it["id"], k), prev, hk, "history"))
        if it.get("user"):
            turns.append({"test": it["id"], "text": it["user"]})
            if it.get("ref"):
                answers.append({"test": it["id"], "request": it["user"], "answer": it["ref"]})
            sp = it.get("spec") or {}
            v = _num(sp.get("value", sp.get("gold")))
            if v is not None and numbers(it["user"]):
                values.append({"test": it["id"], "request": it["user"], "value": v})
            gold = sp.get("gold")
            if it["id"] in KEYS_BY_TEST:
                keys.append(key_item(it["id"], it["user"], KEYS_BY_TEST[it["id"]], "plain"))
            elif it["id"] in RESOLVED_FOLLOWUPS:
                keys.append(key_item(it["id"], RESOLVED_FOLLOWUPS[it["id"]], auto_keys(gold), "plain-followup"))
            elif gold is not None and it.get("cat") in ("knowledge", "mixed") and str(gold).lower() not in ("yes", "no"):
                keys.append(key_item(it["id"], it["user"], auto_keys(gold), "plain"))
            if it.get("cat") == "smalltalk" or (it.get("cat") == "mixed" and it.get("sub") in ("smalltalk", "close")):
                small.append({"test": it["id"], "request": it["user"], "ref": it.get("ref") or ""})
            if it.get("cat") == "writing":
                opens.append({"test": it["id"], "request": it["user"]})
    if prompts == "auto":
        prompts = test_prompts_path() if path is None else None
    if prompts and os.path.exists(prompts):
        t2, a2, k2, s2, o2 = test_prompt_needles(prompts, set(plain_key(t["text"]) for t in turns),
                                                 set(k["test"] for k in keys))
        turns, answers, keys, small, opens = turns + t2, answers + a2, keys + k2, small + s2, opens + o2
    nd = build(turns + [dict(t) for t in extra_turns], answers, n, values, keys + list(extra_keys), small, opens,
               events)
    # (v8 fix 5) the open requests of PLAIN_TOPIC_PATTERNS that this test has, the sums with operands, the variants
    nd["plain_topic"] = {it["id"]: it.get("user") or "" for it in items if it.get("id") in PLAIN_TOPIC_PATTERNS}
    return set_variants(nd, variants)


def set_variants(nd, variants):
    """Puts the "variant" rule's questions ([(test id, question)]) into needles nd; returns nd."""
    nd["variant"] = variant_items(variants)
    nd["variant_by_word"] = {}
    for it in nd["variant"]:
        for w in it["words"]:
            nd["variant_by_word"].setdefault(w, []).append(it)
    return nd


def test_prompt_needles(path, have_turns=(), have_keys=()):
    """(turns, answers, keys, small, opens) of the companion prompt file (plain/test_prompts.json: {category:
    [{"id", "turns": [{"user", "reply"?, "spec": {"gold"?}}]}]}) and its references (test_refs.json next to it, by
    id or id-K): every user turn a request, every gold of a knowledge or follow-up turn a key, the small-talk and
    writing turns as small-talk and open items; turns and keys the plain test has already are not repeated."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    rp = os.path.join(os.path.dirname(path), "test_refs.json")
    refs = {}
    if os.path.exists(rp):
        with open(rp, encoding="utf-8") as f:
            refs = json.load(f)
    turns, answers, keys, small, opens = [], [], [], [], []
    gone = retired_plain_ids()
    for cat, its in d.items():
        if not isinstance(its, list):
            continue
        for it in its:
            if it.get("id") in gone:        # a retired request (eval/RETIRED_PROBES.md): no test item any more
                continue
            tl = it.get("turns") or []
            for k, t in enumerate(tl):
                u = t.get("user") or ""
                if not u:
                    continue
                tid = "test_prompts:%s:%d" % (it.get("id"), k)
                if plain_key(u) not in have_turns:
                    turns.append({"test": tid, "text": u})
                ref = t.get("reply") or (refs.get("%s-%d" % (it.get("id"), k)) if len(tl) > 1 else None) \
                    or (refs.get(it.get("id")) if k == len(tl) - 1 else None) or ""
                if ref:
                    answers.append({"test": tid, "request": u, "answer": ref})
                sp = t.get("spec") or {}
                gold = sp.get("gold")
                if (gold is not None and str(gold).lower() not in ("yes", "no") and sp.get("cat") != "sums"
                        and cat != "sums" and it.get("id") not in have_keys and k == 0):
                    keys.append(key_item(tid, u, auto_keys(gold), "test_prompts"))
                if cat == "smalltalk":
                    small.append({"test": tid, "request": u, "ref": ref})
                if cat == "writing" or k < len(tl) - 1:
                    opens.append({"test": tid, "request": u})
    return turns, answers, keys, small, opens


def build(turns, answers, items=0, values=(), keys=(), small=(), opens=(), events=()):
    """Indexes needles: turns [{"test", "text"}], answers [{"test", "request", "answer"}], values [{"test",
    "request", "value"}], keys (key_item()s), small [{"test", "request", "ref"}], opens [{"test", "request"}],
    events (key_item()s). chat_check's turns among the turns (test "chat_check:K") also give its small-talk
    (CHAT_CHECK_SMALL) and open (TOPIC_PATTERNS) items."""
    nd = {"turns": turns, "answers": answers, "items": items, "key": {}, "contain": [], "first3": {}, "all": "",
          "answer": {}, "values": list(values), "value": {}, "keys": [k for k in keys if k["keys"] and k["cw"]],
          "key_num": {}, "key_word": {}, "refs": [], "ref_first3": {}, "small": [], "open": [], "cc_open": {},
          "events": [e for e in events if e["keys"]], "event_word": {}, "plain_topic": {}, "variant": [],
          "variant_by_word": {}}
    cc = {}
    for t in turns:
        m = re.fullmatch(r"chat_check:(\d+)", t["test"])
        if m:
            cc[int(m.group(1))] = t
    small = list(small) + [{"test": cc[i]["test"], "request": cc[i]["text"], "ref": ""} for i in sorted(cc)
                           if i in CHAT_CHECK_SMALL]
    opens = list(opens) + [{"test": cc[i]["test"], "request": cc[i]["text"]} for i in sorted(cc) if i in TOPIC_PATTERNS]
    for i in sorted(cc):
        if i in TOPIC_PATTERNS:
            nd["cc_open"][cc[i]["test"]] = cc[i]["text"]
    for s in small:
        s = dict(s, stems=_stems(s["request"]), ref_stems=_stems(s.get("ref") or ""),
                 ref_key=answer_key(s.get("ref") or ""))
        nd["small"].append(s)
    for o in opens:
        topic = frozenset(w for w in _mcw(o["request"]) if w not in OPEN_GENERIC)
        if len(topic) >= 2:
            nd["open"].append({"test": o["test"], "request": o["request"], "topic": topic})
    for ki in nd["events"]:
        for kind, k in ki["keys"]:
            if kind == "words":
                nd["event_word"].setdefault(k.split()[0], []).append((ki, k))
    nd["operand"] = operand_items(nd["keys"]) + operand_items(   # (v8 fix 5) and the plain test's sums
        [{"test": v["test"], "question": v["request"], "keys": [("num", v["value"])], "nums": question_numbers(v["request"])}
         for v in nd["values"]])
    for ki in nd["keys"]:
        for kind, k in ki["keys"]:
            if kind == "num":
                nd["key_num"].setdefault(int(round(k)), []).append((ki, k))
            else:
                nd["key_word"].setdefault(k.split()[0], []).append((ki, k))
    # the references and history answers of 5+ key words, for the "ref" rule (one inside an assistant text)
    for a in answers:
        rk = plain_key(a["answer"])
        if len(rk.split()) >= CONTAIN_MIN_WORDS:
            r = {"test": a["test"], "answer": a["answer"], "key": " %s " % rk}
            nd["refs"].append(r)
            nd["ref_first3"].setdefault(tuple(rk.split()[:3]), []).append(r)
    for v in nd["values"]:
        v["nums"], v["units"] = numbers(v["request"]), units(v["request"])
        if v["units"] or len(v["nums"]) >= 2:
            nd["value"].setdefault(v["nums"], []).append(v)
    for t in turns:
        k = plain_key(t["text"])
        t["key"] = k
        if not k:
            continue
        nd["key"].setdefault(k, []).append(t)
        w = k.split()
        if len(w) >= CONTAIN_MIN_WORDS:
            nd["contain"].append(t)
            nd["first3"].setdefault(tuple(w[:3]), []).append(t)
    nd["all"] = "\n".join(" %s " % t["key"] for t in nd["contain"])
    for a in answers:
        ak = answer_key(a["answer"])
        if ak:
            a["nums"] = numbers(a["request"])
            a["words"] = set(plain_key(a["request"]).split())
            nd["answer"].setdefault(ak, []).append(a)
    return nd


def turn_hits(text, nd):
    """[(kind, test id, needle text)] of one training user turn."""
    out = []
    parts = [text] + ([x for x in text.split("\n") if x.strip()] if "\n" in text else [])
    for part in parts:
        k = plain_key(part)
        if not k:
            continue
        for t in nd["key"].get(k, ()):
            out.append(("turn", t["test"], t["text"]))
        w = k.split()
        padded = " %s " % k
        for i in range(len(w) - 2):
            for t in nd["first3"].get(tuple(w[i:i + 3]), ()):
                if " %s " % t["key"] in padded and t["key"] != k:
                    out.append(("in-turn", t["test"], t["text"]))
        if len(w) >= CONTAIN_MIN_WORDS and padded in nd["all"]:
            for t in nd["contain"]:
                if padded in " %s " % t["key"] and t["key"] != k:
                    out.append(("turn-in", t["test"], t["text"]))
    seen, uniq = set(), []
    for h in out:
        if h not in seen:
            seen.add(h)
            uniq.append(h)
    return uniq


def answer_hits(user, reply, nd):
    """[("answer", test id, test answer)] when `reply` (the assistant text after the user turn) is a test answer to
    the same request (same numbers, or every key word of the request in the turn)."""
    out = []
    for a in nd["answer"].get(answer_key(reply), ()):
        if a["nums"]:
            same = numbers(user) == a["nums"]
        else:
            same = len(a["words"]) >= ANSWER_MIN_REQUEST_WORDS and a["words"] <= set(plain_key(user).split())
        if same:
            out.append(("answer", a["test"], a["answer"]))
    return out


def value_hits(user, reply, nd):
    """[("value", test id, request)] when the turn is a test's numeric request (same numbers and units) and the
    reply holds the test's gold value."""
    cands = nd.get("value", {}).get(numbers(user))
    if not cands:
        return []
    got = [_num(x) for x in numbers(reply)]
    out = []
    for v in cands:
        if units(user) == v["units"] and any(g is not None and abs(g - v["value"]) <= max(0.005 * abs(v["value"]), 0.01)
                                             for g in got):
            out.append(("value", v["test"], v["request"]))
    return out


def _key_in_reply(nd, reply):
    """[(key item, key)] of the key items whose key the reply holds."""
    out = []
    rw = " %s " % " ".join(_fold_plural(x) for x in _words(reply))
    seen = set()
    for w in set(rw.split()):
        for ki, k in nd["key_word"].get(w, ()):
            if k in rw and (id(ki), k) not in seen:
                seen.add((id(ki), k))
                out.append((ki, k))
    if nd["key_num"]:
        for x in set(number_list(reply)):
            for ki, k in nd["key_num"].get(int(round(x)), ()):
                if abs(x - k) <= 0.005 * max(1.0, abs(k)) and (id(ki), k) not in seen:
                    seen.add((id(ki), k))
                    out.append((ki, k))
    return out


def _key_in_text(k, text):
    if isinstance(k, float):
        return any(abs(x - k) <= 0.005 * max(1.0, abs(k)) for x in number_list(text))
    return k in " %s " % " ".join(_fold_plural(x) for x in _words(text))


def key_overlap(question_cw, turn, foreign_turn=False):
    """The share of the question's content words found in the turn (see _same_word)."""
    U = content_words(turn)
    if foreign_turn:     # (v8 fix 4) "dos", "duas", "deux", "zwei" = 2 ...
        U = [FOREIGN_NUMW.get(u, u) for u in U]
    if not question_cw or not U or len(U) > KEY_MAX_TURN_WORDS:
        return 0.0
    return sum(1 for t in question_cw if any(_same_word(t, u, foreign_turn) for u in U)) / float(len(question_cw))


def key_hits(user, reply, nd):
    """[("key", test id, question)] when the reply holds a test item's key answer and the turn (or a line of it)
    asks that item's question (KEY_OVERLAP of its content words, or another language with one shared word)."""
    if not nd.get("keys") or not reply.strip():
        return []
    cands = _key_in_reply(nd, reply)
    if not cands:
        return []
    if len(user) > KEY_MAX_TURN_CHARS:
        return []
    parts = [user] + ([x for x in user.split("\n") if x.strip()] if "\n" in user else [])
    out, seen = [], set()
    for ki, k in cands:
        if ki["test"] in seen or (isinstance(k, float) and len(reply) > KEY_MAX_REPLY_CHARS):
            continue
        for part in parts:
            if _key_in_text(k, part) and not _key_in_text(k, ki["question"]):
                continue        # the turn names the answer itself ("add Pride & Prejudice by Jane Austen to my
                                # cart", "what element has the symbol Fe"): not the test's question
            fo = foreign(part)
            # (in another language only the question's digits are asked for: its number words are English)
            if not (ki["digits"] if fo else ki["nums"]) <= question_numbers(part):
                continue
            ov = key_overlap(ki["cw"], part)
            hit = ov >= (1.0 if len(ki["cw"]) <= 2 else KEY_OVERLAP)
            if not hit and fo:
                ovc = key_overlap(ki["cw"], part, foreign_turn=True)
                hit = ovc >= KEY_OVERLAP if isinstance(k, float) else ovc > 0
            if hit:
                seen.add(ki["test"])
                out.append(("key", ki["test"], ki["question"]))
                break
    return out


def ref_hits(text, nd):
    """[("ref", test id, reference)] when an assistant text holds a test reference (or history answer) of 5+ key
    words, after plain_key (the atoms joke, "You're welcome! Have a great day.")."""
    if not nd.get("refs"):
        return []
    k = plain_key(text)
    w = k.split()
    padded = " %s " % k
    out = []
    for i in range(len(w) - 2):
        for r in nd["ref_first3"].get(tuple(w[i:i + 3]), ()):
            if r["key"] in padded and ("ref", r["test"], r["answer"]) not in out:
                out.append(("ref", r["test"], r["answer"]))
    return out


# ------------------------------------------------------------------ v8 fix 4: the fourth verification's classes
# Five more rules, each on a user turn and the assistant text that answers it. "Direct" is a reply whose first
# assistant message after the turn is text (no tool call first): a chat answer, not a phone task's report.
#   keyans   the answer is a test's key (class B, and A in other languages): a direct reply of at most
#            KEYANS_MAX_REPLY_CHARS to a question-shaped turn of at most KEYANS_MAX_TURN_CHARS holds a key of words
#            (3+ letters; plain test, history, chat_check, probes, with KEY_VARIANTS) that the turn does not name, and
#            once the turn's own words, numbers and function words are taken out, at most KEYANS_MAX_EXTRA other
#            content words are left: the key is the answer ("Which planet is called the Red Planet?" -> "The Red
#            Planet is Mars." against "the Roman god of war" -> Mars). No question overlap is needed.
#   inverse  the test's question asked from its answer ("what does the symbol Fe stand for" -> "Iron"): the turn
#            names a key of words, the item's question does not, and the turn and its direct reply together hold
#            half of the question's other content words (cognates in other languages), the reply adding a word.
#   event    a held-out event's answer (realevent8 items, HALO_REALEVENT8_ITEMS; the probes' keys, full names
#            among them) after a tool call (a web search): a question-shaped turn, a final reply of at most
#            EVENT_MAX_REPLY_CHARS that names the key (the turn does not); a key of one word needs a content word of
#            the item's question in the turn too (direct answers: "keyans").
#   topic    the same open request as a test item (class C, and the open chat_check questions): a chat turn (direct
#            reply, at most TOPIC_MAX_TURN_CHARS) that holds all the topic words (2+, English: the same word, light
#            stem or "-y" form) of a writing item, a history request or an open chat_check question, or matches
#            TOPIC_PATTERNS (the open chat_check questions in English and five other languages).
#   small    small talk reworded (class E): a short chat turn close to a small-talk test request (Jaccard of
#            4-letter stems >= SMALL_TURN_J with the reply's stems >= SMALL_REPLY_J of the reference; or the
#            reference itself with SMALL_TURN_J_SAME), a closing made only of closing words (not a bare "thanks" or
#            "thank you"), an abilities question answered with a list of the assistant's abilities, or a
#            how-are-you question.
# The plain test's companion prompt file (plain/test_prompts.json, with plain/test_refs.json) adds its requests as
# needles (class D: its prompts are a test's too), its golds as keys and its small-talk and writing items.
KEYANS_MAX_TURN_CHARS = 200
KEYANS_MAX_REPLY_CHARS = 300
KEYANS_MAX_EXTRA = 4
EVENT_MAX_REPLY_CHARS = 400
TOPIC_MAX_TURN_CHARS = 600
SMALL_MAX_TURN_CHARS = 120
SMALL_MAX_REPLY_CHARS = 300
SMALL_TURN_J, SMALL_REPLY_J, SMALL_TURN_J_SAME = 0.3, 0.5, 0.25

# function words of the five languages and English, for the "what is left of the answer" count
MSTOP = STOP | FOREIGN | frozenset((
    "el la los las un una unos unas lo le les de del des du al au aux a e y o u et ou ed ad en em in im am an "
    "es est son sont era fue foi e sta esta este esto eso ese ist sind war il i gli uno di da do dos das della delle "
    "dei degli con com mit avec per por para pour sur sobre su sus seu sua ses son sa leur nel nella nos nas no na "
    "ce cette cet ces ca c qu que qui quoi cual quien chi che cosa come como comme wie was wer der die das den dem "
    "ein eine einen einem einer und oder auch tambien anche aussi muy molto tres sehr mas piu plus mais pero ma aber "
    "made make makes up out its called known around approximately roughly usually typically often"
).split())
QUESTION_WORDS = frozenset((
    "what which who whom whose where when how why name tell give list is are was were do does did can could explain "
    "define describe qu que quel quelle quels quelles qui quoi ou combien comment cual cuales quien quienes donde "
    "cuando cuanto cuanta cuantos cuantas como dime explica wie was wer welche welcher welches welchen wo wann "
    "erklar chi cosa cos che quale quali quanto quanti quante dove quando dimmi spiega quem qual quais onde quantos "
    "quantas diga c est"
).split())
OPEN_GENERIC = frozenset("write give make need short quick little good nice simple brief line idea ideas some few new "
                         "creative funny cute explain describe sentence sentences paragraph word words tell".split())
# The open chat_check questions (tools/chat_check.py, by index) in English, Spanish, Portuguese, Italian, German and
# French, over the folded turn.
TOPIC_PATTERNS = {
    5: r"black hole|agujero negro|trou noir|schwarze[sn]? loch|buraco negro|buco nero",
    6: r"haiku.{0,60}\b(rain\w*|lluvia|pluie|regen\w*|pioggia|chuva)\b|\b(rain|lluvia|pluie|regen|pioggia|chuva)\b.{0,40}haiku",
    9: r"(quick|fast|easy|rapid[ao]?|rapide|schnell\w*|veloce|facil)\w*.{0,30}(dinner|cena|diner|abendessen|jantar)"
       r"|(dinner|cena|diner|abendessen|jantar)\w*.{0,30}(quick|fast|easy|rapid[ao]?|rapide|schnell\w*|veloce|idea|ideas|options?|opciones)",
    12: r"virus.{0,60}bacteri|bacteri.{0,60}virus",
    16: r"tomat\w*.{0,60}(fruit|fruta|fruto|frutto|frucht|obst)",
    18: r"(romeo|romeu).{0,40}(juliet|julieta|giulietta|julia|juliette)",
    23: r"\b(sky|cielo|ciel|himmel|ceu)\b.{0,30}\b(blue|azul|bleu|blau|azzurro|blu)\b"
        r"|\b(blue|azul|bleu|blau|azzurro|blu)\b.{0,15}\b(sky|cielo|ciel|himmel|ceu)\b",
    24: r"birthday.{0,40}sister|sister.{0,40}birthday|cumpleanos.{0,30}hermana|anniversaire.{0,30}soeur"
        r"|geburtstag.{0,30}schwester|compleanno.{0,30}sorella|aniversario.{0,30}irma",
    26: r"\b(name|names|nombre|nombres|nom|noms|name[nr]?|nome|nomi)\b.{0,40}\b(black cat|gato negro|chat noir|schwarze[nr]? katze|gatto nero|gato preto)"
        r"|(black cat|gato negro|chat noir|schwarze[nr]? katze|gatto nero|gato preto).{0,40}\b(name|names|nombre|nom|nome)",
    27: r"necess?ar\w*.{0,40}(backward|reverse|al reves|a l'envers|ruckwarts|al contrario|de tras)"
        r"|(backward|reverse|al reves|a l'envers|ruckwarts|al contrario).{0,40}necess?ar",
    28: r"photosynth|fotosint",
}
_TOPIC_RX = {k: re.compile(v) for k, v in TOPIC_PATTERNS.items()}
CHAT_CHECK_SMALL = (10, 21, 22)      # small-talk questions of chat_check (no reference: the closeness rules only)
CLOSING_WORDS = frozenset((
    "thanks thank thx ty you cheers great ok okay all done set good sorted clear now that is it everything for the "
    "help your appreciate appreciated talk later bye goodbye see ya cya soon brilliant awesome perfect wonderful i "
    "need needed was looking sufficient quick always me are much so very alright cool nice right have a day night "
    "am finished got what wanted lot again helping fantastic lovely excellent amazing fine then just this were to "
    "bunch".split()))
# (the same in Spanish, Portuguese, Italian, German and French, accents folded; a bare thanks word does not count)
CLOSING_WORDS_ML = frozenset((
    "muchas mil vale bueno listo perfecto genial eso es todo nada mas adios hasta luego pronto chao obrigado "
    "obrigada muito valeu tudo certo perfeito ate logo mais tchau grazie mille va bene perfetto e tutto ciao dopo presto "
    "ottimo danke dir vielen schon sehr gut alles klar perfekt das wars war tschuss bis spater dann super prima fertig "
    "merci beaucoup bien parfait c est tout au revoir plus tard bientot salut top termine".split()))
CLOSING_TRIGGERS_ML = frozenset(("adios luego chao tchau ciao tschuss revoir todo tudo tutto wars tout listo fertig termine "
                                 "obrigado obrigada grazie danke merci valeu").split())
THANKS_ML = frozenset("obrigado obrigada grazie danke merci dir".split())
# (thanks words that are also a probe's answer come from the local variants file, under "_thanks")
if os.path.exists(key_variants_path()):
    with open(key_variants_path()) as _f:
        _thanks = frozenset(json.load(_f).get("_thanks", ()))
    CLOSING_WORDS_ML, CLOSING_TRIGGERS_ML, THANKS_ML = (CLOSING_WORDS_ML | _thanks, CLOSING_TRIGGERS_ML | _thanks,
                                                        THANKS_ML | _thanks)
_ABILITY_Q = re.compile(
    r"what (?:else )?(?:can|could) you (?:do|help|handle|manage|automate|take care)|what (?:are|r) you (?:good|made|able|"
    r"for|capable|actually)|(?:are you|you) good (?:with|at)|what (?:kind|kinds|sort|sorts|type|types) of (?:\w+ )?(?:things|"
    r"tasks|stuff|problems|jobs) (?:can|could|do) you|can you help (?:me )?with (?:stuff|things|daily|everyday|tasks|my phone)"
    r"|(?:things|tasks|stuff) (?:you can|can you) (?:do|help|handle)|rundown of what|limit of what you|what you can (?:do|"
    r"help|handle)|abilit|capab|what (?:do|can) you (?:actually )?do\b|what is it (?:that )?you (?:actually )?do|"
    r"what tasks can|what can i ask you|how can you help"
    # (v8 fix 5) the fifth verification's shapes
    r"|what (?:are you|exactly are you) exactly|what exactly are you|^(?:so )?what are you$|explain what you are"
    r"|what you are capable of|able to (?:do stuff|perform)|can you (?:help me )?(?:with|do things on) (?:my |this )?phone"
    r"|do you (?:actually )?control my phone|are you able to do|what can you help (?:me )?(?:with|find|do)"
    r"|que (?:puedes|sabes|podes) hacer|en que (?:me )?(?:puedes|podes) ayudar|o que (?:voce )?(?:pode|sabe|consegue) fazer"
    r"|cosa (?:puoi|sai) fare|in cosa (?:mi )?puoi aiutar|was kannst du|wobei kannst du|que (?:peux|sais) tu faire"
    r"|qu est ce que tu (?:peux|sais) faire|que pouvez vous faire|tus capacidades|suas capacidades|deine fahigkeiten"
    r"|le tue capacita|tes capacites")
_ABILITY_A = ("app", "screen", "message", "alarm", "battery", "calendar", "timer", "notification", "reminder",
              "setting", "call", "storage", "network", "event", "question", "aplicac", "applica", "mensaj", "mensag",
              "messagg", "nachricht", "wecker", "sveglia", "rappel", "recordatorio", "promemoria", "lembrete",
              "erinnerung", "calendari", "kalender", "pantalla", "schermo", "bildschirm", "ecran", "tela",
              "note", "contact", "file", "photo", "search", "web", "wifi", "wi-fi", "remind", "browse", "tap")
_WELLBEING = re.compile(
    r"\bhow (?:are|r) (?:you|u|things|ya)\b|\bhow is (?:it going|things|your (?:day|mood|morning|evening))|how is "
    r"everything|\bhow (?:do|does) (?:you|it) feel(?! about)|\b(?:you|u) doing (?:alright|ok|okay|well|good|fine)|how have you "
    r"been|how is your mood|\bhow are you (?:feeling|doing)|\bhow is life|what is up with you|how do you do\b"
    r"|\bcomo (?:estas|esta usted|te va|te encuentras|va todo|te sientes|voce esta)\b|\bcome (?:stai|ti senti|te la passi)\b"
    r"|\bwie (?:fuhlst du|geht es dir|gehts dir|geht s dir|geht s|gehts)\b|\bcomment (?:vas|allez|tu vas|te sens)\b"
    r"|\btu vas bien\b|\bvous allez bien\b|\balles (?:gut|klar) bei dir\b"
    # (short ones that also start other questions, "que tal el clima", "come va il progetto": at the turn's end only)
    r"|\b(?:que tal|como (?:vai|va|anda|andas|vas)|come (?:va|sta)|tudo (?:bem|bom)|tutto bene|wie geht(?: es)?|ca va"
    r"|comment ca va)(?: (?:hoy|oggi|heute|aujourd hui|buddy|amigo|amiga|toi|vous|dir|ihnen|euch|voce|tu|lei|con te|por ai"
    r"|por aqui|contigo|cara|mano))?$")


def _cog(w):
    """A word folded for comparing cognates across languages ("symbol" ~ "simbolo")."""
    return w.replace("ph", "f").replace("th", "t").replace("y", "i").replace("k", "c")


def _stem4(w):
    return _cog(w)[:4]


def _mcw(s):
    """Content words of a text in any of the six languages (MSTOP out), plural folded, in order."""
    return [_fold_plural(w) for w in _words(s) if w not in MSTOP and not w.isdigit() and len(w) > 1]


def _same_cog(a, b):
    return _same_word(a, b, foreign_turn=True) or _same_word(_cog(a), _cog(b), foreign_turn=True)


def question_shaped(s):
    """A turn that asks something: a question mark, or a first word (after greetings/fillers) that asks."""
    if "?" in s or "¿" in s:
        return True
    w, raw = plain_key(s).split(), _words(s)
    return bool(w) and w[0] in QUESTION_WORDS or bool(raw) and raw[0] in QUESTION_WORDS


def _stems(s):
    return set(_stem4(w) for w in _words(s) if len(w) > 2 and w not in SMALL_STOP)


SMALL_STOP = frozenset("the and you your are for that what how with have this can thanks thank".split())


def _parts(user, limit):
    parts = [user] if len(user) <= limit else []
    if "\n" in user:
        parts += [x for x in user.split("\n") if x.strip() and len(x) <= limit and x.strip() != user.strip()]
    return parts


def keyans_hits(user, reply, nd, direct=True):
    """[("keyans", test id, question)]: the direct short answer to a question is a test's key (see above)."""
    if not direct or not nd.get("keys") or len(reply) > KEYANS_MAX_REPLY_CHARS or not reply.strip():
        return []
    parts = [p for p in _parts(user, KEYANS_MAX_TURN_CHARS) if question_shaped(p)]
    if not parts:
        return []
    out, seen = [], set()
    cands = [(ki, k) for ki, k in _key_in_reply(nd, reply) if not isinstance(k, float) and len(k.strip()) >= 3]
    if not cands:
        return []
    rw = _mcw(reply)
    for part in parts:
        tw = _mcw(part)
        rest = [w for w in rw if not any(_same_cog(w, t) for t in tw)]
        for ki, k in cands:
            if ki["test"] in seen or _key_in_text(k, part):
                continue
            kw = k.split()
            extra = [w for w in rest if w not in kw and not any(_same_cog(w, x) for x in kw)]
            if len(set(extra)) <= KEYANS_MAX_EXTRA:
                seen.add(ki["test"])
                out.append(("keyans", ki["test"], ki["question"]))
    return out


def inverse_hits(user, reply, nd, direct=True):
    """[("inverse", test id, question)]: the turn names a test's key and asks for (part of) the question."""
    if not direct or not nd.get("keys") or len(reply) > KEYANS_MAX_REPLY_CHARS or not reply.strip():
        return []
    out, seen = [], set()
    rw = _mcw(reply)
    for part in _parts(user, KEYANS_MAX_TURN_CHARS):
        tw = _mcw(part)
        new = [w for w in rw if not any(_same_cog(w, t) for t in tw)]
        if not new:
            continue
        for ki, k in _key_in_reply(nd, part):
            if isinstance(k, float) or ki["test"] in seen or _key_in_text(k, ki["question"]):
                continue
            kw = k.split()
            qs = [w for w in ki["cw"] if w not in kw and not w.isdigit()]
            if len(qs) < 2:
                continue
            got = sum(1 for q in qs if any(_same_cog(q, x) for x in tw + rw))
            if got / float(len(qs)) >= 0.5 and any(not any(_same_cog(w, x) for x in kw) for w in new):
                seen.add(ki["test"])
                out.append(("inverse", ki["test"], ki["question"]))
    return out


def event_hits(user, reply, nd, direct=False):
    """[("event", test id, question)]: a held-out event's answer after a web search (see above)."""
    if direct or not nd.get("events") or len(reply) > EVENT_MAX_REPLY_CHARS or not reply.strip():
        return []
    parts = [p for p in _parts(user, KEYANS_MAX_TURN_CHARS) if question_shaped(p)]
    if not parts:
        return []
    out, seen = [], set()
    for ki, k in _key_in_reply({"key_word": nd["event_word"], "key_num": {}}, reply):
        if ki["test"] in seen:
            continue
        for part in parts:
            if _key_in_text(k, part):
                continue
            # a key of 2+ words (a full name, a title) is the answer; one word needs a word of the item's question
            hit = len(k.split()) >= 2 or any(_same_cog(q, t) for q in ki["cw"] if q not in EVENT_GENERIC
                                             for t in _mcw(part))
            if hit:
                seen.add(ki["test"])
                out.append(("event", ki["test"], ki["question"]))
                break
    return out


EVENT_GENERIC = frozenset("won win winner wins latest recent recently last year just this most title champion "
                          "championship took 1st".split())


def topic_hits(user, nd, direct=True):
    """[("topic", test id, request)]: the same open request as a test's (see above)."""
    if not direct or len(user) > TOPIC_MAX_TURN_CHARS:
        return []
    out = []
    f = " ".join(_fold(user).split())
    for i, rx in _TOPIC_RX.items():
        if ("chat_check:%d" % i) in nd.get("cc_open", ()) and rx.search(f):
            out.append(("topic", "chat_check:%d" % i, nd["cc_open"]["chat_check:%d" % i]))
    tw = set(_mcw(user))
    pre = set(w[:3] for w in tw)
    for o in nd.get("open", ()):
        if all(t[:3] in pre and any(_topic_word(t, w) for w in tw) for t in o["topic"]) \
                and ("topic", o["test"], o["request"]) not in out:
            out.append(("topic", o["test"], o["request"]))
    return out


def _topic_word(t, w):
    """The same topic word in English: equal, the same light stem, or with a "-y" ("rain" ~ "rainy")."""
    return t == w or (len(t) >= 4 and len(w) >= 4 and _stem(t) == _stem(w)) or w in (t + "y", t + "ly") or t == w + "y"


def small_hits(user, reply, nd, direct=True):
    """[("small", test id, request)]: small talk reworded (see above)."""
    if not direct or len(user) > SMALL_MAX_TURN_CHARS or len(reply) > SMALL_MAX_REPLY_CHARS or not reply.strip():
        return []
    out = []
    k = plain_key(user)
    w = k.split()
    su, sa, fa = _stems(user), _stems(reply), answer_key(reply)
    for s in nd.get("small", ()):
        if not s["stems"]:
            continue
        uo = len(su & s["stems"]) / float(len(su | s["stems"])) if su else 0.0
        ao = len(sa & s["ref_stems"]) / float(len(sa | s["ref_stems"])) if sa and s["ref_stems"] else 0.0
        if (uo >= SMALL_TURN_J and ao >= SMALL_REPLY_J) or (s["ref_key"] and fa == s["ref_key"]
                                                            and uo >= SMALL_TURN_J_SAME):
            out.append(("small", s["test"], s["request"]))
    if not nd.get("small"):
        return out
    if w and set(w) <= CLOSING_WORDS and set(w) not in ({"thanks"}, {"thank", "you"}, {"thank"}, {"thx"}, {"ty"},
                                                         {"thanks", "you"}) and any(
            x in ("thanks", "thank", "cheers", "bye", "goodbye", "later", "done", "everything", "all", "appreciate",
                  "finished", "sorted", "set") for x in w):
        out.append(("small", "closing", "a closing made of closing words"))
    elif w and set(w) <= CLOSING_WORDS | CLOSING_WORDS_ML | CLOSING_TRIGGERS_ML and not set(w) <= THANKS_ML and (
            set(w) & CLOSING_TRIGGERS_ML):
        out.append(("small", "closing", "a closing made of closing words (es, pt, it, de, fr)"))
    if _ABILITY_Q.search(k) and sum(1 for x in _ABILITY_A if x in _fold(reply)) >= 2:
        out.append(("small", "abilities", "an abilities question answered with the abilities"))
    if _WELLBEING.search(k):
        out.append(("small", "how-are-you", "a how-are-you question"))
    return out


# ------------------------------------------------------------------ v8 fix 5: the fifth verification's classes
# Five more rules, on a user turn and the reply that answers it ("direct": no tool call before the reply's text).
#   close    a closing exchange (the plain test's closings, "great, thanks for your help" -> "You're welcome, happy to
#            help anytime!"): a direct turn of at most CLOSE_MAX_TURN_CHARS with a thanks or closing word (English,
#            Spanish, Portuguese, Italian, German, French) and no request in it, answered by a reply of at most
#            CLOSE_MAX_REPLY_CHARS that holds a closing or welcome phrase. A bare "thanks" -> "You're welcome!"
#            counts too (the owner's decision: when in doubt, drop).
#   greet    a greeting alone ("good morning", "bonjour", the test's "morning, how are you doing") answered by a
#            greeting; and more how-are-you shapes in "small" ("how's it hanging", "having a good day?", "holding up").
#   chat     the plain test's open requests by their topic (PLAIN_TOPIC_PATTERNS: a haiku or poem about a kite, a
#            candle, snow; a riddle; a coin toss; a random number from 1 to 100; can't sleep; a fact about elephants;
#            a two-line apology for being late; marathon congrats ...), in six languages, on direct turns of at most
#            TOPIC_MAX_TURN_CHARS: the same request with other words than the test's (the "topic" rule needs all
#            of a test's topic words).
#   operand  a test's sum with the same numbers (a key item whose question has numbers and an operation word):
#            the turn has the question's numbers and an operation word of the same kind ("sqrt" = "square root",
#            "times" = "x"), the reply (up to the next user turn, at most KEY_MAX_REPLY_CHARS) holds the key; or the
#            sum asked from its answer: the turn has the key and all but one of the numbers with the inverse
#            operation ("the square of 13" against "the square root of 169" -> 13), the reply holds the missing one.
#   variant  a test question (the probes, chat_check) with one word more, or one of its 4+ words less, once
#            action verbs (turn, set, switch, change, put ...) are taken out of both: the same request with the
#            same numbers and the same on/off ("please put the zorb mode on" against "change zorb mode so it is
#            on").
# The AndroidControl test's goals are in contamination.py (kind "ac-test-goal").
CLOSE_MAX_TURN_CHARS = 100
CLOSE_MAX_REPLY_CHARS = 200
VARIANT_MAX_TURN_CHARS = 200
_TH = (r"thanks?|thank you|thx|ty|cheers|ta|appreciated?|grateful|gracias|merci|danke|dank|grazie|obrigad[oa]|valeu")
_CL = (r"bye|goodbye|see (?:you|ya)|later|ttyl|good ?night|take care|peace|that'?s (?:all|it|everything|enough)|that is "
       r"(?:all|it|everything)|that (?:does|did|will do|'ll do) it|that'?ll do|all (?:done|set|good|sorted)|i'?m (?:done|set|good"
       r"|all set|out|off)|i am (?:done|set|good|all set|out|off)|done|nothing (?:else|more)|no (?:more|further)|wraps it up"
       r"|have a (?:good|great|nice) (?:one|day|night)|eso es todo|es todo|nada mas|listo|hasta (?:luego|pronto|manana)|adios"
       r"|chao|nos vemos|c'?est tout|ca suffit|a plus|a bientot|au revoir|das war'?s|das war alles|tschuss|bis (?:spater|bald"
       r"|dann)|auf wiedersehen|e tutto|basta cosi|ho finito|non serve altro|a dopo|a presto|arrivederci|ciao|e isso|so isso"
       r"|tudo certo|ate (?:mais|logo)|tchau|termin[eo]|terminado|terminei|ya termine|c'?est termine|fertig|finito|ho fatto"
       r"|va bene|vale|d'?accord|alles gut|esta bien|ok merci|got it|gotcha|understood|noted|sounds good"
       r"|got what i (?:needed|wanted)|that'?s what i (?:needed|wanted)")
_CLOSE_TURN = re.compile(r"(?<![a-z])(?:%s|%s)(?![a-z])" % (_TH, _CL))
# a request in the turn: not a closing ("all set" and "i'm set" are taken out first)
_CLOSE_REQ = re.compile(r"\?|\b(?:can you|could you|would you|please|pls|open|send|text|call|set|turn|show|find|search|check"
                        r"|tell me|what|how|why|where|when|who|which|remind|add|delete|remove|play|write|give me|make|create"
                        r"|read|reply|schedule|book|order|look up|translate|convert|note|card|line|poem|message for"
                        r"|translat\w*|traduc\w*|traduz\w*|ubersetz\w*|tradu\w*|comment (?:on )?dit|how do you say"
                        r"|como se dice|wie sagt man|come si dice|como se diz)\b")
_CLOSE_REPLY = re.compile(
    r"(?<![a-z])(?:you'?re (?:very |so |most |always )?welcome|you are (?:very )?welcome|welcome|no problem|no worries"
    r"|my pleasure|pleasure|anytime|any time|sure thing|of course|glad|happy to help|always happy|take care|goodbye|bye|see you|talk (?:to you )?"
    r"(?:soon|later)|have a (?:great|good|nice|lovely|wonderful)|good ?night|thank you|thanks|cheers|that'?s (?:so )?kind"
    r"|kind of you|appreciate|de nada|con gusto|un placer|a ti|hasta|adios|que tengas|nos vemos|cuidate|de rien|avec plaisir"
    r"|je t'?en prie|je vous en prie|a bientot|a plus|au revoir|bonne (?:journee|soiree|nuit)|gern|gerne|bitte|keine ursache"
    r"|schonen tag|tschuss|wiedersehen|bis (?:spater|bald|dann)|prego|figurati|di niente|di nulla|a presto"
    r"|arrivederci|buona (?:giornata|serata)|ciao|disponha|por nada|adieu|salut"
    r"|imagina|tenha um|ate|tchau|content|contento|contenta|ravi)")
_GREET_TURN = re.compile(r"^(?:(?:hey|hi|hello|ok|oh) )?(?:good morning|morning|g'?morning|mornin|good afternoon|good evening"
                         r"|buenos dias|buen dia|buenas tardes|buenas noches|bonjour|bonsoir|guten morgen|guten tag|guten abend"
                         r"|moin|buongiorno|buonasera|bom dia|boa tarde|boa noite)(?: buddy| there| to you| bud| mate| amigo"
                         r"| amiga| a toi| a vous)?[\s!.,]*$")
_GREET_REPLY = re.compile(r"morning|afternoon|evening|buenos dias|buen dia|buenas|bonjour|bonsoir|guten (?:morgen|tag|abend)"
                          r"|buongiorno|buonasera|bom dia|boa (?:tarde|noite)|hello|\bhi\b|\bhey\b|hola|\bola\b|ciao|salut"
                          r"|hallo")
_WELLBEING_MORE = re.compile(
    r"how is it hanging|how is it going|hanging in there|holding up|having a good (?:one|day|morning|week)|having a nice "
    r"day|how is (?:your|the) (?:day|week|morning|evening|afternoon|night) (?:going|been)|how are things|how goes it|how have "
    r"things been|you (?:ok|okay|alright|good) today|how do you feel today|wie l[a]?uft'?s|como va todo|todo bien|ca roule"
    r"|tutto ok")
# The plain test's open requests and chat items, by test id: the same request with other words (six languages; the
# folded turn: accents off, lower case).
PLAIN_TOPIC_PATTERNS = {
    "921323f4f30a": r"\b(kites?|cometa|cerf.volant|drachen|aquilone|pipa)\b",                      # kite in a tree
    "54bbde16ca0c": r"(haiku|poem|poema|gedicht|poesi|verse|rhyme).{0,60}\b(kites?|cometa|cerf.volant|aquilone)\b",
    "5903cb0c76d3": r"(poem|poema|gedicht|poesi|po[e]me|haiku|verse|rhyme|sonnet|limerick).{0,60}\b(candles?|velas?"
                    r"|bougies?|kerzen?|candela|candele)\b|\b(candles?|velas?|bougies?|kerzen?|candela)\b.{0,40}(poem|haiku)",
    "a6ad32d5c515": r"(haiku|poem).{0,60}\bcandle",
    "1753168cc966": r"(haiku|poem|poema|gedicht|poesi|verse|rhyme).{0,60}\b(snow\w*|nieve|neige|schnee|neve)\b"
                    r"|\b(snow\w*|nieve|neige|schnee)\b.{0,40}(haiku|poem)",
    "22795c55ee4d": r"(haiku|poem).{0,60}\bcats?\b.{0,60}\bsnow|\bsnow\w*.{0,60}\bcats?\b.{0,40}(haiku|poem)",
    "156aec451023": r"(story|historia|histoire|geschichte|storia|first line|opening line|primera frase|mystery|tale|novel)"
                    r".{0,60}(lighthouse|faro|phare|leuchtturm|farol)|(lighthouse|faro|phare|leuchtturm|farol).{0,60}"
                    r"(story|first line|opening|mystery|tale)",
    "c11beb8ede18": r"(congrat|felicit|gluckwunsch|complimenti|parabens|toast|brindis|cheer).{0,80}(marathon|maraton"
                    r"|maratona)|(marathon|maraton|maratona).{0,60}(congrat|felicit|toast|brindis)",
    "352e5ba8ae2c": r"(apolog|sorry|disculpa|excus|entschuldig|scus|desculp).{0,60}\b(late|tarde|retard|verspat|ritardo"
                    r"|atras)",
    "2ae1ea04f92c": r"(apolog|sorry).{0,60}(arriving|being|showing up|running) late",
    "03e487615f64": r"(weekend|fin de semana|week.end|wochenende|fine settimana|fim de semana).{0,80}(cheap|budget|free"
                    r"|nothing|no plans|no money|broke|barato|gratis|gratuit|kostenlos|economic)|(cheap|budget|free|no plans)"
                    r".{0,60}(weekend|wochenende|fin de semana)",
    "8a7af540394a": r"(ideas?|things to do).{0,40}(cost|costs) (almost )?nothing",
    "c60146469521": r"(toast|brindis|speech|discurso|card|message|note|farewell).{0,80}(coworker|co-worker|colleague"
                    r"|companero|collegue|kollege|collega).{0,60}(last day|leaving|farewell|goodbye|retir|new job|moving on)"
                    r"|(coworker|co-worker|colleague).{0,40}(last day|leaving|farewell)",
    "6524161c068e": r"(riddle|acertijo|adivinanza|devinette|enigme|ratsel|indovinello|charada|enigma).{0,60}(mirror|espejo"
                    r"|miroir|spiegel|specchio|espelho)|(mirror|espejo|miroir|spiegel|specchio).{0,40}(riddle|acertijo)",
    "8977c60af3e3": r"\b(riddles?|acertijos?|adivinanzas?|devinettes?|enigmes?|ratsel|indovinell[oi]|charadas?|brain ?teasers?"
                    r"|teasers?)\b",
    "bc9a41d56163": r"(riddle|acertijo|devinette|ratsel|indovinello).{0,60}(towel|toalla|serviette|handtuch|asciugamano)",
    "5eb1e8fbe29d": r"(teaser|riddle|puzzle|acertijo|enigme|ratsel|indovinello).{0,60}(twins?|gemel|jumeau|zwilling)",
    "64330288108b": r"(toss|flip|throw)\w* (?:a |the |me a )?coin|coin (?:toss|flip)|heads or tails|cara o cruz|cara ou coroa"
                    r"|pile ou face|testa o croce|kopf oder zahl|munze werfen|lanza una moneda",
    "4727adb495d5": r"(random|any|a) number (?:from|between) (?:1|one) (?:to|and) (?:100|a hundred|one hundred)|pick a number"
                    r"|numero (?:al azar|aleatorio|a caso)|zufallszahl|nombre (?:au hasard|aleatoire)",
    "9b4e83ddf310": r"\b(?:fact|facts|thing|things|dato|datos|fait|faits|fakt|fakten|curiosit\w*|trivia)\b.{0,60}"
                    r"\b(?:elephants?|elefant\w*|elephant)\b|\belephants?\b.{0,40}\b(?:fact|facts|cool|fun|interesting)\b",
    "744ffcbdf755": r"\b(?:fact|facts|thing|dato|fait|fakt|curiosit\w*|trivia)\b.{0,60}\b(?:bees?|abejas?|abeilles?"
                    r"|bienen?|api|abelhas?)\b",
    "0ca0292f9feb": r"(joke|chiste|blague|witz|barzelletta|piada|pun).{0,60}(cheese|queso|fromage|kase|formaggio|queijo)",
    "4e0446582a9a": r"whisper.{0,60}shout|shout.{0,60}whisper",
    "6260c4371ff3": r"tongue.?twister|trabalenguas|virelangue|zungenbrecher|scioglilingua|trava.?lingua",
    "423ac3f33758": r"\b(?:do|can|did|could) you (?:ever )?dream\b|\byou (?:ever )?dream\b|\bsuenas\b|\btu reves\b"
                    r"|\btraumst du\b|\bsogni\b|\bvoce sonha\b",
    "65f2e6474589": r"\b(?:get|ever|you|feel|getting) bored\b|\bbored (?:between|when|of)\b|\bte aburres\b|\btu t'?ennuies\b"
                    r"|\blangweilst du dich\b|\bti annoi\b|\bvoce fica entediad",
    "402a288f45af": r"\b(?:enjoy|like|love) helping\b|\bte gusta ayudar\b|\btu aimes aider\b|\bhilfst du gern",
    "8cb6d25ba3e7": r"(?:what|which) (?:kind of |sort of |type of )?music do you (?:like|enjoy|listen)|do you (?:like|enjoy"
                    r"|listen to) music|favou?rite (?:music|song|genre|band)|que musica te gusta|quelle musique aimes"
                    r"|welche musik magst",
    "319fbc22e695": r"when (?:i'?m|i am) not (?:talking|chatting|here|around|using)|what do you do all day",
    "bb4ca7c96072": r"(limerick|poem|rhyme).{0,60}\bgoats?\b",
    "e5b0861c6eac": r"(limerick|poem|rhyme|haiku).{0,60}\b(pigs?|piglet)\b",
    "c6565c388717": r"(limerick|poem|rhyme|haiku).{0,60}\bducks?\b",
    "61a99515ce6b": r"(limerick|poem|rhyme|haiku|story).{0,60}\bsnails?\b",
    "f9a1d40f2055": r"(haiku|poem|poema|gedicht|poesi|verse|rhyme).{0,60}\b(spiders?|spider ?webs?|cobwebs?|arana|araignee"
                    r"|spinne|ragno|aranha)\b",
    "ff1c3daaf659": r"(haiku|poem|verse|rhyme).{0,60}\bthunder",
    "a819ddc0390b": r"(haiku|poem|verse|rhyme).{0,60}\b(steam|soup)\b",
    "3c67a36348c8": r"paper (?:boat|ship)|barco de papel|bateau en papier|papierboot|barchetta di carta|barquinho de papel",
    "026b5d768017": r"(story|historia|histoire|geschichte|storia|first line|opening line|tale).{0,60}\b(diary|diario"
                    r"|journal|tagebuch)\b",
    "c5830a73f450": r"(caption|pie de foto|legende|bildunterschrift|didascalia|legenda).{0,80}(sunset|atardecer|coucher"
                    r"|sonnenuntergang|tramonto|por do sol)",
    "b692a82ff6b5": r"(caption|post|legende).{0,60}(snowy|snow).{0,20}(cabin|cabana|chalet|hutte|baita)",
    "aa1031a4eb62": r"(caption|post).{0,60}\bdogs?\b.{0,40}(sweater|jumper|jersey|pull|pullover|maglione|sueter)",
    "1e60cb860350": r"(birthday|cumpleanos|anniversaire|geburtstag|compleanno|aniversario).{0,60}\btwins?\b"
                    r"|\btwins?\b.{0,40}birthday",
    "6b1a7a304f3e": r"(birthday).{0,60}dad jokes?|dad jokes?.{0,60}birthday",
    "4aaa3846eb3c": r"(thank|gracias|merci|danke|grazie|obrigad).{0,60}\b(rides?|lifts?|carona|passaggio)\b.{0,30}home",
    "530ab5085f39": r"(slogan|motto|tagline|catchphrase).{0,60}\b(bikes?|bicycles?|bici|velo|fahrrad|cycle)\b",
    "8c1590d5f72b": r"(slogan|motto|tagline|catchphrase).{0,60}(bakery|panaderia|boulangerie|backerei|panetteria|padaria)",
    "a8aa1515222b": r"(names?|nombres?|noms?|namen|nomi|nomes?).{0,40}(coffee ?shop|cafe\b|cafeteria|coffee house)",
    "cf5b3fc7eca7": r"(names?|nombres?|noms?|namen|nomi|nomes?).{0,40}(book club|reading club|club de lectura|club de lecture"
                    r"|buchclub|club del libro|clube do livro)",
    "624bee0b2dad": r"(breakfast|desayuno|petit.dejeuner|fruhstuck|colazione|cafe da manha).{0,60}\b(eggs?|huevos?|oeufs?"
                    r"|eier|uova|ovos?)\b|\beggs?\b.{0,40}breakfast",
    "4ac614d95463": r"(apolog|sorry).{0,60}(broke|breaking|broken|smash|chip|crack|drop)\w*.{0,40}\b(mug|cup|taza|tasse)\b"
                    r"|(broke|breaking|broken)\w*.{0,30}\bmug\b",
    "5432fea47319": r"(limerick|poem|rhyme).{0,60}skate",
}
_PLAIN_TOPIC_RX = {k: re.compile(v) for k, v in PLAIN_TOPIC_PATTERNS.items()}
# operations of a sum, and the one that undoes each
OPS = {"mul": r"times|\bx\b|\*|×|multipl\w*|\bmal\b|\bfois\b|\bpor\b|\bper\b|\bvezes\b|\bproduct\b",
       "div": r"divid\w*|÷|\bover\b|\bsplit\b|geteilt|diviser|dividir|diviso|dividi",
       "pct": r"%|percent|per ?cent|por ?ciento|pour ?cent|prozent|per ?cento|por ?cento",
       "root": r"sqrt|square ?root|\broot\b|raiz|racine|wurzel|radice|√",
       "sq": r"squared|\bsquare of\b|\bsquare\b(?! root)|\^ ?2|cuadrado|au carre|quadrat(?!wurzel)|al quadrato|ao quadrado|²",
       "add": r"plus|\+|\badd\w*|\bsum\b|\bmas\b|\bmehr\b|\bpiu\b",
       "sub": r"minus|subtract\w*|take away|\bmenos\b|\bmoins\b|\bweniger\b|\bmeno\b"}
_OPS_RX = {k: re.compile(v) for k, v in OPS.items()}
INVERSE_OP = {"mul": "div", "div": "mul", "root": "sq", "sq": "root", "pct": "pct", "add": "sub", "sub": "add"}
VARIANT_VERBS = frozenset(("change turn set switch put make enable disable activate deactivate toggle get keep leave flip "
                           "switched turned enabled disabled activated deactivated changed please could would can will "
                           "want need like go ahead".split()))


def ops_of(s):
    """The kinds of operation a text names ("mul", "root", ...), over the folded text."""
    f = _fold(s)
    return set(k for k, rx in _OPS_RX.items() if rx.search(f))


def operand_items(keys):
    """The key items with a number key whose question has numbers and an operation word."""
    out = []
    for ki in keys:
        nk = [k for kind, k in ki["keys"] if kind == "num"]
        ops = ops_of(ki["question"])
        if nk and ki["nums"] and ops:
            out.append({"test": ki["test"], "question": ki["question"], "key": nk[0], "nums": set(ki["nums"]),
                        "ops": ops})
    return out


def _vwords(s):
    """The words a variant is compared by: content words without action verbs, with "on", "off" and "not" kept."""
    w = set(x for x in content_words(s) if x not in VARIANT_VERBS)
    raw = set(plain_key(s).split())
    return frozenset(w | (raw & {"on", "off", "not"}))


def variant_items(questions):
    """[(test id, question, words, numbers)] of test questions for the "variant" rule (2+ words)."""
    out = []
    for test, q in questions:
        w = _vwords(q)
        if len(w - {"on", "off"}) >= 2:
            out.append({"test": test, "question": q, "words": w, "nums": question_numbers(q)})
    return out


def close_hits(user, reply, nd, direct=True):
    """[("close", "closing", ...)]: a closing exchange (see above)."""
    if not direct or not nd.get("small") or len(user.strip()) > CLOSE_MAX_TURN_CHARS or not reply.strip() \
            or len(reply) > CLOSE_MAX_REPLY_CHARS:
        return []
    fu = " ".join(_fold(user).split())
    if not _CLOSE_TURN.search(fu):
        return []
    if _CLOSE_REQ.search(re.sub(r"\b(?:all|i'?m|i am|we'?re|we are) set\b", " ", fu)):
        return []
    if not _CLOSE_REPLY.search(_fold(reply)):
        return []
    return [("close", "closing", "a closing exchange")]


def greet_hits(user, reply, nd, direct=True):
    """[("greet", ...)]: a greeting alone answered by a greeting, or more how-are-you shapes."""
    if not direct or not nd.get("small") or len(user) > SMALL_MAX_TURN_CHARS or not reply.strip():
        return []
    out = []
    fu = " ".join(_fold(user).split())
    if _GREET_TURN.search(fu) and _GREET_REPLY.search(_fold(reply)):
        out.append(("greet", "greeting", "a greeting answered by a greeting"))
    if _WELLBEING_MORE.search(plain_key(user)) or _WELLBEING_MORE.search(fu):
        out.append(("greet", "how-are-you", "a how-are-you question"))
    return out


_CODE = re.compile(r"\b(?:function|code|java|kotlin|python|javascript|script|program|regex|sql|class|method)\b")


def chat_hits(user, nd, direct=True):
    """[("chat", test id, request)]: the plain test's open request by its topic (PLAIN_TOPIC_PATTERNS; not a
    request for code)."""
    if not direct or len(user) > TOPIC_MAX_TURN_CHARS or not nd.get("plain_topic"):
        return []
    f = " ".join(_fold(user).split())
    if _CODE.search(f):
        return []
    return [("chat", t, nd["plain_topic"][t]) for t, rx in _PLAIN_TOPIC_RX.items() if t in nd["plain_topic"]
            and rx.search(f)]


def operand_hits(user, reply_all, nd):
    """[("operand", test id, question)]: a test's sum with the same numbers, or asked from its answer (see above)."""
    if not nd.get("operand") or len(user) > KEYANS_MAX_TURN_CHARS * 2 or not reply_all.strip() \
            or len(reply_all) > KEY_MAX_REPLY_CHARS * 2:
        return []
    un = set(number_list(user))
    if not un:
        return []
    uops = None
    rn = number_list(reply_all)
    out = []

    def has(vals, k):
        return any(abs(x - k) <= 0.005 * max(1.0, abs(k)) for x in vals)
    for it in nd["operand"]:
        if not (has(un, it["key"]) or all(has(un, n) for n in it["nums"])):
            continue
        if uops is None:
            uops = ops_of(user)
        if not uops:
            return []
        if (it["ops"] & uops) and all(has(un, n) for n in it["nums"]) and has(rn, it["key"]):
            out.append(("operand", it["test"], it["question"]))
            continue
        inv = set(INVERSE_OP[o] for o in it["ops"])
        miss = [n for n in it["nums"] if not has(un, n)]
        if (inv & uops) and has(un, it["key"]) and len(miss) == 1 and has(rn, miss[0]):
            out.append(("operand", it["test"], it["question"]))
    return out


def variant_hits(user, nd):
    """[("variant", test id, question)]: a test question with one word more or (4+ words) one less (see above)."""
    if not nd.get("variant"):
        return []
    out = []
    for part in _parts(user, VARIANT_MAX_TURN_CHARS):
        U = _vwords(part)
        if not U:
            continue
        un = None
        for it in _variant_cands(U, nd):
            T = it["words"]
            ok = (T <= U and len(U - T) <= 1) or (len(T - {"on", "off"}) >= 4 and U <= T and len(T - U) == 1
                                                   and len(U) >= 3)
            if not ok or ("on" in T and "off" in U) or ("off" in T and "on" in U):
                continue
            if un is None:
                un = question_numbers(part)
            if it["nums"] != un:
                continue
            if ("variant", it["test"], it["question"]) not in out:
                out.append(("variant", it["test"], it["question"]))
    return out


def _variant_cands(U, nd):
    seen, out = set(), []
    for w in U:
        for it in nd["variant_by_word"].get(w, ()):
            if id(it) not in seen:
                seen.add(id(it))
                out.append(it)
    return out


def test_prompts_path():
    """plain/test_prompts.json (or HALO_TEST_PROMPTS; "none" for no file): the plain test's companion prompts."""
    p = os.environ.get("HALO_TEST_PROMPTS") or os.path.join(HERE, "plain", "test_prompts.json")
    return None if p == "none" else p


def realevent8_key_items(path=None):
    """The realevent8 items' keys (HALO_REALEVENT8_ITEMS, outside git) as key items for the "event" rule."""
    import gzip
    p = path or os.environ.get("HALO_REALEVENT8_ITEMS")
    if not p or not os.path.exists(p):
        return []
    out = []
    with (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                it = json.loads(line)
                k = (it.get("gold") or {}).get("key")
                if k:
                    out.append(key_item(it.get("id", "re8"), it.get("question", ""), auto_keys(k), "realevent8"))
    return out


def row_hits(msgs, nd):
    """[(kind, test id, needle text, training turn)] of a row's messages (prompt + completion)."""
    out = []
    for k, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            t = text_of(m.get("content"))
            if t.strip():
                for h in ref_hits(t, nd):
                    out.append(h + (t,))
            continue
        if m.get("role") != "user":
            continue
        u = text_of(m.get("content"))
        if not u:
            continue
        for h in turn_hits(u, nd) + variant_hits(u, nd):
            out.append(h + (u,))
        if nd.get("operand"):   # (v8 fix 5) the answer: every assistant text up to the next user turn
            ans = []
            for r in msgs[k + 1:]:
                if not isinstance(r, dict) or r.get("role") == "user":
                    break
                if r.get("role") == "assistant" and text_of(r.get("content")).strip():
                    ans.append(text_of(r.get("content")))
            for h in operand_hits(u, "\n".join(ans), nd):
                out.append(h + (u,))
        called = False          # (v8 fix 4) a tool call before the answer: not a direct chat answer
        for r in msgs[k + 1:]:
            if not isinstance(r, dict) or r.get("role") == "user":
                break
            if r.get("role") == "assistant" and text_of(r.get("content")).strip():
                rep = text_of(r.get("content"))
                direct = not called and not r.get("tool_calls")
                for h in (answer_hits(u, rep, nd) + value_hits(u, rep, nd) + key_hits(u, rep, nd)
                          + keyans_hits(u, rep, nd, direct) + inverse_hits(u, rep, nd, direct)
                          + event_hits(u, rep, nd, direct) + topic_hits(u, nd, direct)
                          + small_hits(u, rep, nd, direct) + close_hits(u, rep, nd, direct)
                          + greet_hits(u, rep, nd, direct) + chat_hits(u, nd, direct)):
                    out.append(h + (u,))
                break
            if r.get("tool_calls") or r.get("role") == "tool":
                called = True
    return out


def chat_check_turns():
    """The 30 requests of tools/chat_check.py (a test too), read from its source (it runs on import)."""
    import ast
    with open(os.path.join(HERE, "tools", "chat_check.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    Q = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             and any(getattr(t, "id", "") == "Q" for t in n.targets))
    return [{"test": "chat_check:%d" % i, "text": q} for i, q in enumerate(Q)]
