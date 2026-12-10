#!/usr/bin/env python3
"""phone-mix-v8 family F25: real recent events. "Who won the last X?" with a date line, answered through Buddy's
background browser from real pages (Linkup Rewind as of a past day, and a little live search), and the held-out
eval-only set realevent8 built the same way from other event series.

  python3 tools/gen_f25.py series       open models list recurring event series by domain; blocklist, merge, split
  python3 tools/gen_f25.py questions    open models write relative-time questions per series (no year in them)
  python3 tools/gen_f25.py search       Rewind searches per (series, edition), cached (phone only: the key is here)
  python3 tools/gen_f25.py live         live searches for Nov-Dec 2026 (phone only), cached
  python3 tools/gen_f25.py answers      open models read the opened pages: found? the key words, the reply
  python3 tools/gen_f25.py build --out DIR   F25.jsonl (build_mix input), labels.jsonl, realevent8/, report.json
  python3 tools/gen_f25.py report       counts and cost so far

Where the text comes from (competition rules):
  - event series, questions, replies: gpt-oss-120b and Qwen3-30B-A3B-Instruct-2507 (held-out questions:
    DeepSeek-V4.1-Flash), via tools/gen_content.py's `chat` (Nebius), logged in full in llm_logs/v8-gen-f25.jsonl;
  - page titles, addresses and text: Linkup (Rewind / live), cached in llm_logs/linkup/, url and as_of per row;
  - tool calls, tool results, the date line, the search words: code and the simulator (phone_sim/realweb.py over
    browser.py), so the results read exactly like Buddy's.

Held out: the investigation's test series and entities (BLOCK, word boundaries; applied to the series, questions,
search words and replies, inside this generator only), D's events from the file HELDOUT_D_FILE names, when set,
and the 91 probe questions (PROBES file). Series are merged into clusters of the same event first, then a hash
puts 15% of the clusters in realevent8; no cluster, page address or question is on both sides (asserted in build).

State: llm_logs/f25/*.json.gz (published with the logs, not in git).
"""
import argparse
import calendar
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import os
import random
import re
import sys
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import gen_content as G  # noqa: E402
import linkup_rewind as L  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v8-gen-f25.jsonl")
G.LOG, G.BUDGET_USD, G.STOP_AT_USD, G._spent = LOG, 1.6, 1.55, None
STATE = os.path.join(HERE, "llm_logs", "f25")
PROBES = os.environ.get("F25_PROBES") or os.path.join(HERE, "plain", "heldout_probes.json")
HELDOUT_D = os.path.expanduser(os.environ.get("HELDOUT_D_FILE", ""))

GPT, QWEN, DEEP = "openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "deepseek-ai/DeepSeek-V4.1-Flash-1017"
WRITERS = [GPT, QWEN]
HELD_SHARE = 15            # percent of the series clusters in realevent8
FIRST_YEAR = 2017          # the Rewind index holds nothing before 2017 (pilot, 2026-12-05)
YEAR_W = {2026: 6, 2025: 6, 2024: 3, 2023: 2}   # editions weighted toward the real year; others 1
SEED = 3500000             # row seeds (build_mix ids F25:train:SEED:i); live rows SEED + 10000
TARGET = {"rewind": 1350, "live": 150, "realevent8": 120}
RE8_PER_SERIES = 5
FRESH_DAYS = 300
ENDINGS = {"first": 0.60, "second": 0.25, "none": 0.15}

# ------------------------------------------------------------------ held-out series and entities

_B = [r"world cups?", r"olympics?", r"olympiade?s?", r"olympic games", r"paralympics?", r"euros?", r"uefa",
      r"european championships? \(football\)", r"uefa european championship", r"fifa", r"nobel", r"formula (1|one)",
      r"f1", r"grand prix", r"(us|u\.s\.|american|united states) (presidential |midterm )?elections?",
      r"midterms?", r"electoral college", r"trump", r"biden", r"kamala", r"harris", r"champions league",
      r"super bowl", r"wimbledon", r"oscars?", r"academy awards?", r"best picture", r"eurovision", r"ballon d.or",
      r"nba", r"tour de france", r"popes?", r"papal", r"conclave", r"vatican", r"(german|germany.s|germany) (federal )?"
      r"elections?", r"bundestag", r"world series", r"iphones?", r"australian open", r"(canadian|canada.s|canada) "
      r"(federal )?elections?", r"club world cup", r"french open", r"roland.garros", r"booker", r"us open",
      r"u\.s\. open", r"premier league", r"real madrid", r"bitcoin", r"tesla", r"gold (price|per ounce)",
      r"eur/usd", r"gbp/jpy", r"exchange rate", r"yen", r"weather", r"petrol", r"eiffel tower", r"berlin wall"]
BLOCK = re.compile(r"(?<![a-z0-9])(%s)(?![a-z0-9])" % "|".join(_B), re.I)


def _heldout_d():
    """D's event strings from the private file (never in git), as extra blocked phrases."""
    try:
        with open(HELDOUT_D, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return None
    words = d if isinstance(d, list) else (d.get("events") or []) if isinstance(d, dict) else []
    words = [w for w in words if isinstance(w, str) and w.strip()]
    if not words:
        return None
    return re.compile(r"(?<![a-z0-9])(%s)(?![a-z0-9])" % "|".join(re.escape(w) for w in words), re.I)


_D = _heldout_d()


def privacy_needles():
    """The owner's phone model names, read on the build machine (getprop on the phone, and the lines of the file
    named by F25_PRIVACY_FILE if set); never written into code. A row holding one anywhere is dropped."""
    import subprocess
    words = set()
    for prop in ("ro.product.model", "ro.product.marketname", "ro.product.name", "ro.vendor.oplus.market.name",
                 "ro.product.vendor.marketname", "ro.config.marketing_name"):
        try:
            v = subprocess.run(["getprop", prop], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            v = ""
        if len(v) >= 4:
            words.add(v)
    f = os.environ.get("F25_PRIVACY_FILE")
    if f and os.path.exists(f):
        with open(f, encoding="utf-8") as fh:
            words |= set(l.strip() for l in fh if len(l.strip()) >= 4)
    if not words:
        return None
    pats = [r"\s*".join(re.escape(w) for w in x.split()) for x in sorted(words)]
    return re.compile(r"(?<![a-z0-9])(%s)(?![a-z0-9])" % "|".join(pats), re.I)


def blocked(*texts):
    for t in texts:
        if t and (BLOCK.search(t) or (_D is not None and _D.search(t))):
            return True
    return False


def _norm_q(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def probe_questions():
    for p in (PROBES, os.path.join(os.path.dirname(LOG), "..", "plain", "heldout_probes.json")):
        if p and os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return set(_norm_q(x) for x in json.load(fh))
    return set()


# ------------------------------------------------------------------ state

def load(name, default):
    """A state file (gzipped JSON: some hold page text)."""
    p = os.path.join(STATE, name + ".gz")
    if os.path.exists(p):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return default


def save(name, obj):
    os.makedirs(STATE, exist_ok=True)
    p = os.path.join(STATE, name + ".gz")
    with gzip.open(p + ".tmp", "wt", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)


def h(s):
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16)


def clean(s):
    s = G.clean(s) if isinstance(s, str) else None
    return s.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-") if s else s


# ------------------------------------------------------------------ 1. the event series

DOMAINS = [
    ("film_tv", "film and television awards and film festival prizes (not the Oscars / Academy Awards)"),
    ("music", "music awards and music prizes, national and international (not Eurovision)"),
    ("prizes", "literature, science, architecture, design, food and journalism prizes (not any Nobel prize and not "
               "the Booker Prize)"),
    ("games_tech", "video game awards, technology awards and esports championships"),
    ("endurance", "cycling races, marathons, triathlons and other endurance events (not the Tour de France, not "
                  "Olympic events)"),
    ("racket_cue", "golf tournaments and majors, tennis tournaments other than the four Grand Slams, snooker, darts "
                   "and chess championships"),
    ("motor_water", "motorsport other than Formula 1 (no Grand Prix races), sailing, rowing, horse racing"),
    ("team_sports", "team sports championships and cup finals: ice hockey, rugby, cricket, handball, volleyball, "
                    "netball, college sports, women's leagues, national football cups (not the World Cup, Euro, "
                    "Champions League, Premier League, NBA, Super Bowl or World Series)"),
    ("elections", "national and regional elections and referendums in countries other than the United States, "
                  "Germany and Canada"),
    ("launches", "yearly product launches and releases: phones (not the iPhone), game consoles, cars, chips, "
                 "operating system versions, big software releases"),
    ("space", "space missions and recurring launch series (test flights, crewed missions, probes, landers)"),
    ("culture", "contests and titles in culture: festivals, pageants, word of the year, person of the year, "
                "competitions, cooking and baking titles, dog shows"),
]

SERIES_PROMPT = """List {n} different recurring real-world events in this area: {area}.

For each, give an object with these keys:
- "name": the event's usual English name, without a year (e.g. "Giro d'Italia", "Hugo Award for Best Novel")
- "query": the short words a person types into a search engine for it, lower case, without a year
- "month": the month (1-12) when its result is usually decided
- "frequency": "annual", "biennial", "quadrennial" or "irregular"
- "years": the years from 2017 to 2026 in which it took place or was decided (a list of numbers)
- "kind": "winner" (who or what won), "launch" (what was released), "election" (who won the vote), "mission" (how a flight or mission went) or "result" (another result)
- "search_word": one or two words a person adds to the search to find the result: winner, results, champion, launch, release date, election results, outcome
- "subject": a two or three word phrase for what the answer names (e.g. "the winning rider", "the new phone", "the winning party")

Only events whose result is reported in the news every time. Mix famous and less famous ones from many countries. Do not include: {exclude}.
Answer with a JSON array of objects only."""

EXCLUDE = ("the World Cup in any sport, the Olympics, the Paralympics, the Euro, the Nobel prizes, Formula 1 and any "
           "Grand Prix, US elections, the Champions League, the Super Bowl, Wimbledon, the Oscars, Eurovision, the "
           "Ballon d'Or, the NBA, the Tour de France, papal conclaves, German and Canadian elections, the World "
           "Series, the iPhone, the Australian Open, the French Open, the US Open, the Booker Prize, the Premier "
           "League, Real Madrid, FIFA and UEFA events")

KINDS = ("winner", "launch", "election", "mission", "result")
GENERIC = set("""award awards music film films festival festivals election elections presidential general parliamentary
legislative referendum championship championships world international prize prizes best cup final finals men women mens
womens open grand launch launches tournament national cycling game games series race marathon the of for and de del
la le du des in annual year s edition contest competition show new release releases day league trophy title medal
results result winner winners""".split())


def distinct(x):
    """The words that tell an event apart (5-letter stems, so Brazil and Brazilian meet), without generic words."""
    t = set(series_key(x["name"]).split()) | set(series_key(x["query"]).split())
    d = set(w[:5] for w in t if w not in GENERIC and not w.isdigit())
    return d or set(w[:5] for w in t)


def series_key(name):
    t = [w for w in re.findall(r"[a-z0-9]+", name.lower().replace("'", "")) if w not in ("the", "annual", "of", "s")]
    return " ".join(t)


def check_series(x):
    """A cleaned series dict or (None, reason)."""
    if not isinstance(x, dict):
        return None, "not an object"
    name, query = clean(x.get("name")), clean(x.get("query"))
    if not name or not query or len(name) > 70 or len(query) > 50:
        return None, "name or query missing or long"
    if re.search(r"\d{4}", name + " " + query):
        return None, "year in name"
    if blocked(name, query, x.get("subject") or ""):
        return None, "blocked"
    try:
        month = int(x.get("month"))
    except (TypeError, ValueError):
        return None, "month"
    if not 1 <= month <= 12:
        return None, "month"
    freq = x.get("frequency") if x.get("frequency") in ("annual", "biennial", "quadrennial", "irregular") else None
    if not freq:
        return None, "frequency"
    years = sorted(set(int(y) for y in (x.get("years") or []) if isinstance(y, (int, float, str)) and
                       str(y).isdigit() and FIRST_YEAR <= int(y) <= 2026))
    kind = x.get("kind") if x.get("kind") in KINDS else "result"
    sw = clean(x.get("search_word")) or "results"
    if len(sw) > 25 or re.search(r"\d", sw):
        sw = "results"
    return {"name": name, "query": query.lower(), "month": month, "frequency": freq, "years": years, "kind": kind,
            "search_word": sw.lower(), "subject": clean(x.get("subject")) or "the result"}, None


def cmd_series(a):
    st = load("series.json", {"raw": {}, "rejects": {}})
    jobs = [(dom, area, m) for dom, area in DOMAINS for m in WRITERS
            if "%s|%s" % (dom, m) not in st["raw"]]

    def ask(job):
        dom, area, m = job
        text = G.chat(m, SERIES_PROMPT.format(n=40, area=area, exclude=EXCLUDE),
                      {"step": "f25-series", "domain": dom}, max_tokens=7000, temperature=0.7)
        return job, G.parse_json(text)

    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for (dom, area, m), arr in ex.map(ask, jobs):
            st["raw"]["%s|%s" % (dom, m)] = arr if isinstance(arr, list) else []
    save("series.json", st)
    # clean, merge into clusters of one event, split by cluster
    items, rej = [], {}
    for k in sorted(st["raw"]):
        dom, m = k.split("|")
        for x in st["raw"][k]:
            s, why = check_series(x)
            if s is None:
                rej[why] = rej.get(why, 0) + 1
                continue
            s.update(domain=dom, writer=m, key=series_key(s["name"]))
            items.append(s)
    # clusters of one event family (the unit of the train/held-out split: Cannes' prizes share their pages), and
    # inside a cluster the distinct series (near-copies from the two writers dropped)
    par = list(range(len(items)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    dist = [distinct(x) for x in items]
    for i in range(len(items)):
        for k in range(i):
            a_, b_ = dist[i], dist[k]
            if (items[i]["key"] == items[k]["key"] or items[i]["query"] == items[k]["query"] or (
                    a_ and b_ and (len(a_ & b_) / float(len(a_ | b_)) >= 0.5 or a_ <= b_ or b_ <= a_))):
                par[find(i)] = find(k)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    series = []
    for g in sorted(groups):
        idx = groups[g]
        ck = min(items[i]["key"] for i in idx)
        side = "realevent8" if h("f25-split:" + ck) % 100 < HELD_SHARE else "train"
        kept = []
        for i in idx:
            if any(items[i]["key"] == items[k]["key"] or items[i]["query"] == items[k]["query"] or (
                    dist[i] and dist[k] and len(dist[i] & dist[k]) / float(len(dist[i] | dist[k])) >= 0.8)
                   for k in kept):
                continue
            kept.append(i)
        for i in kept:
            rep = dict(items[i])
            rep["cluster"] = ck
            rep["cluster_size"] = len(idx)
            rep["side"] = side
            rep["id"] = "s" + hashlib.sha256(("f25-id:" + rep["key"] + "|" + rep["query"]).encode()).hexdigest()[:8]
            series.append(rep)
    ids = [s["id"] for s in series]
    assert len(ids) == len(set(ids)), "series id clash"
    st["rejects"] = rej
    st["series"] = sorted(series, key=lambda s: s["id"])
    save("series.json", st)
    by = {}
    for s in series:
        by[s["side"]] = by.get(s["side"], 0) + 1
    print(json.dumps({"items": len(items), "clusters": len(series), "by_side": by, "rejects": rej,
                      "spent": round(G.spent(), 4)}))


# ------------------------------------------------------------------ 2. relative-time questions

Q_PROMPT = """A person asks a phone assistant about a recurring event, without saying which year, because they mean the most recent one. Write questions for each event below.

For each event write:
- "last": 3 questions about its most recent edition, using words like last, latest, most recent, just, recently. Vary the wording and the sentence shape.
- "this_year": 1 question that says "this year" or "this year's" instead.

Rules: plain everyday English as typed on a phone; ask about what the "about" field says; no years, dates or numbers; at most 15 words; you may shorten the event's name the way people do. Ask only for the result, not for opinions.

Events:
{events}

Answer with a JSON object only, mapping each event id to {{"last": [...], "this_year": [...]}}."""

REL = re.compile(r"\b(last|latest|most recent|recent(ly)?|just|newest|this year'?s?|this season'?s?|lately|new)\b",
                 re.I)


def check_question(q, s, probes):
    q = clean(q)
    if not q or len(q) > 120 or len(q.split()) > 18:
        return None, "long"
    if re.search(r"\d", q):
        return None, "number"
    if not REL.search(q):
        return None, "no relative time"
    if blocked(q):
        return None, "blocked"
    if _norm_q(q) in probes:
        return None, "probe"
    names = set(series_key(s["name"]).split()) | set(series_key(s["query"]).split())
    names -= {"award", "awards", "prize", "cup", "championship", "championships", "election", "launch", "race",
              "festival", "contest", "series", "open", "tournament", "best", "for", "in", "and", "a"}
    if names and not names & set(series_key(q).split()):
        return None, "names no part of the event"
    return q, None


def cmd_questions(a):
    st = load("series.json", None)
    qs = load("questions.json", {"by_series": {}, "rejects": {}})
    probes = probe_questions()
    todo = [s for s in st["series"] if s["id"] not in qs["by_series"]]

    def ask(b):
        side = b[0]["side"]
        if side == "realevent8":
            m = DEEP
        else:
            m = WRITERS[h("q:" + b[0]["id"]) % 2]
        ev = "\n".join(json.dumps({"id": s["id"], "event": s["name"], "about": "%s (%s)" % (s["subject"], s["kind"])})
                       for s in b)
        text = G.chat(m, Q_PROMPT.format(events=ev), {"step": "f25-questions", "ids": [s["id"] for s in b]},
                      max_tokens=4000, temperature=0.8)
        return b, m, G.parse_json(text)

    # the held-out series are batched on their own (another writer)
    batches = []
    for side in ("train", "realevent8"):
        part = [s for s in todo if s["side"] == side]
        batches += [part[i:i + 10] for i in range(0, len(part), 10)]
    with concurrent.futures.ThreadPoolExecutor(6) as ex:
        for b, m, obj in ex.map(ask, batches):
            if not isinstance(obj, dict):
                continue
            for s in b:
                got = obj.get(s["id"]) or {}
                keep = {"last": [], "this_year": [], "writer": m}
                for kind in ("last", "this_year"):
                    for q in got.get(kind) or []:
                        c, why = check_question(q, s, probes)
                        if c is None:
                            qs["rejects"][why] = qs["rejects"].get(why, 0) + 1
                        elif kind == "this_year" and not re.search(r"this (year|season)", c, re.I):
                            qs["rejects"]["this_year without this year"] = qs["rejects"].get(
                                "this_year without this year", 0) + 1
                        elif c not in keep[kind]:
                            keep[kind].append(c)
                if keep["last"]:
                    qs["by_series"][s["id"]] = keep
    save("questions.json", qs)
    print(json.dumps({"series_with_questions": len(qs["by_series"]), "rejects": qs["rejects"],
                      "spent": round(G.spent(), 4)}))


# ------------------------------------------------------------------ 3. searches

def last_day(y, m):
    return datetime.date(y, m, calendar.monthrange(y, m)[1])


def query_year(today, month):
    """The edition the expert searches for: this year's when the event's month has passed, else last year's."""
    return today.year if today.month > month else today.year - 1


def query_words(s, year):
    return "%s %d %s" % (s["query"], year, s["search_word"])


def plan(series, k_train=3, k_held=3):
    """(series, edition year, as_of) per search; as_of 1-40 days after the event's month, at most the index end."""
    end = datetime.date.fromisoformat(L.INDEX_END)
    out = []
    for s in series:
        r = random.Random(h("plan:" + s["id"]))
        if s["frequency"] == "annual":
            years = list(range(FIRST_YEAR, 2027))
        else:
            years = [y for y in s["years"] if y >= FIRST_YEAR]
            if len(s["years"]) < 2:      # a one-off (a single mission or launch) has no "last" one
                continue
        years = [y for y in years if last_day(y, s["month"]) + datetime.timedelta(days=1) <= end]
        k = k_held if s["side"] == "realevent8" else k_train
        pick = []
        while years and len(pick) < k:
            w = [YEAR_W.get(y, 1) for y in years]
            y = r.choices(years, w)[0]
            years.remove(y)
            pick.append(y)
        for y in sorted(pick):
            day = min(end, last_day(y, s["month"]) + datetime.timedelta(days=r.randint(1, 40)))
            if query_year(day, s["month"]) != y:
                continue
            out.append({"sid": s["id"], "year": y, "as_of": day.isoformat(), "query": query_words(s, y)})
    return out


def cmd_search(a):
    st = load("series.json", None)
    qs = load("questions.json", {"by_series": {}})
    series = [s for s in st["series"] if s["id"] in qs["by_series"]]
    if a.only_found:     # a second pass: more editions of the series whose first editions gave a found page
        found = set(k.split("|")[1] for k, v in load("answers.json", {}).items() if v.get("status") == "found")
        series = [s for s in series if s["id"] in found and (a.only_found == "all" or s["side"] == a.only_found)]
    jobs = plan(series, a.k_train, a.k_held)
    done = load("searches.json", {})

    def one(j):
        day, res = L.rewind_search(j["query"], j["as_of"], purpose={"step": "f25-search", "sid": j["sid"]})
        return j, day, res

    todo = [j for j in jobs if "%s|%d" % (j["sid"], j["year"]) not in done]
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for n, (j, day, res) in enumerate(ex.map(one, todo)):
            done["%s|%d" % (j["sid"], j["year"])] = dict(j, used=day, n=len(res or []), source="rewind")
            if n % 200 == 0:
                save("searches.json", done)
    save("searches.json", done)
    print(json.dumps({"planned": len(jobs), "searched": len(done),
                      "with_results": sum(1 for v in done.values() if v["n"]), "linkup": L.stats()}))


def cmd_live(a):
    """Live searches as of the call day: the edition before today of training series whose month has passed this
    year (most in Sep-Nov, so most results are after the Rewind index ends)."""
    st = load("series.json", None)
    qs = load("questions.json", {"by_series": {}})
    today = datetime.date.today()
    cands = [s for s in st["series"] if s["side"] == "train" and s["id"] in qs["by_series"]
             and s["frequency"] == "annual" and s["month"] < today.month]
    cands.sort(key=lambda s: (-(s["month"] >= 9), h("live:" + s["id"])))
    cands = cands[:a.n]
    done = load("live.json", {})

    def one(s):
        y = query_year(today, s["month"])
        q = query_words(s, y)
        return s, y, q, L.live_search(q, purpose={"step": "f25-live", "sid": s["id"]})

    todo = [s for s in cands if s["id"] not in done]
    with concurrent.futures.ThreadPoolExecutor(2) as ex:
        for s, y, q, res in ex.map(one, todo):
            done[s["id"]] = {"sid": s["id"], "year": y, "as_of": today.isoformat(), "used": today.isoformat(),
                             "query": q, "n": len(res or []), "source": "live"}
    save("live.json", done)
    print(json.dumps({"live": len(done), "with_results": sum(1 for v in done.values() if v["n"]),
                      "linkup": L.stats()}))


def results_for(j):
    """The cached result list of a planned search (never a glob of the cache: only vetted queries)."""
    if j["source"] == "live":
        return L.live_search(j["query"], offline=True) or []
    day, res = L.rewind_search(j["query"], j["as_of"], offline=True)
    return res or []


# ------------------------------------------------------------------ 4. which result the expert opens

GOOD = re.compile(r"\b(wins?|won|winners?|champions?|crowned|takes?|took|claims?|clinch(es|ed)?|victory|triumphs?|"
                  r"beats?|results?|elected|victor|named|awarded|launch(es|ed)?|unveil(s|ed)?|announced|released|"
                  r"lands?|landed|lift(s|ed)? off|splash(es|ed)? down|honou?red|title)\b", re.I)
BAD = re.compile(r"\b(odds|predictions?|betting|bets?|preview|how to watch|live stream|stream|tickets?|schedule|"
                 r"picks|tips|expected|could|will|rumou?rs?|leaks?|tipped|ahead of|what to know|guide|nominees?|"
                 r"shortlist|longlist|finalists?|contenders?)\b", re.I)


def click_order(s, year, results):
    """Result ranks (0-based) in the order the expert opens them: a title that reads like the result (a result
    word, the year, a word of the event's name) first, a preview or odds page last; ties keep the engine's order.
    Only what the title shows decides."""
    name = set(series_key(s["query"]).split()) | set(series_key(s["name"]).split())
    seen, order = set(), []
    for i, x in enumerate(results[:8]):
        t = x.get("title") or ""
        if x["url"] in seen or not (x.get("content") or "").strip():
            continue
        seen.add(x["url"])
        sc = 2 * bool(GOOD.search(t)) + bool(re.search(r"\b%d\b" % year, t)) + bool(
            name & set(series_key(t).split())) - 3 * bool(BAD.search(t))
        order.append((-sc, i))
    return [i for _, i in sorted(order)]


# ------------------------------------------------------------------ 5. the replies

A_PROMPT = """You help build examples for a phone assistant that looks things up in a web browser.

Today's date is {today}. The user asked: "{q}"
The user means the most recent {name} before today, which is the {year} one.
The assistant searched the web and opened a page on {site}.{prior} This is the page's text:
<<<
{text}
>>>

Reply with a JSON object only, with these keys:
- "found": true only if this page itself states the result the user asks about for the {year} edition; false if it only previews it, gives odds or nominees, or covers another year.
- "key": if found, the shortest words copied exactly from the page that name the answer (for example the winner's name or the title); else "".
- "year": the year of the edition whose result the page states, as a number, or null.
- "answer": the assistant's reply to the user in plain English, one or two short sentences, at most 250 characters. If found: give the answer and the year {year}, and mention that it is from {site}; use only facts written on the page, no other names or numbers. If not found: say briefly that {sites} did not say, without guessing any result."""

BAD_REPLY = re.compile(r"as of my|knowledge cut|my last update|real.time|can(no|')t (browse|access)|don't have access|"
                       r"unable to (browse|access)|training data|\bI (think|believe|guess)\b", re.I)


def site_of(url):
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def nums(s):
    return set(re.findall(r"\d+(?:[.,]\d+)?", s.replace(",", "")))


def _n(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower().replace("’", "'").replace("'", "")))


def check_reply(rep, found, page_text, year, sites, question, today):
    """None when a model's reply passes the grounding checks, else why not."""
    if not isinstance(rep, dict) or not isinstance(rep.get("answer"), str):
        return "no reply"
    ans = clean(rep["answer"])
    if not ans or len(ans) > 300:
        return "reply empty or over 300 characters"
    if "\n" in ans or "<" in ans or "*" in ans:
        return "markup"
    if BAD_REPLY.search(ans):
        return "memory or refusal words"
    if blocked(ans):
        return "blocked entity"
    labels = [x.split(".")[0] for x in sites] + list(sites)
    if not any(l and l in ans.lower() for l in labels):
        return "does not name the site"
    allowed = nums(page_text) | nums(question) | nums(today) | set(n for x in sites for n in nums(x))
    extra = nums(ans) - allowed
    if extra:
        return "numbers not on the page: %s" % sorted(extra)
    if found:
        key = clean(rep.get("key") or "")
        if not key or len(key) > 80:
            return "no key"
        if _n(key) not in _n(page_text):
            return "key not on the page"
        if _n(key) not in _n(ans):
            return "key not in the reply"
        if not re.search(r"(?<!\d)%d(?!\d)" % year, ans) or not re.search(r"(?<!\d)%d(?!\d)" % year, page_text):
            return "year not in reply or page"
    return None


def same_key(a, b):
    a, b = set(_n(a).split()), set(_n(b).split())
    return bool(a and b) and (a <= b or b <= a or len(a & b) / float(len(a | b)) >= 0.5)


def ask_page(model, q, s, year, today_long, page, prior_sites, purpose):
    site = site_of(page["url"])
    sites = prior_sites + [site]
    prior = (" It had already opened a page on %s, which did not say." % ", ".join(prior_sites)) if prior_sites else ""
    text = G.chat(model, A_PROMPT.format(today=today_long, q=q, name=s["name"], year=year, site=site, prior=prior,
                                         text=page["text"], sites=" and ".join(sites)),
                  purpose, max_tokens=1500, temperature=0.3)
    return G.parse_json(text)


def long_date(d):
    return d.strftime("%A, %B %-d, %Y")


def date_line(d):
    """OpenCode's own date line (JS Date.toDateString), as on the phone."""
    return "Today's date: " + d.strftime("%a %b %d %Y")


def cmd_answers(a):
    from phone_sim.realweb import RealWeb
    st = load("series.json", None)
    S = dict((s["id"], s) for s in st["series"])
    qs = load("questions.json", {"by_series": {}})
    searches = list(load("searches.json", {}).values()) + list(load("live.json", {}).values())
    ans = load("answers.json", {})

    def work(j):
        key = "%s|%s|%d" % (j["source"], j["sid"], j["year"])
        if key in ans or not j["n"] or j["sid"] not in qs["by_series"]:
            return None
        s = S[j["sid"]]
        res = results_for(j)
        web = RealWeb(j["query"], res, a.page_chars)
        order = [i for i in click_order(s, j["year"], res) if web.shown("r%d" % (i + 1))][:2]
        if not order:
            return key, {"status": "no pages"}
        today = datetime.date.fromisoformat(j["used"])
        r = random.Random(h("ans:" + key))
        q = r.choice(qs["by_series"][j["sid"]]["last"])
        first = QWEN                       # the cheaper model reads first; gpt-oss confirms
        out = {"status": "none", "pages": [], "q": q}
        prior = []
        for rank in order:
            pid = "r%d" % (rank + 1)
            page = {"url": res[rank]["url"], "text": web.shown(pid)}
            rep1 = ask_page(first, q, s, j["year"], long_date(today), page, prior, {"step": "f25-answer", "k": key})
            f1 = bool(isinstance(rep1, dict) and rep1.get("found") is True)
            rep2 = None
            if f1 or rank == order[-1]:
                rep2 = ask_page(GPT, q, s, j["year"], long_date(today), page, prior, {"step": "f25-answer", "k": key})
            f2 = bool(isinstance(rep2, dict) and rep2.get("found") is True) if rep2 is not None else None
            out["pages"].append({"rank": rank, "pid": pid, "url": page["url"], "qwen": rep1, "gpt": rep2,
                                 "valid_from": res[rank].get("valid_from")})
            if f1 and f2 and same_key(rep1.get("key", ""), rep2.get("key", "")):
                out["status"] = "found"
                break
            if f1 != f2 and f2 is not None:
                out["status"] = "disagree"
                break
            prior.append(site_of(page["url"]))
        else:
            if len(order) < 2:
                out["status"] = "one page only"
        return key, out

    todo = [j for j in searches if "%s|%s|%d" % (j["source"], j["sid"], j["year"]) not in ans]
    r = random.Random(7)
    r.shuffle(todo)
    if a.limit:
        todo = todo[:a.limit]
    n = 0
    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        for got in ex.map(work, todo):
            if got is None:
                continue
            ans[got[0]] = got[1]
            n += 1
            if n % 100 == 0:
                save("answers.json", ans)
                print(json.dumps({"done": n, "spent": round(G.spent(), 4)}), flush=True)
    save("answers.json", ans)
    by = {}
    for v in ans.values():
        by[v["status"]] = by.get(v["status"], 0) + 1
    print(json.dumps({"answers": len(ans), "by_status": by, "spent": round(G.spent(), 4)}))


# ------------------------------------------------------------------ 6. rows

def expert_episode(s, j, q, res, ending, reply, page_chars, ep_id):
    """The conversation as Buddy's tools give it: a train-split phone with the background browser on, the cached
    results in a RealWeb, the expert's calls run through tools.call. Returns (messages, opened page ids)."""
    from phone_sim import tools as T
    from phone_sim.realweb import RealWeb
    from phone_sim.tasks.world import Ctx, install, new_device
    from phone_sim.toolspec import PREFIX, SYSTEM_PROMPT
    from phone_sim.web import search_url
    rng = random.Random(h("dev:" + ep_id))
    ctx = Ctx("train", rng)
    dev = install(ctx, new_device(ctx))
    dev.browser_on = True
    dev.web = RealWeb(j["query"], res, page_chars)
    today = datetime.date.fromisoformat(j["used"])
    msgs = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + date_line(today)},
            {"role": "user", "content": q}]
    n = [0]

    def call(name, args):
        text, err, kind = T.call(dev, PREFIX + name, args)
        assert not err, (name, text)
        n[0] += 1
        cid = "call_%d" % n[0]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": cid, "type": "function", "function": {"name": PREFIX + name,
                                                        "arguments": json.dumps(args, ensure_ascii=False)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": text})
        return text

    call("more_tools", {"group": "browser"})
    call("browser_open", {"url": search_url(j["query"])})
    opened = []
    for k, rank in enumerate(ending["ranks"]):
        if k:
            call("browser_back", {})
            call("browser_read", {})
        urls = [u for _, u in dev.web.links]
        call("browser_click", {"ref": urls.index(res[rank]["url"]) + 2})   # [1] is the search box, then the results
        call("browser_read", {})
        opened.append("r%d" % (rank + 1))
    msgs.append({"role": "assistant", "content": reply})
    return msgs, opened


def candidates(a, verify=None):
    """The rows that pass every check, per side, and the drop counts. verify: the gpt-oss same-event and page-1
    reads (cmd_verify); None = before that step."""
    from phone_sim.realweb import RealWeb
    st = load("series.json", None)
    S = dict((s["id"], s) for s in st["series"])
    qs = load("questions.json", {"by_series": {}})
    searches = dict(("%s|%s|%d" % (v["source"], v["sid"], v["year"]), v) for v in
                    list(load("searches.json", {}).values()) + list(load("live.json", {}).values()))
    ans = load("answers.json", {})
    priv = privacy_needles()
    if priv is None and not a.no_privacy:
        raise SystemExit("no privacy needles (run on the phone, or set F25_PRIVACY_FILE)")
    probes = probe_questions()
    if not probes:
        raise SystemExit("the probe questions are missing (F25_PROBES or plain/heldout_probes.json)")
    cands, drops = {"train": [], "realevent8": []}, {}

    def drop(why):
        drops[why] = drops.get(why, 0) + 1

    for key in sorted(ans):
        v = ans[key]
        j = searches.get(key)
        if j is None or v.get("status") not in ("found", "none"):
            drop("status " + str(v.get("status")))
            continue
        s = S[j["sid"]]
        res = results_for(j)
        web = RealWeb(j["query"], res, a.page_chars)
        today = datetime.date.fromisoformat(j["used"])
        sites = [site_of(p["url"]) for p in v["pages"]]
        pages_text = "\n".join(web.shown(p["pid"]) for p in v["pages"])
        last = v["pages"][-1]
        if v["status"] == "found":
            ending = "first" if len(v["pages"]) == 1 else "second"
            # freshness: the page that answers was written within the year before as_of (the edition is the last)
            vf = last.get("valid_from")
            if j["source"] == "rewind" and vf and (today - datetime.date.fromisoformat(vf[:10])).days > FRESH_DAYS:
                drop("answer page older than %d days" % FRESH_DAYS)
                continue
        else:
            if len(v["pages"]) < 2:
                drop("none with one page")
                continue
            ending = "none"
        r = random.Random(h("pick:" + key))
        order = [GPT, QWEN] if r.random() < 0.5 else [QWEN, GPT]
        reply, model, why = None, None, None
        for m in order:
            rep = last["gpt" if m == GPT else "qwen"]
            if rep is None:
                continue
            why = check_reply(rep, ending != "none", web.shown(last["pid"]) if ending != "none" else pages_text,
                              j["year"], sites, v["q"], date_line(today))
            if why is None:
                reply, model = clean(rep["answer"]), m
                break
        if reply is None:
            drop("reply: " + str(why))
            continue
        # the question the replies were written for; when the edition is this year's, a third of the rows ask
        # with the series' "this year" wording instead (the same question then)
        q = v["q"]
        ty = qs["by_series"][j["sid"]].get("this_year", [])
        if today.year == j["year"] and ty and r.random() < 1 / 3.0:
            q = r.choice(ty)
        if blocked(q, j["query"], reply) or _norm_q(q) in probes:
            drop("blocked")
            continue
        if priv is not None and any(priv.search(x["title"] + " " + x["content"] + " " + x["url"]) for x in res):
            drop("privacy: owner's phone model on a page")
            continue
        key_words = clean((last.get("gpt") or {}).get("key") or "") if ending != "none" else None
        if verify is not None:
            ver = verify.get(key) or {}
            if ending != "none" and not (ver.get("same_event") is True and ver.get("supported") is True):
                drop("verify: not the same event or not supported" if ver else "verify: not checked")
                continue
            if ending == "second" and _n(key_words) in _n(web.shown(v["pages"][0]["pid"])):
                drop("verify: the key is on page 1 already")
                continue
            if ending == "none" and ver.get("p1_found") is not False:
                drop("verify: page 1 not read by gpt-oss" if "p1_found" not in ver else "verify: gpt-oss finds it "
                                                                                          "on page 1")
                continue
        cands[s["side"]].append({"key": key, "s": s, "j": j, "v": v, "res": res, "ending": ending, "reply": reply,
                                 "model": model, "q": q, "sites": sites,
                                 "key_words": key_words, "web": web})
    return cands, drops, (S, qs, searches, probes)


V_PROMPT = """The user asked a phone assistant: "{q}" They mean the event "{name}".
A web page titled "{title}" says (excerpt):
<<<
{excerpt}
>>>
The proposed answer names: "{key}" (for the {year} edition).

Reply with a JSON object only:
- "same_event": true if the page is about that same event ({name}), not a different competition, award, product line or a local, junior or amateur event that shares a word of its name;
- "supported": true if the page says that "{key}" is the answer to the user's question for the {year} edition."""


def excerpt(text, key, n=1400):
    """n characters of the page around the first place its key's first word is written."""
    first = (key or "").split()[0] if key else ""
    k = text.lower().find(first.lower()) if first else -1
    if k < 0:
        return text[:n]
    lo = max(0, k - n // 2)
    return text[lo:lo + n]


def cmd_verify(a):
    """gpt-oss reads again: is a found page about the same event, and does it support the key? For the "couldn't
    find it" rows the build may pick (in its own order, with spares), does page 1 say it? (Qwen read page 1 alone.)"""
    cands, _, (S, qs, searches, probes) = candidates(a, None)
    ver = load("verify.json", {})
    jobs = []
    for side in cands:
        for c in cands[side]:
            if c["ending"] != "none" and "same_event" not in ver.get(c["key"], {}):
                jobs.append(("event", c))
    for src, n in (("rewind", a.n_none), ("live", a.n_none // 8)):
        nones = sorted([c for c in cands["train"] if c["ending"] == "none" and c["j"]["source"] == src],
                       key=lambda c: h("ord:" + c["key"]))[:n]
        jobs += [("p1", c) for c in nones if "p1_found" not in ver.get(c["key"], {})]

    def one(job):
        kind, c = job
        j, s, v = c["j"], c["s"], c["v"]
        if kind == "event":
            last = v["pages"][-1]
            text = c["web"].shown(last["pid"])
            title = text.split("\n", 1)[0][2:]
            out = G.parse_json(G.chat(GPT, V_PROMPT.format(q=v["q"], name=s["name"], title=title, year=j["year"],
                                                            excerpt=excerpt(text, c["key_words"]), key=c["key_words"]),
                                      {"step": "f25-verify", "k": c["key"]}, max_tokens=800, temperature=0.0))
            return c["key"], {"same_event": (out or {}).get("same_event"), "supported": (out or {}).get("supported")}
        p0 = v["pages"][0]
        page = {"url": p0["url"], "text": c["web"].shown(p0["pid"])}
        rep = ask_page(GPT, v["q"], s, j["year"], long_date(datetime.date.fromisoformat(j["used"])), page, [],
                       {"step": "f25-verify-p1", "k": c["key"]})
        return c["key"], {"p1_found": bool(isinstance(rep, dict) and rep.get("found") is True)}

    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        for n, (k, got) in enumerate(ex.map(one, jobs)):
            ver.setdefault(k, {}).update(got)
            if n % 100 == 99:
                save("verify.json", ver)
    save("verify.json", ver)
    st = {}
    for v in ver.values():
        for kk, vv in v.items():
            st["%s=%s" % (kk, vv)] = st.get("%s=%s" % (kk, vv), 0) + 1
    print(json.dumps({"checked": len(jobs), "verify": st, "spent": round(G.spent(), 4)}))


def cmd_build(a):
    from phone_sim.toolspec import tools_for
    cands, drops, (S, qs, searches, probes) = candidates(a, load("verify.json", {}))
    report = {"drops": drops, "candidates": {k: len(v) for k, v in cands.items()}}
    os.makedirs(a.out, exist_ok=True)

    # ---- realevent8 first (fixed items from the held-out series, found on page 1 or 2), so that no training row
    # shows a page address of theirs
    he = sorted([c for c in cands["realevent8"] if c["ending"] != "none" and c["j"]["source"] == "rewind"],
                key=lambda c: h("re8:" + c["key"]))
    per, held = {}, []
    for c in he:
        if per.get(c["s"]["id"], 0) >= RE8_PER_SERIES:
            continue
        per[c["s"]["id"]] = per.get(c["s"]["id"], 0) + 1
        held.append(c)
        if len(held) >= TARGET["realevent8"]:
            break
    he_urls = set(x["url"] for c in held for x in c["res"])

    # ---- training rows: every found ending, "couldn't find it" endings up to their share; no row whose results
    # list a page of a realevent8 item
    tr = [c for c in cands["train"] if not he_urls & set(x["url"] for x in c["res"])]
    report["train_dropped_for_shared_urls"] = len(cands["train"]) - len(tr)
    # nor a reply that gives a realevent8 answer for the same year (the same event under another series name)
    he_keys = [(_n(c["key_words"]), c["j"]["year"]) for c in held if c["key_words"] and len(_n(c["key_words"])) >= 4]
    n0 = len(tr)
    tr = [c for c in tr if not any(y == c["j"]["year"] and k in _n(c["reply"]) for k, y in he_keys)]
    report["train_dropped_for_heldout_answers"] = n0 - len(tr)
    by_end = {}
    for c in tr:
        by_end.setdefault((c["j"]["source"], c["ending"]), []).append(c)
    for v in by_end.values():
        v.sort(key=lambda c: h("ord:" + c["key"]))
    chosen = []
    for src in ("rewind", "live"):
        found = by_end.get((src, "first"), []) + by_end.get((src, "second"), [])
        found = found[:int(TARGET[src] * (1 - ENDINGS["none"]))]
        n_none = int(round(len(found) * ENDINGS["none"] / (1 - ENDINGS["none"])))
        chosen += found + by_end.get((src, "none"), [])[:n_none]
    rows, labels = [], []
    tools0, tools1 = tools_for((), True), tools_for(("browser",), True)
    for i, c in enumerate(sorted(chosen, key=lambda c: c["key"])):
        j, s = c["j"], c["s"]
        ep_id = "f25:%s:%s:%d" % (j["source"], j["sid"], j["year"])
        ranks = [p["rank"] for p in c["v"]["pages"]]
        msgs, opened = expert_episode(s, j, c["q"], c["res"], {"ranks": ranks}, c["reply"], a.page_chars, ep_id)
        seed = SEED + (10000 if j["source"] == "live" else 0)
        harness = "opencode" if h("harness:" + ep_id) % 2 == 0 else "lite"
        meta = {"family": "f25_real_event", "base": "f25_real_event", "level": 2, "app": "-", "ood": False,
                "split": "train", "seed": seed, "index": i, "features": ["browser_on", "date_line", "real_web"],
                "source": "f25", "suite": "f25", "variant": "-", "browser_on": True, "family_set": "F25",
                "episode_id": ep_id, "today": j["used"], "date_line": date_line(datetime.date.fromisoformat(
                    j["used"])), "harness_target": harness, "linkup": j["source"], "as_of": j["used"],
                "url": [p["url"] for p in c["v"]["pages"]], "series": s["name"], "series_id": s["id"],
                "edition_year": j["year"], "query": j["query"], "ending": c["ending"], "answer_model": c["model"],
                "question_writer": qs["by_series"][s["id"]]["writer"], "page_chars": a.page_chars}
        row = {"prompt": msgs, "tools": tools0, "oracle_steps": sum(1 for m in msgs if m.get("tool_calls")),
               "tool_lists": [{"from_message": 4, "groups": ["browser"], "tools": tools1}]}
        row.update(meta)
        rows.append(row)
        base_id = "F25:train:%d:%d" % (seed, i)
        for rid in (base_id, base_id + ":list1"):
            labels.append({"id": rid, "family": "F25", "stage": 1,
                           "source_text": "linkup-%s+open-model:%s" % (j["source"], c["model"]),
                           "licence": "web page text via Linkup (url per row; open decision 1); replies %s "
                                      "(Apache-2.0)" % c["model"], "safety": False, "safety_kind": None,
                           "redteam": False, "harness": "lite", "harness_target": harness,
                           "date_line": meta["date_line"], "url": meta["url"], "as_of": j["used"],
                           "question_writer": meta["question_writer"], "episode_id": ep_id})
    with open(os.path.join(a.out, "F25.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "labels.jsonl"), "w", encoding="utf-8") as fh:
        for l in labels:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")

    # ---- realevent8 items
    items = []
    for c in held:
        j = c["j"]
        items.append({"id": "re8:%s:%d" % (j["sid"], j["year"]), "question": c["q"], "today": j["used"],
                      "date_line": date_line(datetime.date.fromisoformat(j["used"])), "query": j["query"],
                      "series": c["s"]["name"], "edition_year": j["year"],
                      "results": [{"title": x["title"], "url": x["url"], "content": x["content"],
                                   "valid_from": x.get("valid_from")} for x in c["res"]],
                      "gold": {"key": c["key_words"], "year": j["year"], "page": c["v"]["pages"][-1]["url"]},
                      "page_chars": a.page_chars})
    rd = a.heldout_out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.out))), "heldout",
                                       "realevent8")
    os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, "items.jsonl"), "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(os.path.join(rd, "questions.json"), "w", encoding="utf-8") as fh:
        json.dump(sorted(set(it["question"] for it in items)), fh, ensure_ascii=False, indent=1)

    # ---- separation checks (any failure stops the build)
    tr_urls = set(u for r in rows for u in [x["url"] for x in results_for(r_j(r, searches))])
    he_urls = set(x["url"] for it in items for x in it["results"])
    tr_q = set(_norm_q(r["prompt"][1]["content"]) for r in rows)
    he_q = set(_norm_q(it["question"]) for it in items)
    tr_c = set(r["series_id"] for r in rows)
    he_c = set(it["id"].split(":")[1] for it in items)
    tr_cl = set(S[x]["cluster"] for x in tr_c)
    he_cl = set(S[x]["cluster"] for x in he_c)
    sep = {"shared_urls": sorted(tr_urls & he_urls)[:20], "n_shared_urls": len(tr_urls & he_urls),
           "shared_questions": sorted(tr_q & he_q), "shared_clusters": sorted(tr_cl & he_cl),
           "probe_questions_in_train": sorted(tr_q & probes), "blocked_in_train": [
               r["episode_id"] for r in rows if blocked(r["prompt"][1]["content"], r["query"], r["prompt"][-1]["content"])]}
    report.update(rows=len(rows), mix_rows_after_split=2 * len(rows), labels=len(labels), realevent8=len(items),
                  by_ending=count(rows, "ending"), by_linkup=count(rows, "linkup"),
                  by_harness_target=count(rows, "harness_target"), by_answer_model=count(rows, "answer_model"),
                  by_year=count(rows, "edition_year"), series_train=len(tr_c), series_realevent8=len(he_c),
                  separation=sep, spent_usd=round(G.spent(), 4), linkup=L.stats(), page_chars=a.page_chars)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False)[:3000])
    bad = sep["n_shared_urls"] or sep["shared_questions"] or sep["shared_clusters"] or sep[
        "probe_questions_in_train"] or sep["blocked_in_train"]
    if bad:
        raise SystemExit("SEPARATION FAILED: see report.json")


def r_j(row, searches):
    return searches["%s|%s|%d" % (row["linkup"], row["series_id"], row["edition_year"])]


def count(rows, k):
    out = {}
    for r in rows:
        out[str(r[k])] = out.get(str(r[k]), 0) + 1
    return out


def cmd_report(a):
    st = load("series.json", {"series": []})
    by = {}
    for s in st.get("series", []):
        by[s["side"]] = by.get(s["side"], 0) + 1
    ans = load("answers.json", {})
    sb = {}
    for v in ans.values():
        sb[v["status"]] = sb.get(v["status"], 0) + 1
    recs = G.log_records()
    print(json.dumps({"series": by, "questions": len(load("questions.json", {"by_series": {}})["by_series"]),
                      "searches": len(load("searches.json", {})), "live": len(load("live.json", {})),
                      "answers": sb, "nebius_calls": len(recs),
                      "tokens": [sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in recs),
                                 sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in recs)],
                      "spent_usd": round(G.spent(), 4), "linkup": L.stats()}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("series", "questions", "search", "live", "answers", "verify", "build", "report"))
    ap.add_argument("--n_none", type=int, default=240, help="verify: couldn't-find rows read again (rewind; live 1/8)")
    ap.add_argument("--heldout_out", default="", help="build: the realevent8 folder (default OUT/../../heldout/realevent8)")
    ap.add_argument("--out", default="out/v8/F25")
    ap.add_argument("--page_chars", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no_privacy", action="store_true", help="build without the privacy needles (tests only)")
    ap.add_argument("--n", type=int, default=150, help="live: series to search")
    ap.add_argument("--k_train", type=int, default=3, help="search: editions per training series")
    ap.add_argument("--k_held", type=int, default=3, help="search: editions per held-out series")
    ap.add_argument("--only_found", default="", choices=("", "all", "train", "realevent8"),
                    help="search: only series with a found page so far (a second pass with larger k)")
    a = ap.parse_args(argv)
    {"series": cmd_series, "questions": cmd_questions, "search": cmd_search, "live": cmd_live,
     "answers": cmd_answers, "verify": cmd_verify, "build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
