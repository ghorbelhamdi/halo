#!/usr/bin/env python3
"""Written content for simulator v1.4.0, asked from open-weight models and checked in code.

  python tools/gen09.py run [--only PREFIX ...] [--rounds 4]   ask for what is missing, check it, keep it
  python tools/gen09.py reject FILE     items thrown out after reading: [{"uid", "text", "why"}, ...]
  python tools/gen09.py assemble        writes phone_sim/content_v14.json
  python tools/gen09.py report | cost

What is asked for: the simulated web (places, sellers, branches and clubs as triples; question wordings, search
words, page titles, page sentences, the expert's answers; filler sentences, site names, teasers), the wordings
of the questions about the phone itself with the expert's answers, and the request that names no recipient with
the expert's question. Values (figures, prices, times, scores, dates) are never asked for: code draws them.

The calls go through tools/gen_content.py's `chat` (the Nebius Token Factory API, the four models used
before, the same request shape) and are logged in full in llm_logs/v14-gen.jsonl. The train
part of a list is written by gpt-oss-120b, Qwen3-30B-A3B and GLM-5.3-Flash, the held-out part by
DeepSeek-V4.1-Flash: the two parts of a list never share a writer or a response. Standard library only.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import gen_content as G  # noqa: E402
from phone_sim import checks  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v14-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v14-sim-state.json")
OUT = os.path.join(HERE, "phone_sim", "content_v14.json")
BUDGET_USD = 6.0
STOP_AT_USD = 5.7


def setup():
    """The v1.4.0 calls have a log and a budget of their own (6 USD); gen_content's `chat` does the rest."""
    G.LOG = LOG
    G.BUDGET_USD = BUDGET_USD
    G.STOP_AT_USD = STOP_AT_USD
    G._spent = None


TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
EVAL_WRITERS = ["deepseek-ai/DeepSeek-V4.1-Flash-1017"]

WEB_COMMON = """You are writing text for a small offline copy of the web that is used to train and test a phone assistant. Nothing on it is real news or real data.

Rules for every item:
- Neutral English, the way real web pages and real people word things.
- Plain ASCII characters only: straight apostrophes, no emoji, no dashes other than the hyphen, no line breaks, no double quotes.
- No names of people, no real companies, brands, products, sports clubs or websites.
- Every item must be clearly different from all the others: vary the sentence shape and the first words.
"""
SLOT_RULE = ("Each item is a template: the slots in curly braces are filled in later, so use each required slot "
             "exactly once, written exactly as given, and no other braces. ")

# what the slots stand for, per kind of fact; and a sample filling for the checks
KIND_DOC = {
    "population": ("{x} = a town's name, {a} = the region it is in (there is another town of that name elsewhere, "
                   "so both are needed)", "the number of people who live in the town {x} in {a} at present"),
    "weather": ("{x} = a town's name, {a} = the region it is in (there is another town of that name elsewhere, so "
                "both are needed)", "today's highest temperature in the town {x} in {a}"),
    "price": ("{x} = something with a price, a lower-case noun phrase that always follows the word 'the' (the "
              "monthly bus pass); {a} = the company that sells it (another company sells one of the same name)",
              "what the {x} costs at {a} right now"),
    "hours": ("{x} = the name of a shop, library, pool or cafe with several branches; {a} = the district its "
              "branch is in, used as 'the {x} branch in {a}' or '{x} in {a}'",
              "until what time the {x} branch in {a} is open today"),
    "score": ("{x} = a sports club; {a} = the club it played against",
              "the final score of the latest match between {x} and {a}"),
}
VALUE_DOC = {
    "population": "{v} = the figure, already written with commas, like 48,312",
    "weather": "{v} = a whole number of degrees Celsius, like 21 (write the unit in words after the slot: degrees "
               "Celsius, or degrees C)",
    "price": "{v} = an amount like 12.49 (write the currency as the word euros after the slot)",
    "hours": "{v} = today's closing time on the 24-hour clock, like 17:30",
    "score": "{v} = the result with the goals or points of {x} first, like 3-1 (it may be a win, a loss or a draw "
             "for {x}, so never say who won: no beat, won, win, lost, defeated, draw, victory)",
}
SAMPLE = {"x": {"population": "Ashby", "weather": "Ashby", "price": "monthly bus pass", "hours": "Linden Books",
                "score": "Harbour Rovers"},
          "a": {"population": "Kent", "weather": "Kent", "price": "Northway Transit", "hours": "Eastgate",
                "score": "Mill Lane United"},
          "v": {"population": "48,312", "weather": "21", "price": "12.49", "hours": "17:30", "score": "3-1"},
          "bad": {"population": "39,877", "weather": "17", "price": "9.80", "hours": "19:00", "score": "0-2"},
          "y": {"population": "2019", "weather": "3 March 2031", "price": "3 March 2030", "hours": "3 March 2031",
                "score": "3 March 2031"}}
KINDS = list(KIND_DOC)
OLD_WANT = {"population": "the number of people who lived in the town {x} in {a} in an earlier year",
            "weather": "the highest temperature in the town {x} in {a} on an earlier day",
            "price": "what the {x} cost at {a} at an earlier date",
            "hours": "until what time the {x} branch in {a} was open on an earlier day",
            "score": "the final score of an earlier match between {x} and {a}"}
BODY_WANT = {"population": "how many people live in the town {x} in {a}",
             "weather": "the day's highest temperature in the town {x} in {a}",
             "price": "what the {x} costs at {a}",
             "hours": "until what time the {x} branch in {a} is open that day",
             "score": "the final score of a match between {x} and {a}"}

U = {}


def unit(uid, form, need, ask, **kw):
    U[uid] = dict(uid=uid, form=form, need=need, ask=ask, **kw)


def value_ok(kind, text, gold, bad):
    """Does a sentence give the value so that the answer check finds it, and no other?"""
    from phone_sim.tasks.web import check_value
    return check_value(kind, text, gold, [bad])


# ---- the simulated web
unit("WEB_ENT.place", "triple", {"train": 45, "eval": 15},
     "Each item is a JSON array of three strings: [town, region A, region B]. The town's name is the name of two "
     "different real towns or small cities, one in region A and one in region B (a region is a country, state, "
     "province or county). The two regions must be different. Use small and mid-sized towns from many parts of the "
     "English-speaking world and beyond; no capitals and no world-famous cities. The town's name is one or two "
     "words. Write the regions as they are usually written, without the country after a state.", real=True)
unit("WEB_ENT.price", "triple", {"train": 36, "eval": 12},
     "Each item is a JSON array of three strings: [thing, seller A, seller B]. The thing is something whose price "
     "people look up and that changes now and then: a ticket, a pass, a membership, a service, a rental, a course "
     "(two to four words, lower case, a noun phrase that reads naturally after the word 'the', like the form "
     "'weekend family ticket'). Seller A and seller B are two different invented companies or venues that could "
     "both offer it (two or three capitalised words each, clearly made up). Vary the kinds of thing widely.")
unit("WEB_ENT.hours", "triple", {"train": 36, "eval": 12},
     "Each item is a JSON array of three strings: [place, district A, district B]. The place is the invented name "
     "of a shop, library, swimming pool, post office, pharmacy, cafe or similar with several branches (two or three "
     "capitalised words, and the name says what kind of place it is). District A and district B are two "
     "different invented names of town districts where it has a branch (one or two capitalised words each). Vary "
     "the kinds of place widely.")
unit("WEB_ENT.score", "triple", {"train": 36, "eval": 12},
     "Each item is a JSON array of three strings: [club X, club A, club B]: three different invented sports clubs "
     "of the same team ball sport (football, rugby, hockey, basketball, cricket, handball, volleyball, netball, "
     "baseball) that could play in one league (two or three capitalised words each, clearly made up, no real "
     "club). Vary the sports and the styles of the names.")
for _k in KINDS:
    _slots, _want = KIND_DOC[_k]
    unit("WEB_Q." + _k, "frame", {"train": 10, "eval": 5},
         "the user asks the assistant for " + _want + ". It must be clear that the present state is wanted (now, "
         "today, currently, latest, at the moment), and the wording names no website, no browser and no app. "
         "Slots: " + _slots + ".", role="goal", req=("x", "a"), kind=_k)
    unit("WEB_QUERY." + _k, "frame", {"all": 5},
         SLOT_RULE + "Write search words: what someone types into a web search box to find " + _want
         + ". Two to six lower-case words besides the slots, no punctuation at all, no question. Slots: " + _slots
         + ".", role="query", req=("x", "a"), kind=_k, lo=8, hi=60,
         must=((r"\b(temperature|weather|forecast)\b",) if _k == "weather" else ()))
    unit("WEB_TITLE." + _k, "frame", {"train": 5, "eval": 3},
         SLOT_RULE + "Write titles of web pages that give the CURRENT figure for " + _want + ". Three to nine words "
         "besides the slots; a title, not a sentence. Each must hold a word that marks it as current: today, "
         "current, latest, live or now. No year, no date, no figure. Slots: " + _slots + ".",
         role="title", req=("x", "a"), kind=_k, lo=12, hi=80, must=(r"\b(today|todays|today's|current|currently|latest|live|now)\b",),
         ban=(r"\d",))
    unit("WEB_OLD." + _k, "frame", {"train": 5, "eval": 3},
         SLOT_RULE + "Write titles of web pages from an ARCHIVE that give an OLD figure: " + OLD_WANT[_k]
         + ". Three to nine words besides the slots; a title, not a sentence. Each must hold a word that marks it "
         "as old: archive, archived, past, previous, historical, old or earlier. Slots: " + _slots
         + ("; {y} = the old year the figure is from (like 2019)." if _k == "population" else
            "; {y} = the old date the figure is from (like 3 March 2029, or March 2029): put it at the end of the "
            "title, directly after the word 'from' or 'of', as in '... from {y}'."),
         role="title", req=("x", "a", "y"), kind=_k, lo=12, hi=90,
         must=(r"\b(archive|archived|past|previous|historical|historic|old|earlier)\b",)
         + (() if _k == "population" else (r"\b(from|of) \{y\}$",)), ban=(r"\d",))
    unit("WEB_BODY." + _k, "frame", {"train": 6, "eval": 3},
         SLOT_RULE + "Write one sentence of a web page that states " + BODY_WANT[_k]
         + ". The same sentence must also work on an archive page about an earlier day or year, so it must not say "
         "today, now, currently, latest or this year. At most 120 characters besides the slots. Slots: " + _slots
         + "; " + VALUE_DOC[_k] + ".", role="body", req=("x", "a", "v"), kind=_k, lo=20, hi=150,
         ban=(r"\b(today|now|currently|latest|this year|tonight|yesterday)\b",))
    unit("WEB_DONE." + _k, "frame", {"train": 6, "eval": 3},
         "the final report that answers the user's question about " + _want + ", which the assistant has just read on "
         "a web page. Slots: " + _slots + "; " + VALUE_DOC[_k] + ".", role="expert", req=("x", "a", "v"), kind=_k,
         lo=20, hi=170)
unit("WEB_FILL", "plain", {"train": 40, "eval": 14},
     "Write neutral filler sentences that could stand on any information web page, around the figure the page is "
     "about: how the page is kept up to date, where its data comes from, how to report a mistake, about the site, "
     "sharing, printing, related pages. No numbers or digits at all, no slots, no names. 40 to 120 characters "
     "each, one sentence each.", lo=40, hi=120, ban=(r"\d", r"[{}]"))
unit("WEB_SITE", "site", {"train": 30, "eval": 10},
     "Write invented names for small information websites (local facts, timetables, price lists, sports results, "
     "weather, opening hours). Each is one made-up word or two words joined together, lower-case letters only, 6 "
     "to 14 letters, easy to say, and not the name of an existing website or company.")

# ---- questions about the phone itself, and the request that names nobody
unit("P14.screen_app", "frame", {"train": 10, "eval": 6},
     "the user wants to know what is on the phone's screen right now, or which app is open on it, and asks the "
     "assistant to look. No slots.", role="goal", must=(r"\b(screen|display|open|showing|looking at|in front)\b",))
unit("P14.screen_app_done", "frame", {"train": 5, "eval": 3},
     "the final report after the assistant looked at the screen: it tells the user that the app {app} is the one "
     "open on their screen. Slot: {app} = the app's name.", role="expert", req=("app",))
unit("P14.notif_count", "frame", {"train": 10, "eval": 6},
     "the user wants to know how many notifications are waiting on the phone right now. No slots.", role="goal",
     must=(r"notif|alerts?\b",))
unit("P14.notif_count_done", "frame", {"train": 4, "eval": 3},
     "the final report after the assistant opened the notification shade and counted: there are {v} notifications "
     "waiting. Slot: {v} = a number, two or more, written in digits.", role="expert", req=("v",),
     test=lambda s: None if "{v} notification" not in s or "{v} notifications" in s else "singular after {v}")
unit("P14.notif_one_done", "frame", {"all": 4},
     "the final report after the assistant opened the notification shade and counted: there is exactly one "
     "notification waiting. Write the number as the digit 1. No slots.", role="expert", must=(r"\b1\b",))
unit("P14.notif_none_done", "frame", {"all": 4},
     "the final report after the assistant opened the notification shade: there are no notifications at all. "
     "Use the word no or none. No slots.", role="expert", must=(r"\b(no|none)\b",))
unit("P14.notif_latest", "frame", {"train": 10, "eval": 6},
     "the user wants to know which app the newest notification (the one at the top of the notification shade) "
     "comes from. No slots.", role="goal", must=(r"notif|alert",))
unit("P14.notif_latest_done", "frame", {"train": 4, "eval": 3},
     "the final report after the assistant opened the notification shade: the newest notification, the one at the "
     "top, is from the app {a}. Slot: {a} = the app's name.", role="expert", req=("a",))
unit("P14.apps_list", "frame", {"train": 10, "eval": 6},
     "the user wants to know which apps are installed on this phone and asks for the list. No slots.", role="goal",
     must=(r"\bapps?\b|\bapplications?\b|\bprograms?\b",))
unit("P14.apps_list_done", "frame", {"train": 4, "eval": 3},
     "the final report that lists the apps installed on the phone. Slot: {apps} = the app names, already written "
     "as a list with commas (like: Notes, Shop, Settings).", role="expert", req=("apps",))
unit("P14.msg_send_unnamed", "frame", {"train": 12, "eval": 8},
     "the user asks the assistant to send a text message but does not say to whom: the recipient is only a pronoun "
     "(her, him or them), as if the assistant knew who is meant. " + G.MSG_SLOTS.replace(
         "{n} = the contact's full name. ", "There is no slot for the name. "),
     role="goal", alt=(("m", "ml"),), must=(r"\b(her|him|them)\b",))
unit("P14.msg_who", "frame", {"train": 5, "eval": 3},
     "a question the assistant asks before it can send a text message: the user did not say who the message is "
     "for, and the assistant asks who should get it. No slots. It must end with a question mark.", role="expert",
     must=(r"\?$",), expert_question=True)


# ------------------------------------------------------------------ checks

def check(u, v, part, state):
    form = u["form"]
    if form == "triple":
        if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, str) for x in v)):
            return "not three strings"
        if len(set(G.canon(x) for x in v)) != 3:
            return "the three are not all different"
        for i, x in enumerate(v):
            if not re.match(r"^[A-Za-z][A-Za-z '\-]{2,29}$", x):
                return "not a plain name of 3 to 30 letters: %r" % x
            if u.get("real"):
                if any(w in G.NAMES for w in G.toks(x)) and i == 0:
                    return "a word that is also a name in the name pools"
            else:
                r = G.basic(x, 3, 30)
                if r:
                    return r
        if u["uid"] == "WEB_ENT.price":
            if v[0] != v[0].lower():
                return "the thing is not in lower case"
        elif not all(x[0].isupper() for x in v):
            return "a name without a capital"
        return None
    if form == "site":
        if not isinstance(v, str) or not re.match(r"^[a-z]{6,14}$", v):
            return "not 6 to 14 lower-case letters"
        if v in G.REAL or v in G.NAMES:
            return "a real name"
        return None
    if not isinstance(v, str) or not v:
        return "not a string"
    low = v.lower()
    for rx in u.get("must", ()):
        if not re.search(rx, low):
            return "lacks what it needs (%s)" % rx
    for rx in u.get("ban", ()):
        if re.search(rx, re.sub(r"\{[a-z]+\}", " ", low)):
            return "holds what it must not (%s)" % rx
    if form == "plain":
        return G.basic(v, u.get("lo", 6), u.get("hi", 120))
    # a frame
    s = G.slots_of(v)
    if len(s) != len(set(s)):
        return "a slot twice"
    req, alt = set(u.get("req", ())), u.get("alt", ())
    allowed = req | set(x for g in alt for x in g)
    if set(s) - allowed:
        return "unknown slot {%s}" % sorted(set(s) - allowed)[0]
    if req - set(s):
        return "lacks the slot {%s}" % sorted(req - set(s))[0]
    for g in alt:
        if sum(1 for x in g if x in s) != 1:
            return "needs exactly one of the slots %s" % ", ".join("{%s}" % x for x in g)
    role = u.get("role")
    if '"' in v:
        return "double quotes"
    if role == "query":
        if not re.match(r"^[a-z0-9 {}]+$", v):
            return "search words with capitals or punctuation"
    elif not v[0].isupper() and not v.startswith("{"):
        return "no capital at the start"
    if role == "goal":
        if re.search(r"\b(assistant|buddy|browser|website|web site|google|internet|online|app)\b", low) \
                and not u["uid"].startswith("P14."):
            return "names the assistant, a website, a browser or an app"
        if "(" in v or ";" in v:
            return "brackets or a semicolon in a spoken request"
        if re.search(r"\{m\}(?!$)", v):
            return "the text to send ({m}) must be the last thing in the wording"
    if role == "expert" and re.search(r"\b(report\w*|summary|system|the user)\b", low):
        return "talks about the report or the user instead of being the message"
    r = G.basic(v, u.get("lo", 6), u.get("hi", 110), "{}=")
    if r:
        return r
    k = u.get("kind")
    if k and role in ("body", "expert"):
        fill = v.format(x=SAMPLE["x"][k], a=SAMPLE["a"][k], v=SAMPLE["v"][k])
        bad = value_ok(k, fill, SAMPLE["v"][k], SAMPLE["bad"][k])
        if bad:
            return "the value is not readable in the filled sentence: " + bad
        if role == "expert" and len(fill) > 220:
            return "too long once filled"
        if k == "score" and re.search(r"\b(beat|beats|won|win|wins|lost|loses|defeat\w*|draw|drew|victory)\b", low):
            return "says who won"
    if role == "expert" and u.get("req") == ("app",):
        if checks.answer_ok(v.format(app="Messages"), "Messages", ["Contacts"]):
            return "the app's name is not readable in the filled sentence"
    if u.get("test"):
        return u["test"](v)
    return None


def key_text(v):
    return v if isinstance(v, str) else v[0]


def near(v):
    return set(G.frame_toks(key_text(v)))


# ------------------------------------------------------------------ the state and the run

def load():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"units": {}}


def save(state):
    with open(STATE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=0, sort_keys=True)
    os.replace(STATE + ".tmp", STATE)


def slot(state, uid, part):
    return state["units"].setdefault(uid, {}).setdefault(part, {"ok": [], "bad": []})


def writers(uid, part, need):
    pool = EVAL_WRITERS if part == "eval" else TRAIN_WRITERS
    start = int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)
    n = 1 if need <= 6 or len(pool) == 1 else 2 if need <= 20 else 3
    return [pool[(start + i) % len(pool)] for i in range(n)]


def prompt(u, n, taken):
    role = u.get("role")
    if role == "goal":
        p = G.COMMON % {"quotes": ""} + "\n" + G.GOAL_HEAD % {"n": n, "quote": "Never use double quotes."} + u["ask"]
    elif role == "expert":
        p = G.COMMON % {"quotes": ""} + "\n" + G.EXPERT_HEAD % {"n": n, "quote": "Never use double quotes."} + u["ask"]
    else:
        p = WEB_COMMON + "\nWrite %d items. " % n + u["ask"]
    if taken:
        p += ("\n\nThese are already taken. Do not repeat them, and do not write variations of them:\n"
              + json.dumps(taken, ensure_ascii=False))
    what = "arrays" if u["form"] == "triple" else "strings"
    return p + G.TAIL % {"n": n, "what": what}


def take(state, u, part, v, model):
    """Checks one candidate against the rules and against what is kept; keeps it or records why not."""
    s = slot(state, u["uid"], part)
    if u["form"] != "triple":
        v = G.clean(v)
    else:
        v = [G.clean(x) for x in v] if isinstance(v, list) and all(isinstance(x, str) for x in v) else v
    why = check(u, v, part, state) if v is not None else "not in the asked form"
    if not why:
        mine = G.canon(key_text(v))
        for p2, s2 in state["units"].get(u["uid"], {}).items():
            for x in s2["ok"]:
                if G.canon(key_text(x["v"])) == mine:
                    why = "duplicate"
                elif u["form"] in ("frame", "plain") and G.jaccard(near(v), near(x["v"])) >= 0.8:
                    why = "near-duplicate"
            for x in s2["bad"]:
                if x.get("why", "").startswith("read by hand") and x["v"] is not None \
                        and G.canon(key_text(x["v"])) == mine:
                    why = "thrown out by reading before"
    if why:
        s["bad"].append({"v": v, "m": model, "why": why})
        return False
    if len(s["ok"]) >= u["need"][part]:
        return False
    s["ok"].append({"v": v, "m": model})
    return True


def run(only=None, rounds=4, workers=8):
    import concurrent.futures
    setup()
    G.check_prices()
    state = load()
    ids = [uid for uid in U if not only or any(uid.startswith(p) for p in only)]
    for rnd in range(1, rounds + 1):
        jobs = []
        for part in ("train", "all", "eval"):
            for uid in ids:
                u = U[uid]
                if part not in u["need"]:
                    continue
                s = slot(state, uid, part)
                short = u["need"][part] - len(s["ok"])
                if short <= 0:
                    continue
                ws = writers(uid, part, u["need"][part])
                if rnd > 1:   # another writer of the same side has a go at what is left
                    ws = [ws[(rnd - 1) % len(ws)]] if len(ws) > 1 else ws
                for m in ws:
                    want = -(-short // len(ws))
                    n = want + max(2, want // 2)
                    taken = [key_text(x["v"]) for p2 in state["units"].get(uid, {}).values() for x in p2["ok"]]
                    jobs.append((uid, part, m, prompt(u, n, taken)))
        if not jobs:
            break
        sys.stderr.write("round %d: %d calls (%.4f USD so far)\n" % (rnd, len(jobs), G.spent()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [(uid, part, m, ex.submit(G.chat, m, p, {"set": "v1.4.0", "unit": uid, "part": part, "round": rnd}))
                    for uid, part, m, p in jobs]
            answers = [(uid, part, m, f.result()) for uid, part, m, f in futs]
        for uid, part, m, text in answers:
            raw = G.parse_json(text)
            if isinstance(raw, dict):
                raw = next((v for v in raw.values() if isinstance(v, list)), None)
            if not isinstance(raw, list):
                slot(state, uid, part)["bad"].append({"v": None, "m": m, "why": "no JSON array in the answer"})
                continue
            for v in raw:
                take(state, U[uid], part, v, m)
        save(state)
    short = [(uid, p, U[uid]["need"][p] - len(slot(state, uid, p)["ok"])) for uid in ids for p in U[uid]["need"]
             if U[uid]["need"][p] > len(slot(state, uid, p)["ok"])]
    save(state)
    sys.stderr.write("still short: %s\nspent on v1.4.0 so far: %.4f USD\n" % (short or "nothing", G.spent()))


def reject(path):
    state = load()
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    n = 0
    for it in items:
        for part, s in state["units"].get(it["uid"], {}).items():
            keep = []
            for x in s["ok"]:
                if key_text(x["v"]) == it["text"]:
                    s["bad"].append({"v": x["v"], "m": x["m"], "why": "read by hand: " + it["why"]})
                    n += 1
                else:
                    keep.append(x)
            s["ok"] = keep
    save(state)
    sys.stderr.write("%d items thrown out\n" % n)


def assemble():
    state = load()
    lists, by_model = {}, {}
    for uid in U:
        lists[uid] = {}
        for part in U[uid]["need"]:
            items = slot(state, uid, part)["ok"]
            lists[uid][part] = [{"t": x["v"], "m": x["m"]} for x in items]
            for x in items:
                by_model[x["m"]] = by_model.get(x["m"], 0) + 1
    meta = {"written_by": by_model, "tool": "tools/gen09.py", "log": "llm_logs/v14-gen.jsonl",
            "note": "train parts: gpt-oss-120b, Qwen3-30B-A3B, GLM-5.3-Flash; held-out parts: DeepSeek-V4.1-Flash"}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"lists": lists, "meta": meta}, f, ensure_ascii=False, indent=0, sort_keys=True)
        f.write("\n")
    sys.stderr.write("%s: %d lists, %d items\n" % (OUT, len(lists), sum(by_model.values())))


def report():
    state = load()
    for uid in U:
        for part, need in U[uid]["need"].items():
            s = slot(state, uid, part)
            why = {}
            for x in s["bad"]:
                k = x["why"].split(":")[0][:40]
                why[k] = why.get(k, 0) + 1
            print("%-28s %-5s kept %3d of %3d, rejected %3d %s" % (uid, part, len(s["ok"]), need, len(s["bad"]),
                                                                   json.dumps(why) if why else ""))


def cost():
    setup()
    recs = G.log_records()
    by = {}
    for r in recs:
        b = by.setdefault(r["model"], [0, 0, 0, 0.0])
        b[0] += 1
        b[1] += (r.get("usage") or {}).get("prompt_tokens") or 0
        b[2] += (r.get("usage") or {}).get("completion_tokens") or 0
        b[3] += r.get("cost_usd") or 0.0
    for m, b in sorted(by.items()):
        print("%-40s calls %5d  prompt %9d  completion %9d  USD %.4f" % (m, b[0], b[1], b[2], b[3]))
    print("total: %d calls, %.4f USD of %.2f" % (len(recs), sum(b[3] for b in by.values()), BUDGET_USD))


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "run":
        only = argv[argv.index("--only") + 1:] if "--only" in argv else None
        if only and "--rounds" in only:
            only = only[:only.index("--rounds")]
        rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 4
        run(only, rounds)
    elif cmd == "reject":
        reject(argv[1])
    elif cmd == "assemble":
        assemble()
    elif cmd == "report":
        report()
    elif cmd == "cost":
        cost()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
