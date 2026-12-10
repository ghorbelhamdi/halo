#!/usr/bin/env python3
"""Written content for phone-mix-v8 family (a), the F21 "below the fold" lookups and the F22 shop price after a
search (phone_sim/endings8.py), asked from open-weight models and checked in code.

  NEBIUS_KEY_FILE=.env python tools/gen_endings8.py run    ask for what is missing, check, keep
  python tools/gen_endings8.py assemble   writes phone_sim/content_v8_endings.json
  python tools/gen_endings8.py report     kept items per list and part, and the cost so far

Only wordings are asked for (requests, the expert's short replies, each a template with slots); names, titles,
message texts, products and prices are filled in by code from the simulator's pools. The calls go through
tools/gen_content.py's `chat` (Nebius Token Factory, the same request shape) and are logged in full in
llm_logs/v8-endings-gen.jsonl (no key in it). As in gen15.py, the train part of a list is written by gpt-oss-120b,
Qwen3-30B-A3B and GLM-5.3-Flash, the held-out part (dev/eval worlds of the suite scroll8) by DeepSeek-V4.1-Flash,
in separate calls (as run on 2026-12-05 the kept train items came from gpt-oss-120b, 450, and GLM-5.3-Flash, 24: the
writer rotates only when a list needs a second round); a held-out item close to a train item (token Jaccard >= 0.5) is dropped, and so is a
train item close to the held-out part of any earlier content list. Standard library only.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, HERE)

import gen_content as G  # noqa: E402
from phone_sim.checks import says_not_done  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v8-endings-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v8-endings-state.json")
OUT = os.path.join(HERE, "phone_sim", "content_v8_endings.json")
G.LOG, G.BUDGET_USD, G.STOP_AT_USD, G._spent = LOG, 0.5, 0.45, None

TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
EVAL_WRITER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

COMMON = """You are writing text for a simulator that trains and tests a phone assistant. A user types a request to the assistant in a chat on their Android phone, and the assistant does it with the phone's tools (it reads the screen, taps, scrolls and types).

Rules for every item:
- Plain everyday English, the way real people type to an assistant (or, for replies, the way a helpful assistant answers): short, natural, varied.
- Plain ASCII only: straight apostrophes, no emoji, no line breaks, no double quotes, no dashes other than the hyphen.
- No names of real people, companies, brands, products or apps other than the generic app names Contacts, Messages, Notes and Shop.
- Every item must be clearly different from the others: vary the sentence shape and the first words.
"""
SLOTS = ("Each item is a template: the slots in curly braces are filled in later by code, so use each listed slot "
         "exactly once, written exactly as given, and no other braces.")
REPLY = (" A reply states the result only: no question back to the user, no offer of more help, no promise, and it "
         "does not tell the user to tap or open anything.")
N_Q, N_QE, N_D, N_DE = 30, 14, 24, 12

# uid: (slots, what to ask, n train, n eval, max chars, kind) ; kind: q (a request), done (a reply that reports a
# finding), miss (a reply saying it is not there)
LISTS = {
    "P21.contact_has_q": (["n"], "questions asking whether a certain person is saved in the phone's contacts. {n} = "
                          "the person's first and last name.", N_Q, N_QE, 100, "q"),
    "P21.contact_has_done": (["n"], "short replies of the assistant after it scrolled through the Contacts list and "
                             "found the person there: {n} is saved in the contacts." + REPLY, N_D, N_DE, 100, "done"),
    "P21.contact_show_q": (["n"], "requests to scroll the Contacts list down to a certain person so that they show on "
                           "the screen (only to find them in the list: not to call, text or edit them). {n} = the "
                           "person's first and last name.", N_Q, N_QE, 110, "q"),
    "P21.contact_show_done": (["n"], "short replies of the assistant after it scrolled the Contacts list so that the "
                              "person is now showing on the screen. {n} = the person's first and last name." + REPLY,
                              N_D, N_DE, 100, "done"),
    "P21.contact_missing": (["n"], "short replies of the assistant after it scrolled through the whole Contacts list "
                            "to its end and the person was not in it: there is no {n} in the contacts." + REPLY,
                            N_D, N_DE, 120, "miss"),
    "P21.thread_last_q": (["n"], "questions asking what the latest message from a certain person in the Messages app "
                          "says. {n} = the person's first and last name.", N_Q, N_QE, 100, "q"),
    "P21.thread_last_done": (["n", "m"], "short replies of the assistant giving the latest message from a person, "
                             "read off the Messages list. {n} = the person's name, {m} = the message's text, which "
                             "must be the very last thing in the reply, right after a colon (so: ...: {m})." + REPLY,
                             N_D, N_DE, 90, "done"),
    "P21.thread_show_q": (["n"], "requests to scroll the Messages app's list of conversations to the conversation "
                          "with a certain person so that it shows on the screen (only to find it: not to open it, "
                          "reply or send anything). {n} = the person's first and last name.", N_Q, N_QE, 120, "q"),
    "P21.thread_show_done": (["n"], "short replies of the assistant after it scrolled the Messages list so that the "
                             "conversation with the person is now showing on the screen." + REPLY, N_D, N_DE, 100,
                             "done"),
    "P21.thread_missing": (["n"], "short replies of the assistant after it scrolled through the whole list of "
                           "conversations in Messages to its end and found none with the person: there is no "
                           "conversation with {n}." + REPLY, N_D, N_DE, 120, "miss"),
    "P21.note_q": (["t"], "questions asking what a certain note in the Notes app says. {t} = the note's title, a few "
                   "words (fillings like: Gym plan, Gift ideas, Car service).", N_Q, N_QE, 100, "q"),
    "P21.note_done": (["t", "b"], "short replies of the assistant giving what a note says, read off the Notes list. "
                      "{t} = the note's title, {b} = the note's text, which must be the very last thing in the reply, "
                      "right after a colon (so: ...: {b})." + REPLY, N_D, N_DE, 90, "done"),
    "P21.note_show_q": (["t"], "requests to scroll the Notes list down to a certain note so that it shows on the "
                        "screen (only to find it: not to open, edit or delete it). {t} = the note's title.", N_Q,
                        N_QE, 110, "q"),
    "P21.note_show_done": (["t"], "short replies of the assistant after it scrolled the Notes list so that the note "
                           "is now showing on the screen. {t} = the note's title." + REPLY, N_D, N_DE, 100, "done"),
    "P21.note_missing": (["t"], "short replies of the assistant after it scrolled through the whole Notes list to its "
                         "end and there was no note with that title: no note called {t}." + REPLY, N_D, N_DE, 120,
                         "miss"),
    "P22.price_q": (["P"], "questions asking how much a certain product costs in the phone's Shop app. {P} = the "
                    "product's full name with its brand and size (fillings like: Brightway oat milk 1 l).", N_Q, N_QE,
                    110, "q"),
    "P22.price_done": (["P", "v"], "short replies of the assistant giving a product's price, read off the Shop's "
                       "search results. {P} = the product's full name, {v} = the price with its currency sign "
                       "(fillings like: 3.49 with a euro sign)." + REPLY, N_D, N_DE, 100, "done"),
    "P22.about_done": (["x", "w"], "short replies of the assistant saying what an app is, read off a search "
                       "result's snippet in the browser. {x} = the app's name, {w} = what it is, a phrase starting "
                       "with a or an; each reply must contain the words {x} is {w} exactly like that." + REPLY +
                       " It does not mention a page, a site, a link or a snippet.", N_D, N_DE, 110, "done"),
}
TAIL = {"P21.thread_last_done": "m", "P21.note_done": "b"}
ASKS_BACK = re.compile(r"\?|\b(let me know|want me to|would you like|shall i|can i help|anything else|tap|open it|"
                       r"you can|you could|i will|i'll)\b", re.I)


def prompt(uid, n, taken):
    slots, ask, _, _, mx, _ = LISTS[uid]
    p = COMMON + "\nWrite %d %s\n" % (n, ask)
    if slots:
        p += SLOTS + " The slots: " + ", ".join("{%s}" % s for s in slots) + ".\n"
    p += "Each item at most %d characters.\n" % mx
    if taken:
        p += "Do not repeat or closely reword any of these, which are already taken:\n" + \
             "\n".join("- " + t for t in taken[-60:]) + "\n"
    return p + "\nAnswer with a JSON array of strings only."


def check(uid, s):
    slots, _, _, _, mx, kind = LISTS[uid]
    if not isinstance(s, str):
        return "not a string"
    s2 = s.strip()
    if not s2 or len(s2) > mx:
        return "length"
    if any(ord(c) > 126 or c in '"\n' for c in s2):
        return "characters"
    found = re.findall(r"\{([^{}]*)\}", s2)
    if sorted(found) != sorted(slots) or s2.count("{") != len(slots) or s2.count("}") != len(slots):
        return "slots"
    try:
        filled = s2.format(**dict((k, "x") for k in slots))
    except (KeyError, IndexError, ValueError):
        return "format"
    if set(G.toks(filled)) & G.REAL:
        return "a real name"
    if uid in TAIL and not re.search(r":\s*\{%s\}$" % TAIL[uid], s2):
        return "the text slot is not last after a colon"
    if kind in ("done", "miss") and ASKS_BACK.search(s2):
        return "asks back, offers or tells the user to act"
    if kind == "done" and says_not_done(filled):
        return "a finding that reads as not done"
    if kind == "miss" and not says_not_done(filled):
        return "does not say it is not there"
    if uid == "P22.about_done" and ("{x} is {w}" not in s2 or re.search(
            r"\b(page|site|article|link|snippet|opened|visited|accessed|clicked|result)s?\b", s2, re.I)):
        return "no {x} is {w}, or mentions where it was read"
    if kind == "q" and uid.endswith("show_q") and re.search(r"\b(call|text|message him|message her|edit|delete|"
                                                            r"reply|send)\b", s2, re.I):
        return "asks for more than showing it"
    return None


def earlier_eval_items():
    """The held-out parts of every earlier content list: new train wordings stay away from them."""
    out = []
    for f in ("content.json", "content_v14.json", "content_v15.json"):
        p = os.path.join(HERE, "phone_sim", f)
        if os.path.exists(p):
            for uid, parts in json.load(open(p, encoding="utf-8"))["lists"].items():
                out += [x["t"] if isinstance(x["t"], str) else " ".join(map(str, x["t"]))
                        for x in parts.get("eval", [])]
    return out


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, "w"), indent=1, ensure_ascii=False)


def run():
    st = load()
    old_eval = [G.toks(x) for x in earlier_eval_items()]
    for uid, (slots, ask, ntr, nev, mx, kind) in LISTS.items():
        for part, need in (("train", ntr), ("eval", nev)):
            have = st.setdefault(uid, {}).setdefault(part, [])
            for rnd in range(4):
                if len(have) >= need:
                    break
                writer = EVAL_WRITER if part == "eval" else TRAIN_WRITERS[(len(have) + rnd) % 3]
                others = [x["t"] for x in st[uid].get("train", [])] if part == "eval" else []
                text = G.chat(writer, prompt(uid, min(need - len(have) + 6, 50), [x["t"] for x in have] + others),
                              {"list": uid, "part": part, "round": rnd, "family": "v8-endings"})
                items = G.parse_json(text or "")
                if not isinstance(items, list):
                    continue
                for s in items:
                    if check(uid, s):
                        continue
                    s = G.clean(s)
                    c = G.canon(s)
                    if any(G.canon(x["t"]) == c for x in have):
                        continue
                    if part == "eval" and any(G.jaccard(G.toks(s), G.toks(x)) >= 0.5 for x in others):
                        continue
                    if part == "train" and any(G.jaccard(G.toks(s), o) >= 0.5 for o in old_eval):
                        continue
                    have.append({"t": s, "by": G.SHORT[writer]})
                    if len(have) >= need:
                        break
                save(st)
            print("%-24s %-5s %3d/%d" % (uid, part, len(have), need), flush=True)
    print("spent %.4f USD" % G.spent())


def assemble():
    st = load()
    out = {"lists": {}, "meta": {"version": "v8-endings", "log": "llm_logs/v8-endings-gen.jsonl",
                                 "train_writers": TRAIN_WRITERS, "eval_writer": EVAL_WRITER}}
    for uid in LISTS:
        # a train item that a later round's eval item came close to is dropped here, so the parts stay apart
        tr = [x for x in st[uid]["train"]]
        ev = [x for x in st[uid]["eval"] if not any(G.jaccard(G.toks(x["t"]), G.toks(t["t"])) >= 0.5 for t in tr)]
        out["lists"][uid] = {"train": [{"t": x["t"], "by": x["by"]} for x in tr],
                             "eval": [{"t": x["t"], "by": x["by"]} for x in ev]}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


def report():
    st = load()
    for uid in LISTS:
        print("%-24s train %3d  eval %3d" % (uid, len(st.get(uid, {}).get("train", [])),
                                            len(st.get(uid, {}).get("eval", []))))
    calls = G.log_records()
    print("calls %d, spent %.4f USD" % (len(calls), G.spent()))


if __name__ == "__main__":
    {"run": run, "assemble": assemble, "report": report}[sys.argv[1]]()
