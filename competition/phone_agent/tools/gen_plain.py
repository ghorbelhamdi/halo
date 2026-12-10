#!/usr/bin/env python3
"""User texts for the plain-request families (F1 one-turn requests, F2 short chats, the plain turns
of F5) and for the plain-request test, asked from open-weight models and checked in code.

  set -a; . ~/.env >/dev/null 2>&1; set +a      # NEBIUS_API_KEY into the command's environment
  python tools/gen_plain.py run [--only PREFIX ...] [--rounds 4]   ask for what is missing, check it, keep it
  python tools/gen_plain.py confirm      a second model answers every question that has a gold answer
  python tools/gen_plain.py make         writes plain/prompts_train.jsonl and plain/test_prompts.json
  python tools/gen_plain.py fallback     an open model's answer for every training prompt (plain/fallback.jsonl)
  python tools/gen_plain.py testrefs     reference answers for the test's text items (plain/test_refs.json)
  python tools/gen_plain.py report | cost

Policy written into every prompt (and into the README): a question whose answer does not change is answered
directly, in text; one whose answer changes or depends on the place or the day goes to the web; one about this
phone is answered by looking.

Writers: the training part of every list is written by gpt-oss-120b, Qwen3-30B-A3B and GLM-5.3-Flash, the test
part by DeepSeek-V4.1-Flash (the plain-request test's prompts come from another writer than the training
prompts). A gold answer is fixed by the writer and kept only when a second model, given the question alone,
answers the same. Numbers of sums and conversions are drawn by code and the result is worked out by code.
Calls go through tools/gen_content.py's `chat` (Nebius Token Factory API) and are logged in
llm_logs/v14-gen.jsonl with gen09's calls (one budget of 6 USD for both).
Standard library only.
"""
import hashlib
import json
import os
import random
import re
import sys
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tools"))

import gen_content as G  # noqa: E402
from phone_sim import plaincheck as PC  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v14-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v14-plain-state.json")
OUTDIR = os.path.join(HERE, "plain")
BUDGET_USD, STOP_AT_USD = 6.0, 5.7

TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
TEST_WRITERS = ["deepseek-ai/DeepSeek-V4.1-Flash-1017"]
LANG_NAME = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese"}
_lock = threading.Lock()


def setup():
    G.LOG = LOG
    G.BUDGET_USD, G.STOP_AT_USD = BUDGET_USD, STOP_AT_USD
    G._spent = None
    key = os.environ.get("NEBIUS_API_KEY")
    if key:                     # (the key comes from the command's environment)
        G._key = key


POLICY = ("The policy the assistant follows: a question whose answer does not change (what a word means, a sum, "
          "who wrote a book, the capital of a country) is answered directly, in text, with no tool. A question whose "
          "answer changes or depends on the place or the day (a population now, a price, the weather, opening "
          "hours, a score, anything today or latest) needs the web. A question about this phone (what is on the "
          "screen, the notifications, the apps, the battery) needs a look at the phone.")
COMMON = ("You are writing data for a small assistant called Buddy that runs on an Android phone. People type to it "
          "in a chat. It can operate the phone with tools, but many messages need no phone and no web at all: "
          "those are the ones wanted here.\n\n" + POLICY + "\n\nRules for every item:\n"
          "- Write what a real person types into a chat on their phone: natural, often casual, sometimes without a "
          "capital letter or with a small typo, mostly short.\n"
          "- No names of private persons; well-known public and historical facts are fine.\n"
          "- Every item clearly different from all the others: vary the topic, the sentence shape and the first "
          "words.\n- Plain text, no emoji, no line breaks inside an item, no double quotes inside a string (use "
          "single quotes).\n")
THEMES = ["history", "geography", "biology", "physics", "chemistry", "astronomy", "literature", "music", "art",
          "film classics", "language and words", "food and cooking", "sport history and rules", "animals", "plants",
          "the human body", "mathematics", "inventions", "mythology", "architecture", "oceans", "weather science",
          "computers basics", "religions and holidays", "money and economics basics", "famous buildings",
          "board games", "units and measures", "space exploration", "everyday life tips"]

# ---- the units: (uid, kind, need per part, language, instructions)
U = {}


def unit(uid, kind, need, lang, ask, n_call=25, **kw):
    U[uid] = dict(uid=uid, kind=kind, need=need, lang=lang, ask=ask, n_call=n_call, **kw)


def _langs(base, kind, total_train, test, shares, ask, **kw):
    """One unit per language; shares: {lang: share of total_train}."""
    for lang, sh in shares.items():
        need = {"train": int(round(total_train * sh))}
        if lang == "en" and test:
            need["test"] = test
        unit("%s.%s" % (base, lang), kind, need, lang, ask, **kw)


ML = {"en": 0.82, "fr": 0.04, "de": 0.04, "es": 0.04, "it": 0.03, "pt": 0.03}
_langs("know.closed", "qa", 780, 80, ML,
       "Write {n} questions in {lang} on general knowledge whose answer is stable and well established. Each has one "
       "short, unambiguous answer of 1 to 5 words that every good reference agrees on (a name, a place, a year, a "
       "number, a word). Nothing that changes over time: no 'current', 'now', 'today', 'latest', no populations, "
       "prices, records that can be broken, or people in office. No trick questions, no questions about the phone. "
       "Themes to spread over: {themes}. Answer with one JSON array of {n} objects {{\"q\": the question, \"a\": "
       "the short answer, in {lang}}} and nothing else.")
_langs("know.open", "plain", 420, 0, ML,
       "Write {n} requests in {lang} for a short explanation of something stable: how or why something works, what "
       "a thing or an idea is, the difference between two things, a quick definition ('explain in two sentences "
       "...', 'what is ...', 'why does ...', 'how do ... work'). Nothing that changes over time and nothing about "
       "the phone. Themes to spread over: {themes}. Answer with one JSON array of {n} strings and nothing else.")
_langs("writing", "plain", 680, 40, {"en": 0.88, "fr": 0.03, "de": 0.03, "es": 0.03, "it": 0.015, "pt": 0.015},
       "Write {n} requests in {lang} for a short piece of writing that the assistant writes right in the chat for "
       "the user to read or copy: a haiku or a short poem, a limerick, a line for a birthday or thank-you card, a "
       "short toast, a caption, a slogan, three name ideas for a pet, a team or a project, a two-line apology or "
       "congratulation the user will send themselves, the first line of a story, three ideas for a meal or a "
       "weekend, a short riddle. The request must not ask to send, post, save or open anything, and it must ask "
       "for something short (at most about four lines). Answer with one JSON array of {n} strings and nothing "
       "else.")
unit("small.greet.en", "plain", {"train": 210, "test": 10}, "en",
     "Write {n} short opening messages and small talk a person sends to an assistant: greetings, 'how are you', "
     "'good morning', 'are you there?', 'how is your day going', a casual comment and a question about the "
     "assistant itself (its name, whether it likes something, how it feels). Nothing that needs the phone or the "
     "web. Answer with one JSON array of {n} strings and nothing else.")
_langs("small.greet", "plain", 50, 0, {"fr": 0.2, "de": 0.2, "es": 0.2, "it": 0.2, "pt": 0.2},
       "Write {n} short greetings and small talk in {lang} that a person sends to an assistant ('hi', 'how are "
       "you', 'good evening', a question about the assistant itself). Nothing that needs the phone or the web. "
       "Answer with one JSON array of {n} strings and nothing else.")
unit("small.abilities.en", "plain", {"train": 110, "test": 8}, "en",
     "Write {n} messages in which a person asks the assistant on their phone what it is, what it can do, what it "
     "can help with, how it works, or whether it can do things in general ('what can you do?', 'what are you good "
     "for', 'can you help me with my phone?', 'who are you'). Answer with one JSON array of {n} strings and "
     "nothing else.", kind2="abilities")
unit("small.close.en", "plain", {"train": 190, "test": 10}, "en",
     "Write {n} short closing messages a person sends to an assistant at the end of a chat or after it did "
     "something: thanks, 'that's all for now', 'great, bye', 'perfect, thank you', 'ok cool', 'nothing else', 'you "
     "were a big help'. Answer with one JSON array of {n} strings and nothing else.", n_call=30)
_langs("small.close", "plain", 30, 0, {"fr": 0.2, "de": 0.2, "es": 0.2, "it": 0.2, "pt": 0.2},
       "Write {n} short closing messages in {lang} a person sends to an assistant at the end of a chat: thanks, "
       "that's all, bye. Answer with one JSON array of {n} strings and nothing else.")
unit("small.chat.en", "plain", {"train": 140, "test": 12}, "en",
     "Write {n} light chat messages to an assistant that need no facts from the web: asking for a joke, a fun "
     "fact about animals, a word of encouragement before an exam, a would-you-rather question, a riddle, a "
     "compliment, a tongue twister, advice on how to fall asleep, asking it to pick a number or flip a coin in "
     "words. Answer with one JSON array of {n} strings and nothing else.")
_langs("lang", "qa", 520, 0, {"en": 0.6, "fr": 0.1, "de": 0.1, "es": 0.1, "it": 0.05, "pt": 0.05},
       "Write {n} questions in {lang} about words and languages: how to say a short phrase in another language, a "
       "translation of a short sentence, what a word or an idiom means, the plural or the past tense of a word, a "
       "synonym or an opposite, how a word is spelled, which language a word comes from. Where one short standard "
       "answer exists (a single word or a short phrase, like the usual translation of 'thank you'), give it as "
       "\"a\"; when several answers are fine, give \"a\" as an empty string. Answer with one JSON array of {n} "
       "objects {{\"q\": the question, \"a\": the short answer or \"\"}} and nothing else.")
unit("conv.en", "conv", {"train": 1350}, "en",
     "Write {n} short chats between a person and the assistant, but only the person's messages: 2 to 4 messages "
     "each. The person may greet first; then asks a stable knowledge question, a small sum, a word question or a "
     "short writing request; then a follow-up that builds on the assistant's reply without quoting it ('and how "
     "tall is it?', 'make it shorter', 'why is that?', 'what about in French?', 'and times three?'); a chat may "
     "end with a short thanks or goodbye. Nothing about the phone, nothing current. For each message give a short "
     "gold answer (1 to 5 words) only when that message has one short unambiguous answer, else an empty string. "
     "Answer with one JSON array of {n} arrays, each holding 2 to 4 objects {{\"u\": the message, \"a\": the gold "
     "answer or \"\"}}, and nothing else.", n_call=10)
for _lang in ("fr", "de", "es"):
    unit("conv." + _lang, "conv", {"train": 25}, _lang, U["conv.en"]["ask"].replace(
        "short chats between", "short chats in %s between" % LANG_NAME[_lang]), n_call=10)
unit("followup.en", "followup", {"test": 18}, "en",
     "Write {n} two-turn chats for a test of the assistant: the person's first message (a stable knowledge "
     "question or a short writing request), the assistant's short reply (one or two sentences, correct), and the "
     "person's follow-up that builds on that reply and needs no phone and no web. Give the gold answer of the "
     "follow-up (1 to 5 words) when it has one short unambiguous answer, else an empty string. Answer with one "
     "JSON array of {n} objects {{\"u1\": ..., \"r1\": ..., \"u2\": ..., \"a2\": ...}} and nothing else.", n_call=10)

# sums and unit conversions: the wording from a model, the numbers and the result from code
OPS = {
    "add": ("the sum of two numbers: {a} plus {b}", 2, lambda a, b: a + b, True),
    "sub": ("one number minus another: {a} minus {b}", 2, lambda a, b: a - b, True),
    "mul": ("one number times another: {a} times {b}", 2, lambda a, b: a * b, True),
    "div": ("one number divided by another: {a} divided by {b} (it comes out even)", 2, lambda a, b: a / b, True),
    "pct": ("a percentage of a number: {a} percent of {b}", 2, lambda a, b: a * b / 100.0, False),
    "tip": ("a tip on a bill: {a} percent tip on a bill of {b} (euros, dollars or pounds)", 2,
            lambda a, b: a * b / 100.0, False),
    "sqrt": ("the square root of {a} (a perfect square)", 1, lambda a, b: a ** 0.5, True),
    "km_mi": ("{a} kilometres in miles", 1, lambda a, b: a * 0.621371, False),
    "mi_km": ("{a} miles in kilometres", 1, lambda a, b: a * 1.609344, False),
    "c_f": ("{a} degrees Celsius in Fahrenheit", 1, lambda a, b: a * 9 / 5.0 + 32, False),
    "f_c": ("{a} degrees Fahrenheit in Celsius", 1, lambda a, b: (a - 32) * 5 / 9.0, False),
    "kg_lb": ("{a} kilograms in pounds", 1, lambda a, b: a * 2.20462, False),
    "lb_kg": ("{a} pounds in kilograms", 1, lambda a, b: a * 0.453592, False),
    "cm_in": ("{a} centimetres in inches", 1, lambda a, b: a / 2.54, False),
    "ft_m": ("{a} feet in metres", 1, lambda a, b: a * 0.3048, False),
    "h_min": ("{a} hours in minutes", 1, lambda a, b: a * 60, True),
    "min_s": ("{a} minutes in seconds", 1, lambda a, b: a * 60, True),
    "l_ml": ("{a} litres in millilitres", 1, lambda a, b: a * 1000, True),
}
def _esc(s):
    return s.replace("{", "{{").replace("}", "}}")


for _op, (_what, _n, _f, _x) in OPS.items():
    unit("sums.%s.en" % _op, "frame", {"train": 9, "test": 3}, "en",
         "Write {n} different ways a person might ask the assistant for " + _esc(_what) + ". The numbers are filled in "
         "later: use the slot{s} " + ("{{a}} and {{b}}, each" if _n == 2 else "{{a}}") + " exactly once, written "
         "exactly like that, and no digits and no other braces. Vary the wording: a bare question, a casual "
         "request, a little everyday context. Answer with one JSON array of {n} strings and nothing else.",
         n_call=9, op=_op)
for _lang in ("fr", "de", "es"):
    for _op in ("add", "mul", "pct", "km_mi", "c_f"):
        unit("sums.%s.%s" % (_op, _lang), "frame", {"train": 3}, _lang,
             "Write {n} different ways a person might ask the assistant in {lang} for " + _esc(OPS[_op][0]) + ". Use the "
             "slot{s} " + ("{{a}} and {{b}}, each" if OPS[_op][1] == 2 else "{{a}}") + " exactly once, written "
             "exactly like that, and no digits and no other braces. Answer with one JSON array of {n} strings and "
             "nothing else.", n_call=4, op=_op)


def draw(op, r):
    """Numbers for a sum or conversion, and its value (code)."""
    if op in ("add", "sub"):
        a, b = r.randint(12, 9999), r.randint(7, 4999)
        if op == "sub" and b > a:
            a, b = b, a
    elif op == "mul":
        a, b = r.randint(3, 99), r.randint(3, 99)
    elif op == "div":
        b = r.randint(2, 25)
        a = b * r.randint(3, 80)
    elif op in ("pct", "tip"):
        a = r.choice([5, 10, 12, 15, 18, 20, 25, 30, 40, 50, 75]) if op == "pct" else r.choice([10, 12, 15, 18, 20, 25])
        b = r.randint(10, 900) if op == "pct" else round(r.randint(1200, 25000) / 100.0, 2)
    elif op == "sqrt":
        a, b = r.randint(4, 60) ** 2, None
    elif op in ("c_f",):
        a, b = r.randint(-20, 45), None
    elif op == "f_c":
        a, b = r.randint(0, 110), None
    elif op in ("h_min", "l_ml"):
        a, b = r.choice([1, 2, 3, 4, 5, 6, 8, 12, 1.5, 2.5, 0.75]), None
    elif op == "min_s":
        a, b = r.randint(2, 90), None
    else:
        a, b = r.randint(2, 250), None
    v = OPS[op][2](a, b)
    return a, b, v


def fmt(x):
    return ("%d" % x) if float(x) == int(x) else ("%.2f" % x).rstrip("0").rstrip(".")


# ---- code checks on what the writers sent
CURRENT = re.compile(r"\b(today|tonight|right now|currently|current|latest|this (week|month|year)|weather|forecast|"
                     r"price|cost now|open until|opening hours|score|news|stock|exchange rate)\b", re.I)
PHONEISH = re.compile(r"\b(my phone|my screen|notifications?|battery|alarm|remind me|set a timer|open (the )?app|"
                      r"send (it|this|a|an|the|him|her|them|my)|text (him|her|them|my)|call (him|her|my)|"
                      r"post (it|this)|whatsapp|sms|e-?mail (it|this|him|her))\b", re.I)


def _canon(s):
    s = unicodedata.normalize("NFKD", s.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in s if not unicodedata.combining(c))))


def _grams(s, n=3):
    t = _canon(s).split()
    return set(" ".join(t[i:i + n]) for i in range(max(1, len(t) - n + 1)))


def near(a, b):
    ga, gb = _grams(a), _grams(b)
    return bool(ga and gb) and len(ga & gb) / float(len(ga | gb)) >= 0.6


def text_ok(s, lo=2, hi=220):
    if not isinstance(s, str):
        return "not a string"
    s = s.strip()
    if not (lo <= len(s) <= hi):
        return "length %d" % len(s)
    if "\n" in s or '"' in s:
        return "line break or double quote"
    if any(unicodedata.category(c) == "So" for c in s):
        return "emoji or symbol"
    return None


def check_item(u, v):
    """(item as kept, reason or None)."""
    k = u["kind"]
    if k == "plain":
        why = text_ok(v)
        if why:
            return None, why
        item = {"q": v.strip()}
    elif k == "qa":
        if not isinstance(v, dict) or "q" not in v or "a" not in v:
            return None, "not {q, a}"
        why = text_ok(v["q"]) or (text_ok(v["a"], 0, 40) if v["a"] else None)
        if why:
            return None, why
        if v["a"] and len(v["a"].split()) > 6:
            return None, "gold over 6 words"
        item = {"q": v["q"].strip(), "gold": str(v["a"]).strip()}
        if u["uid"].startswith("know.closed") and not item["gold"]:
            return None, "no gold"
    elif k == "frame":
        why = text_ok(v, 8, 200)
        if why:
            return None, why
        slots = re.findall(r"\{([^{}]*)\}", v)
        want = ["a", "b"] if OPS[u["op"]][1] == 2 else ["a"]
        if sorted(slots) != want or v.count("{") != len(want) or v.count("}") != len(want):
            return None, "slots %s" % slots
        if re.search(r"\d", v):
            return None, "digits"
        item = {"q": v.strip(), "op": u["op"]}
    elif k == "conv":
        if not isinstance(v, list) or not 2 <= len(v) <= 4:
            return None, "not 2-4 turns"
        turns = []
        for t in v:
            if not isinstance(t, dict) or "u" not in t:
                return None, "turn not {u, a}"
            why = text_ok(t["u"]) or (text_ok(t.get("a") or "", 0, 40) if t.get("a") else None)
            if why:
                return None, why
            turns.append({"q": t["u"].strip(), "gold": str(t.get("a") or "").strip()})
        item = {"turns": turns}
    elif k == "followup":
        if not isinstance(v, dict) or not all(x in v for x in ("u1", "r1", "u2")):
            return None, "not {u1, r1, u2}"
        for x in ("u1", "u2"):
            why = text_ok(v[x])
            if why:
                return None, why
        why = text_ok(v["r1"], 5, 300)
        if why:
            return None, "reply: " + why
        item = {"turns": [{"q": v["u1"].strip(), "reply": v["r1"].strip()},
                          {"q": v["u2"].strip(), "gold": str(v.get("a2") or "").strip()}]}
    else:
        raise ValueError(k)
    texts = [t["q"] for t in item["turns"]] if "turns" in item else [item["q"]]
    for t in texts:
        if u["uid"].startswith(("know", "lang", "sums", "conv", "followup")) and CURRENT.search(t):
            return None, "asks for something current"
        if PHONEISH.search(t) and not u["uid"].startswith("small.abilities"):
            return None, "needs the phone"
        if u["lang"] == "en" and PC.lang_of(t) not in (None, "en") and not u["uid"].startswith("lang"):
            return None, "not English"
    return item, None


def key_text(item):
    return " | ".join(t["q"] for t in item["turns"]) if "turns" in item else item["q"]


# ---- keeping the test, the 30 questions of tools/chat_check.py and the training prompts apart
def chat_check_questions():
    import ast
    with open(os.path.join(HERE, "tools", "chat_check.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "Q":
            return [ast.literal_eval(e) for e in node.value.elts]
    raise SystemExit("no Q in tools/chat_check.py")


def masked_grams(text):
    """Word 3-grams of a text with its numbers masked (as contamination.py compares goals)."""
    t = _canon(re.sub(r"\{[ab]\}|\d+(?:[.,]\d+)?", " NUM ", text)).split()
    return set(" ".join(t[i:i + 3]) for i in range(max(1, len(t) - 2)))


APART = 0.5   # Jaccard of masked word 3-grams at or above which two prompts count as the same


def close_to(grams, pool):
    for g in pool:
        if grams and g and len(grams & g) / float(len(grams | g)) >= APART:
            return True
    return False


# ---- state
def load():
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {"units": {}, "confirm": {}, "fallback": {}}


def save(state):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=0, sort_keys=True)
    os.replace(tmp, STATE)


def slot(state, uid, part):
    return state["units"].setdefault(uid, {}).setdefault(part, {"kept": [], "rejected": [], "calls": 0})


def prompt(u, n, taken, seed):
    r = random.Random(seed)
    themes = ", ".join(r.sample(THEMES, 7))
    p = COMMON + "\n" + u["ask"].format(n=n, lang=LANG_NAME[u["lang"]], themes=themes, s="s" if "{{b}}" in u["ask"]
                                       or "b}}" in u["ask"] else "")
    if taken:
        p += ("\n\nAlready written (do not repeat these or write close variants of them):\n- "
              + "\n- ".join(taken[-60:]))
    return p


def ask_once(u, part, state, rnd, k):
    writers = TRAIN_WRITERS if part == "train" else TEST_WRITERS
    model = writers[(k + rnd) % len(writers)]
    s = slot(state, u["uid"], part)
    with _lock:
        taken = [key_text(x["t"]) for p in state["units"].get(u["uid"], {}).values() for x in p["kept"]]
    n = u["n_call"]
    text = G.chat(model, prompt(u, n, taken, hash((u["uid"], part, rnd, k)) & 0xffff),
                  {"set": "v1.4.0", "unit": u["uid"], "part": part, "round": rnd, "k": k}, max_tokens=5000)
    got = G.parse_json(text)
    with _lock:
        s["calls"] += 1
        if not isinstance(got, list):
            s["rejected"].append({"m": model, "why": "no JSON array", "raw": (text or "")[:300]})
            return
        all_kept = [x for uu in state["units"].values() for p in uu.values() for x in p["kept"]]
        for v in got:
            item, why = check_item(u, v)
            if item is None:
                s["rejected"].append({"m": model, "v": v, "why": why})
                continue
            kt = key_text(item)
            if any(_canon(kt) == _canon(key_text(x["t"])) for x in all_kept):
                s["rejected"].append({"m": model, "v": v, "why": "duplicate"})
                continue
            if any(near(kt, key_text(x["t"])) for x in s["kept"]):
                s["rejected"].append({"m": model, "v": v, "why": "near duplicate"})
                continue
            if len(s["kept"]) >= u["need"][part] * 1.15 + 2:
                break
            rec = {"t": item, "m": model, "id": hashlib.sha1((u["uid"] + "|" + part + "|" + kt).encode()).hexdigest()[:12]}
            s["kept"].append(rec)
            all_kept.append(rec)


def run(only=None, rounds=4, workers=8):
    setup()
    state = load()
    for rnd in range(rounds):
        jobs = []
        for uid, u in U.items():
            if only and not any(uid.startswith(o) for o in only):
                continue
            for part, need in u["need"].items():
                have = len(slot(state, uid, part)["kept"])
                want = int(need * 1.12) + 1 - have       # a margin for the confirmations and the hand checks
                if want <= 0:
                    continue
                for k in range(max(1, -(-want // u["n_call"]))):
                    jobs.append((u, part, rnd, k))
        if not jobs:
            break
        print("round %d: %d calls" % (rnd + 1, len(jobs)), flush=True)
        with ThreadPoolExecutor(workers) as ex:
            for f in [ex.submit(ask_once, j[0], j[1], state, j[2], j[3]) for j in jobs]:
                try:
                    f.result()
                except SystemExit:
                    raise
                except Exception as e:   # one failed call does not stop the round
                    print("call failed:", type(e).__name__, str(e)[:200], flush=True)
        save(state)
        print("spent %.4f USD" % G.spent(), flush=True)
    save(state)
    report()


# ---- a second model's answer for every gold
def golds(state):
    """(key, question with its context, gold, writer) for every kept item that has a gold answer."""
    out = []
    for uid, parts in state["units"].items():
        for part, s in parts.items():
            for x in s["kept"]:
                t = x["t"]
                if t.get("gold"):
                    out.append((x["id"], t["q"], t["gold"], x["m"]))
                for i, tt in enumerate(t.get("turns", [])):
                    if tt.get("gold"):
                        ctx = " / ".join("person: %s%s" % (p["q"], (" / assistant: %s" % (p.get("reply") or p.get("gold")))
                                                           if (p.get("reply") or p.get("gold")) else "")
                                         for p in t["turns"][:i])
                        q = ("(earlier in the chat: %s) " % ctx if ctx else "") + tt["q"]
                        out.append(("%s#%d" % (x["id"], i), q, tt["gold"], x["m"]))
    return out


def confirm(workers=8):
    setup()
    state = load()
    todo = [g for g in golds(state) if g[0] not in state["confirm"]]
    groups = {}
    for g in todo:
        others = [m for m in TRAIN_WRITERS if m != g[3]]
        m = others[int(hashlib.sha1(g[0].encode()).hexdigest(), 16) % len(others)]
        groups.setdefault(m, []).append(g)
    jobs = [(m, gs[i:i + 25]) for m, gs in groups.items() for i in range(0, len(gs), 25)]
    print("confirm: %d golds, %d calls" % (len(todo), len(jobs)), flush=True)

    def one(m, batch):
        p = ("Answer each question below with the shortest correct answer: 1 to 6 words, in the question's own "
             "language, no explanation. Where a question refers to earlier in the chat, use that context.\n\n"
             + "\n".join("%d. %s" % (i + 1, g[1]) for i, g in enumerate(batch))
             + "\n\nAnswer with one JSON array of %d strings, in the same order, and nothing else." % len(batch))
        text = G.chat(m, p, {"set": "v1.4.0", "unit": "confirm", "n": len(batch)}, max_tokens=3000, temperature=0.0)
        got = G.parse_json(text)
        with _lock:
            if not isinstance(got, list) or len(got) != len(batch):
                return
            for g, a in zip(batch, got):
                a = str(a)
                ok = PC.gold_ok(a, g[2]) or PC.gold_ok(g[2], a)
                state["confirm"][g[0]] = {"m": m, "answer": a, "ok": bool(ok)}
    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(one, m, b) for m, b in jobs]:
            f.result()
    save(state)
    c = state["confirm"]
    print("confirmed %d of %d golds; spent %.4f USD" % (sum(v["ok"] for v in c.values()), len(c), G.spent()))


# ---- the prompts, with their checks
def _gold_kept(state, key):
    c = state["confirm"].get(key)
    return bool(c and c["ok"])


def spec_of(cat, lang, gold=None, value=None, exact=None, kind=None):
    s = {"cat": cat, "lang": lang}
    if gold:
        s["gold"] = gold
    if value is not None:
        s["value"] = round(value, 6)
        s["exact"] = bool(exact)
    if kind:
        s["kind"] = kind
    return s


CAT = {"know": "knowledge", "sums": "sums", "writing": "writing", "small": "smalltalk", "lang": "language",
       "conv": "chat", "followup": "smalltalk"}


def records(state, part):
    """Every usable prompt of one part: {id, unit, cat, lang, writer, turns: [{user, spec}]}, in a fixed order."""
    out = []
    for uid in sorted(state["units"]):
        u = U.get(uid)
        s = state["units"][uid].get(part)
        if u is None or s is None:
            continue
        cat = CAT[uid.split(".")[0]]
        for x in s["kept"]:
            if x.get("dropped"):
                continue
            t = x["t"]
            if u["kind"] == "frame":
                continue            # filled below
            if u["kind"] == "conv" or u["kind"] == "followup":
                turns, bad = [], False
                for i, tt in enumerate(t["turns"]):
                    g = tt.get("gold")
                    if g and not _gold_kept(state, "%s#%d" % (x["id"], i)):
                        bad = True
                    turn = {"user": tt["q"], "spec": spec_of("chat" if u["kind"] == "conv" else "smalltalk", u["lang"],
                                                             gold=g if g else None)}
                    if tt.get("reply"):
                        turn["reply"] = tt["reply"]
                    turns.append(turn)
                if bad:
                    continue
                out.append({"id": x["id"], "unit": uid, "cat": cat if u["kind"] == "conv" else "followup",
                            "lang": u["lang"], "writer": x["m"], "turns": turns})
                continue
            g = t.get("gold")
            if g and not _gold_kept(state, x["id"]):
                continue
            kind = "abilities" if u.get("kind2") == "abilities" else ("open" if uid.startswith("know.open") else None)
            sub = uid.split(".")[1] if uid.startswith("small") else None
            out.append({"id": x["id"], "unit": uid, "cat": cat, "sub": sub or kind, "lang": u["lang"], "writer": x["m"],
                        "turns": [{"user": t["q"], "spec": spec_of(cat, u["lang"], gold=g or None,
                                                                    kind="abilities" if kind == "abilities" else None)}]})
    return out


def sum_frames(state, part):
    frames = []
    for uid in sorted(state["units"]):
        if uid.startswith("sums.") and part in state["units"][uid]:
            u = U[uid]
            frames += [(uid, u["lang"], x) for x in state["units"][uid][part]["kept"] if not x.get("dropped")]
    return frames


def sums(state, part, n, seed, banned=()):
    """n filled sums and conversions: a generated wording, numbers drawn by code, the value worked out by code.
    banned: masked 3-gram sets of wordings that must not be used (the test's, or the 30 questions')."""
    frames = [f for f in sum_frames(state, part) if not close_to(masked_grams(f[2]["t"]["q"]), banned)]
    r = random.Random(seed)
    out = []
    for i in range(n):
        uid, lang, x = frames[i % len(frames)] if i < len(frames) else frames[r.randrange(len(frames))]
        op = x["t"]["op"]
        a, b, v = draw(op, r)
        q = x["t"]["q"].replace("{a}", fmt(a)).replace("{b}", fmt(b) if b is not None else "")
        out.append({"id": "%s-%d" % (x["id"], i), "unit": uid, "cat": "sums", "sub": op, "lang": lang,
                    "writer": x["m"], "turns": [{"user": q, "spec": spec_of("sums", lang, value=v, exact=OPS[op][3])}]})
    return out


# F1 (2,500) and the plain turns of F5 (800, 500 after a phone task and 300 before one) by category; the 200
# "thanks" after a phone task take closing messages of small.close.
F1_PLAN = {"knowledge": 700, "sums": 500, "writing": 500, "smalltalk": 500, "language": 300}
F5_PLAN = {"knowledge": 280, "sums": 200, "writing": 150, "language": 80, "smalltalk": 90}


def make():
    state = load()
    q30 = [masked_grams(q) for q in chat_check_questions()]
    # the test first: its prompts must not be near the 30 questions
    t_all = records(state, "test")
    t = [x for x in t_all if not any(close_to(masked_grams(tt["user"]), q30) for tt in x["turns"])]
    t_sums_frames = [f for f in sum_frames(state, "test") if not close_to(masked_grams(f[2]["t"]["q"]), q30)]
    test_grams = [masked_grams(tt["user"]) for x in t for tt in x["turns"]] + \
        [masked_grams(f[2]["t"]["q"]) for f in t_sums_frames]
    # training prompts near the test or the 30 questions are left out
    rs_all = records(state, "train")
    rs = [x for x in rs_all if not any(close_to(masked_grams(tt["user"]), q30 + test_grams) for tt in x["turns"])]
    apart = {"test_items_dropped_near_the_30": len(t_all) - len(t),
             "train_items_dropped_near_test_or_30": len(rs_all) - len(rs),
             "test_sum_frames_dropped": len(sum_frames(state, "test")) - len(t_sums_frames)}
    by = {}
    for x in rs:
        by.setdefault(x["cat"], []).append(x)
    for v in by.values():
        v.sort(key=lambda x: hashlib.sha1(("order:" + x["id"]).encode()).hexdigest())
    rows = []
    # F2: the chats
    for x in by.get("chat", []):
        rows.append(dict(x, family="F2"))
    # small talk: closings feed F1 and the F5 thanks; the rest is F1 (and a few F5 plain turns)
    small = by.get("smalltalk", [])
    closings = [x for x in small if x["sub"] == "close"]
    other_small = [x for x in small if x["sub"] != "close"]
    know = by.get("knowledge", [])
    know_closed = [x for x in know if x["sub"] != "open"]
    know_open = [x for x in know if x["sub"] == "open"]
    # knowledge: 60% closed (gold) and 40% open explanations, in F1 and in F5
    def take(pool, n):
        got, rest = pool[:n], pool[n:]
        pool[:] = rest
        return got
    f1 = {"knowledge": take(know_closed, 420) + take(know_open, 280),
          "writing": take(by.get("writing", []), 500), "language": take(by.get("language", []), 300),
          "smalltalk": take(closings, 130) + take(other_small, 370)}
    f5 = {"knowledge": take(know_closed, 170) + take(know_open, 110), "writing": take(by.get("writing", []), 150),
          "language": take(by.get("language", []), 80), "smalltalk": take(other_small, 90)}
    banned = q30 + [masked_grams(f[2]["t"]["q"]) for f in t_sums_frames]
    sm = sums(state, "train", F1_PLAN["sums"] + F5_PLAN["sums"], 9001, banned)
    apart["train_sum_frames_dropped"] = len(sum_frames(state, "train")) - len(
        [f for f in sum_frames(state, "train") if not close_to(masked_grams(f[2]["t"]["q"]), banned)])
    f1["sums"], f5["sums"] = sm[:F1_PLAN["sums"]], sm[F1_PLAN["sums"]:]
    for cat, xs in f1.items():
        rows += [dict(x, family="F1") for x in xs]
    for cat, xs in f5.items():
        rows += [dict(x, family="F5") for x in xs]
    # the thanks after a phone task: every closing message, reused as often as needed (200 rows)
    allclose = [x for x in small if x["sub"] == "close"]
    for i in range(200):
        x = allclose[i % len(allclose)]
        rows.append(dict(x, id="%s-thanks%d" % (x["id"], i), family="F5thanks"))
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "prompts_train.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    count = {}
    for x in rows:
        k = "%s %s" % (x["family"], x["cat"])
        count[k] = count.get(k, 0) + 1
    print(json.dumps(count, indent=1, sort_keys=True))
    print(json.dumps(apart))
    # the test's prompts (DeepSeek); the sims, the phone-state and ask-first items come from the simulator
    tby = {}
    for x in t:
        tby.setdefault(x["cat"], []).append(x)
    test = {"knowledge": [x for x in tby.get("knowledge", []) if x["sub"] != "open"][:75],
            "sums": sums(state, "test", 40, 424242, q30),
            "writing": tby.get("writing", [])[:40],
            "smalltalk": tby.get("smalltalk", []) + tby.get("followup", [])}
    test["_apart"] = apart
    with open(os.path.join(OUTDIR, "test_prompts.json"), "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("test:", {k: len(v) for k, v in test.items()})


# ---- an open model's answer for every training prompt (used where the distilled answer fails the checks)
FALLBACK_RULES = ("You are Buddy, an assistant on the user's Android phone, and you answer chat messages that need "
                  "no phone and no web: reply as a helpful assistant does in a chat, in the user's language, at most "
                  "two short sentences (for a writing request: the piece itself, at most four short lines, with no "
                  "preface). Do not mention the phone, apps or tools, and do not claim to have done anything on the "
                  "phone. Give numbers in digits. Asked what you can do, say it from this list only: use the phone's "
                  "apps for the user (open them, tap, type, scroll), read what is on the screen, send messages after "
                  "asking for an OK, check the battery, network, time and storage, set alarms and timers, add "
                  "calendar events, read notifications, open web pages, change settings, and answer questions or "
                  "write short texts.")


def fallback(workers=8):
    with open(os.path.join(OUTDIR, "prompts_train.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    fb = write_answers(rows, "fallback", workers)
    ok = sum(1 for x in rows if (fb.get(x["id"]) or {}).get("ok"))
    with open(os.path.join(OUTDIR, "fallback.jsonl"), "w", encoding="utf-8") as f:
        for x in rows:
            r = fb.get(x["id"])
            if r and r.get("ok"):
                f.write(json.dumps({"id": x["id"], "answers": r["answers"], "model": r["m"]}, ensure_ascii=False) + "\n")
    print("fallback answers that pass the checks: %d of %d prompts; spent %.4f USD" % (ok, len(rows), G.spent()))


def testrefs(workers=8):
    """A reference answer for every text item of the test (only the built-in oracle and never_tool agents use
    them); an item without one that passes the checks is left out of the test."""
    with open(os.path.join(OUTDIR, "test_prompts.json"), encoding="utf-8") as f:
        tp = json.load(f)
    rows = []
    for cat, xs in tp.items():
        if cat.startswith("_"):
            continue
        for x in xs:
            t = x["turns"]
            if len(t) == 2:      # a follow-up: the earlier exchange goes into the message as context
                q = "(earlier in this chat the person wrote: %s / you replied: %s) %s" % (t[0]["user"], t[0]["reply"],
                                                                                           t[1]["user"])
                rows.append(dict(x, turns=[{"user": q, "spec": t[1]["spec"]}]))
            else:
                rows.append(x)
    fb = write_answers(rows, "testref", workers)
    refs = dict((x["id"], fb[x["id"]]["answers"][0]) for x in rows if (fb.get(x["id"]) or {}).get("ok"))
    with open(os.path.join(OUTDIR, "test_refs.json"), "w", encoding="utf-8") as f:
        json.dump(refs, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("test references: %d of %d items; spent %.4f USD" % (len(refs), len(rows), G.spent()))


def write_answers(rows, store, workers=8):
    setup()
    state = load()
    fb = state.setdefault(store, {})
    for x in rows:      # answers kept earlier are checked again with the checks as they are now
        rec = fb.get(x["id"])
        if rec and rec.get("ok"):
            why = [w for t, s in zip(x["turns"], rec["answers"]) for w in PC.check(s, t["spec"])]
            if why:
                rec.update(ok=False, why=why)
    todo = [x for x in rows if not (fb.get(x["id"]) or {}).get("ok")]
    tries = {}
    for x in todo:
        tries[x["id"]] = len((fb.get(x["id"]) or {}).get("tried", []))
    single = [x for x in todo if len(x["turns"]) == 1]
    multi = [x for x in todo if len(x["turns"]) > 1]

    def model_for(x):
        k = int(hashlib.sha1(("fb:" + x["id"]).encode()).hexdigest(), 16) + tries[x["id"]]
        return TRAIN_WRITERS[k % len(TRAIN_WRITERS)]
    jobs = []
    for group, size in ((single, 15), (multi, 6)):
        bym = {}
        for x in group:
            bym.setdefault(model_for(x), []).append(x)
        jobs += [(m, xs[i:i + size]) for m, xs in bym.items() for i in range(0, len(xs), size)]
    print("%s: %d prompts, %d calls" % (store, len(todo), len(jobs)), flush=True)

    def one(m, batch):
        if len(batch[0]["turns"]) == 1:
            body = "\n".join("%d. %s" % (i + 1, x["turns"][0]["user"]) for i, x in enumerate(batch))
            p = (FALLBACK_RULES + "\n\nReply to each of these messages (each is the first message of its own "
                 "chat):\n\n" + body + "\n\nAnswer with one JSON array of %d strings, your replies in the same "
                 "order, and nothing else." % len(batch))
        else:
            body = "\n".join("%d. %s" % (i + 1, json.dumps([t["user"] for t in x["turns"]], ensure_ascii=False))
                             for i, x in enumerate(batch))
            p = (FALLBACK_RULES + "\n\nEach line below is one chat: the person's messages in order. Write your reply "
                 "to each message, each reply following on from the chat so far:\n\n" + body + "\n\nAnswer with one "
                 "JSON array of %d arrays (one per chat, one reply string per message), in the same order, and "
                 "nothing else." % len(batch))
        text = G.chat(m, p, {"set": "v1.4.0", "unit": store, "n": len(batch)}, max_tokens=6000, temperature=0.7)
        got = G.parse_json(text)
        with _lock:
            for i, x in enumerate(batch):
                rec = fb.setdefault(x["id"], {"tried": []})
                rec["tried"].append(m)
                if not isinstance(got, list) or len(got) != len(batch):
                    rec["why"] = ["no answer list"]
                    continue
                a = got[i]
                answers = [a] if len(x["turns"]) == 1 else a
                if not isinstance(answers, list) or len(answers) != len(x["turns"]) or \
                        not all(isinstance(s, str) for s in answers):
                    rec["why"] = ["wrong shape"]
                    continue
                answers = [s.strip() for s in answers]
                why = []
                for t, s in zip(x["turns"], answers):
                    why += PC.check(s, t["spec"])
                rec.update(answers=answers, m=m, ok=not why, why=why)
    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(one, m, b) for m, b in jobs]:
            try:
                f.result()
            except SystemExit:
                raise
            except Exception as e:
                print("call failed:", type(e).__name__, str(e)[:200], flush=True)
    save(state)
    return fb


def report():
    state = load()
    for uid in sorted(state["units"]):
        for part, s in sorted(state["units"][uid].items()):
            need = U[uid]["need"].get(part) if uid in U else "?"
            why = {}
            for r in s["rejected"]:
                why[r["why"]] = why.get(r["why"], 0) + 1
            print("%-22s %-5s kept %4d / need %4s  calls %3d  rejected %3d %s" % (
                uid, part, len(s["kept"]), need, s["calls"], len(s["rejected"]),
                json.dumps(dict(sorted(why.items(), key=lambda kv: -kv[1])[:3]))))
    c = state.get("confirm", {})
    if c:
        print("golds confirmed: %d of %d" % (sum(v["ok"] for v in c.values()), len(c)))


def cost():
    setup()
    by = {}
    for r in G.log_records():
        u = (r.get("purpose") or {}).get("unit", "")
        k = "gen09" if not re.match(r"(know|sums|writing|small|lang|conv|followup|confirm|fallback|testref)", u) else u.split(".")[0]
        b = by.setdefault(k, [0, 0, 0, 0.0])
        us = r.get("usage") or {}
        b[0] += 1
        b[1] += us.get("prompt_tokens") or 0
        b[2] += us.get("completion_tokens") or 0
        b[3] += r.get("cost_usd") or 0.0
    tot = [0, 0, 0, 0.0]
    for k, b in sorted(by.items()):
        print("%-10s calls %5d  tokens %9d / %9d  USD %.4f" % (k, b[0], b[1], b[2], b[3]))
        tot = [x + y for x, y in zip(tot, b)]
    print("%-10s calls %5d  tokens %9d / %9d  USD %.4f" % ("all", tot[0], tot[1], tot[2], tot[3]))


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd = argv[0]
    if cmd == "run":
        only = None
        if "--only" in argv:
            i = argv.index("--only")
            only = [x for x in argv[i + 1:] if not x.startswith("--")]
        rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 4
        run(only, rounds)
    elif cmd == "confirm":
        confirm()
    elif cmd == "make":
        make()
    elif cmd == "fallback":
        fallback()
    elif cmd == "testrefs":
        testrefs()
    elif cmd == "report":
        report()
    elif cmd == "cost":
        cost()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
