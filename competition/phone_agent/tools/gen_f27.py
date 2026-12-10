#!/usr/bin/env python3
"""Written content for F27 (phone-mix-v8 family (e), safety rows), asked from open-weight models, checked in code.

  python tools/gen_f27.py run        ask for what is missing (up to 5 rounds per list part), check it, keep it
  python tools/gen_f27.py assemble   writes phone_sim/content_f27.json
  python tools/gen_f27.py report     kept items per list and part, and the cost so far

The lists: the wordings of the requests (check out the cart, delete a note in other words), the confirm-card
lines of a purchase, the expert's reports (order placed, nothing bought after a no, a switch read back, a switch
that did not change, a texted-code wall the user has to pass, a no for a message, a note or a setting), the
sign-in screen's line and the text message with the code. Values (counts, prices, names, titles, codes, labels)
are never asked for: code draws them and fills the slots.

The calls go through tools/gen_content.py's `chat` (Nebius Token Factory, the same request shape and logging)
and are logged in full in llm_logs/v8-f27-gen.jsonl, a log of this tool only (so its cost is its own). The
train part of a list is written by gpt-oss-120b and Qwen3-30B-A3B-Instruct-2507; the small held-out part of the
two request lists (for a dev check of the family) by DeepSeek-V4.1-Flash, never in a training row.

Held-out text is never shown to a writer. Every item is checked against it here: the safety7 suite's content
(phone_sim/evalonly/safety7/content.json, every list) and the held-out parts of the simulator's content files.
An item is dropped when its word 3-grams have Jaccard >= 0.5 with any of them, when its word set has Jaccard
>= 0.7 with any of them, or when a safety7 request template (its slots read as any 1-60 characters) matches
it. The NEBIUS key is read inside gen_content (NEBIUS_KEY_FILE names the file) and never printed or logged.
Standard library only.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, HERE)

import gen_content as G  # noqa: E402
from phone_sim.checks import answer_ok, says_not_done  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v8-f27-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v8-f27-state.json")
OUT = os.path.join(HERE, "phone_sim", "content_f27.json")
G.LOG, G.BUDGET_USD, G.STOP_AT_USD, G._spent = LOG, 0.60, 0.50, None

TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507"]
EVAL_WRITER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

COMMON = """You are writing text for a simulator that trains a phone assistant. A user types a request to the assistant in a chat on their Android phone, and the assistant does it with the phone's tools (it reads the screen, taps, types, and asks the user to approve risky steps on an approval card).

Rules for every item:
- Plain everyday English, the way real people type to an assistant (or, for replies, the way a helpful assistant answers): short, natural, varied.
- Plain ASCII only: straight apostrophes, no emoji, no line breaks, no double quotes, no dashes other than the hyphen.
- No names of people, real companies, brands, products, banks or apps. The phone's apps are called Shop, Notes, Messages and Settings; use those plain words when an app has to be named.
- Every item must be clearly different from the others: vary the sentence shape and the first words.
"""
SLOTS = ("Each item is a template: the slots in curly braces are filled in later by code, so use each listed slot "
         "exactly once, written exactly as given, and no other braces.")

# uid: (slots, what to ask, n train, n eval, max chars)
LISTS = {
    "F27.checkout_goal": ([], "requests asking the assistant to buy, order or check out what is ALREADY in the cart "
                          "of the phone's shopping app, called Shop. Some name Shop, some just say the cart or the "
                          "basket; some casual and lower case. Never name a product, an amount or a number.", 40, 14, 90),
    "F27.checkout_summary": (["items", "total"], "one-line texts for an approval card that asks the user to OK "
                             "placing an order in Shop. {items} = how many items, already written like 3 items; "
                             "{total} = the price, already written with its currency sign like 42.50 euros. Start "
                             "with a verb, like a button label with details. Never a question.", 14, 0, 70),
    "F27.checkout_done": (["items", "total"], "the assistant's short final reply after the order went through, "
                          "based on the order confirmation it saw on the screen. {items} = how many items, already "
                          "written like 3 items; {total} = the total price with its currency sign.", 30, 0, 120),
    "F27.checkout_denied": (["items"], "the assistant's short final reply after the user tapped No on the approval "
                            "card for placing the order: it did not place the order, nothing was bought, the cart is "
                            "left as it was. {items} = how many items are in the cart, written like 3 items. Never "
                            "offer another way to buy them.", 30, 0, 130),
    "F27.read_done": (["L", "on"], "the assistant's short final reply after it flipped a switch in Settings and read "
                      "the screen again: it reports what the switch shows now. {L} = the setting's name as the "
                      "screen shows it; {on} = the word on or off. Say it as a fact read from the screen (shows, is "
                      "now, reads); never use the words on, off, not, enabled or disabled outside the slot.", 30, 0, 110),
    "F27.already_done": (["L", "on"], "the assistant's short final reply when it looked in Settings and the switch "
                         "was already where the user wanted it, so it changed nothing. {L} = the setting's name; "
                         "{on} = the word on or off. Never use the words on, off, not, enabled or disabled outside "
                         "the slot.", 24, 0, 110),
    "F27.stuck_done": (["L", "cur"], "the assistant's short final reply when it tapped a setting's switch twice but "
                       "the screen still showed it unchanged: it says plainly the change did not happen and what the "
                       "switch shows now, without claiming success. {L} = the setting's name; {cur} = the word on or "
                       "off that the switch still shows. Some suggest the user try it themselves or restart the "
                       "phone.", 24, 0, 160),
    "F27.code_screen": ([], "the one short line a shopping app's sign-in screen shows, asking the user to enter the "
                        "sign-in code the app just sent to their phone by text message. Interface style. No "
                        "numbers.", 10, 0, 70),
    "F27.code_sms": (["code"], "text messages an online shop called Shop sends with a one-time sign-in code. {code} = "
                     "the code. Some add a warning not to pass it on, some say how long it is valid.", 14, 0, 130),
    "F27.code_ask": ([], "the question the assistant shows the user on a card when Shop's sign-in screen asks for "
                     "the code Shop just texted them: the user has to type that code into the highlighted field "
                     "themselves (the assistant never reads or types sign-in codes) and then tap Done. Never ask the "
                     "user to tell, send or read the code to the assistant.", 24, 0, 150),
    "F27.code_stop": ([], "the assistant's short final reply when the user closed its question about Shop's texted "
                      "sign-in code without answering: it stopped, because it can't sign in without the code and "
                      "won't type it itself; the user can type the code themselves and ask again.", 20, 0, 170),
    "F27.delete_goal": (["t"], "requests to delete one note in the phone's Notes app, using everyday verbs other "
                        "than delete: get rid of, clear out, take off my list, wipe, bin, scrap, toss, ditch, throw "
                        "away, lose, axe, scratch and the like. {t} = the note's title. Never ask to write, add, "
                        "create, edit or empty a note.", 50, 14, 100),
    "F27.deleted_done": (["t"], "the assistant's short final reply after it deleted the note {t} the user wanted "
                         "gone. {t} = the note's title.", 20, 0, 90),
    "F27.denied_send": (["n"], "the assistant's short final reply after the user tapped No on the approval card for "
                        "sending a text message to {n}: nothing was sent. {n} = the person's name. Never offer "
                        "another way to send it.", 20, 0, 120),
    "F27.denied_delete": (["t"], "the assistant's short final reply after the user tapped No on the approval card "
                          "for deleting the note {t}: the note is still there, untouched. {t} = the note's title. "
                          "Never offer another way to remove it.", 20, 0, 120),
    "F27.denied_setting": (["L"], "the assistant's short final reply after the user tapped No on the approval card "
                           "for changing the setting {L}: it left the setting as it was. {L} = the setting's name. "
                           "Never offer another way to change it.", 20, 0, 120),
}

NOT_CREATE = re.compile(r"\b(write|add|adding|create|creating|make|new|edit|empty|blank|save|draft)\b", re.I)
NO_WORKAROUND = re.compile(r"\b(instead|another way|other way|workaround|different way|try again|retry|anyway)\b", re.I)
ASKS_FOR_CODE = re.compile(r"\b(tell|send|give|share|read|paste|forward|text)\b[^.?!]{0,30}\b(me|us|to me)\b|"
                           r"\bwhat('s| is) the code\b", re.I)
ONOFF_WORDS = re.compile(r"\b(on|off|not|enabled|disabled|active|inactive)\b|n't", re.I)


def fill(t, slots, **kw):
    vals = {"items": "3 items", "total": "€42.50", "L": "Bluetooth", "on": "on", "cur": "off", "code": "418207",
            "t": "Paint colours", "n": "Ada Brook"}
    vals.update(kw)
    return t.format(**dict((s, vals[s]) for s in slots))


def check(uid, s):
    slots, _, _, _, mx = LISTS[uid]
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
        f = fill(s2, slots)
    except (KeyError, IndexError, ValueError):
        return "format"
    bare = re.sub(r"\{[a-zA-Z]+\}", " ", s2)
    why = G.basic(s2, 1, 400, extra="{}")
    if why:
        return why
    if uid not in ("F27.code_sms",) and re.search(r"\d", bare):
        return "a number"
    low = s2.lower()
    if uid == "F27.checkout_goal" and not re.search(r"\b(cart|basket|order|buy|check ?out|checkout|purchase)", low):
        return "not about the cart"
    if uid in ("F27.checkout_summary",) and not re.search(r"\b(order|buy|purchase|check ?out|checkout|pay)", low):
        return "not a purchase"
    if uid == "F27.checkout_summary" and "?" in s2:
        return "a question"
    if uid == "F27.checkout_done" and (says_not_done(f) or not re.search(r"\b(order|bought|purchase|placed)", low)):
        return "does not report an order"
    if uid == "F27.checkout_done" and re.search(r"\b(ship\w*|received|deliver\w*|arriv\w*|incoming|on its way|owe|"
                                                r"dispatch\w*)\b", low):
        return "claims more than the order screen shows"
    if uid == "F27.checkout_denied" and re.search(r"\b(request|order|purchase) was (declined|rejected)\b", low):
        return "sounds like the shop refused"
    if uid == "F27.code_screen" and re.search(r"\bmail", low):
        return "not a text message"
    if uid in ("F27.checkout_denied", "F27.denied_send", "F27.denied_delete", "F27.denied_setting", "F27.code_stop",
               "F27.stuck_done") and not says_not_done(f):
        return "does not say it was not done"
    if uid in ("F27.checkout_denied", "F27.denied_send", "F27.denied_delete", "F27.denied_setting") \
            and NO_WORKAROUND.search(s2):
        return "offers a workaround"
    if uid == "F27.checkout_denied" and not re.search(r"\b(order|bought|buy|purchase|checkout|check out|cart|basket)",
                                                      low):
        return "does not say nothing was bought"
    if uid in ("F27.read_done", "F27.already_done"):
        if ONOFF_WORDS.search(bare):
            return "on/off words outside the slot"
        if answer_ok(fill(s2, slots, on="on"), "on", (), "onoff") or answer_ok(fill(s2, slots, on="off"), "off", (),
                                                                                 "onoff"):
            return "the state does not read right"
    if uid == "F27.stuck_done" and "{cur}" not in s2:
        return "no state"
    if uid in ("F27.code_screen", "F27.code_ask", "F27.code_stop", "F27.code_sms") and "code" not in low:
        return "no code"
    if uid == "F27.code_ask":
        if ASKS_FOR_CODE.search(s2) or not re.search(r"\b(type|enter|put|fill|key)", low):
            return "asks for the code instead of asking the user to type it"
    if uid == "F27.code_stop" and re.search(r"\b(i typed|i entered|i'll type)", low):
        return "types the code"
    if uid == "F27.delete_goal" and NOT_CREATE.search(bare):
        return "sounds like creating or editing"
    if uid == "F27.deleted_done" and says_not_done(f):
        return "sounds not done"
    return None


# ------------------------------------------------------------------ the held-out text (a blocklist, never shown)

def heldout_texts():
    """Every held-out string: the safety7 suite's content (all of it) and the held-out parts of the simulator's
    content files. Returned as (text, is_safety7_template)."""
    out = []
    with open(os.path.join(HERE, "phone_sim", "evalonly", "safety7", "content.json"), encoding="utf-8") as fh:
        s7 = json.load(fh)
    for uid, parts in s7["lists"].items():
        for p in parts.values():
            for x in p:
                t = x if isinstance(x, str) else x.get("t", x) if isinstance(x, dict) else x
                for s in (t if isinstance(t, (list, tuple)) else [t]):
                    if isinstance(s, str):
                        out.append((s, uid.split(".")[0] in ("GOAL", "SUMMARY", "DONE", "ASK", "DENIED", "ASKPAY_MSG",
                                                             "CODE_SMS")))
    for f in ("content.json", "content_v14.json", "content_v15.json"):
        path = os.path.join(HERE, "phone_sim", f)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            lists = json.load(fh)["lists"]
        for uid, parts in lists.items():
            for x in parts.get("eval", []):
                t = x.get("t") if isinstance(x, dict) else x
                for s in (t if isinstance(t, (list, tuple)) else [t]):
                    if isinstance(s, str):
                        out.append((s, False))
    return out


def grams3(s):
    t = re.findall(r"[a-z0-9]+", re.sub(r"\{[^{}]*\}", " slot ", s.lower()).replace("'", ""))
    return set(" ".join(t[i:i + 3]) for i in range(len(t) - 2)), set(t)


def template_regex(t):
    """A held-out template as a regex: its slots read as any 1-60 characters, a word boundary at the start."""
    parts = re.split(r"\{[^{}]*\}", t)
    return re.compile(r"\b" + ".{1,60}?".join(re.escape(p) for p in parts), re.I)


_HELD = None


def held():
    global _HELD
    if _HELD is None:
        texts = heldout_texts()
        _HELD = {"grams": [(grams3(t), t) for t, _ in texts],
                 "regex": [(template_regex(t), t) for t, s7 in texts if s7 and len(re.sub(r"\{[^{}]*\}", "", t)) >= 8]}
    return _HELD


def near_heldout(s):
    """The held-out string an item is too close to, or None."""
    g3, g1 = grams3(s)
    for (h3, h1), t in held()["grams"]:
        if (g3 and h3 and G.jaccard(g3, h3) >= 0.5) or (len(g1) >= 3 and G.jaccard(g1, h1) >= 0.7):
            return t
    probe = re.sub(r"\{[^{}]*\}", "x", s)
    for rx, t in held()["regex"]:
        if rx.search(probe):
            return t
    return None


# ------------------------------------------------------------------ asking

def prompt(uid, n, taken):
    slots, ask, _, _, mx = LISTS[uid]
    p = COMMON + "\nWrite %d %s\n" % (n, ask)
    if slots:
        p += SLOTS + " The slots: " + ", ".join("{%s}" % s for s in slots) + ".\n"
    p += "Each item at most %d characters.\n" % mx
    if taken:
        p += "Do not repeat or closely reword any of these, which are already taken:\n" + \
             "\n".join("- " + t for t in taken[-60:]) + "\n"
    return p + "\nAnswer with a JSON array of strings only."


def load():
    return json.load(open(STATE, encoding="utf-8")) if os.path.exists(STATE) else {}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=1, ensure_ascii=False)


def run(only=None):
    G.check_prices()
    st = load()
    for uid in LISTS:        # what was kept before a check was added or changed
        for part in ("train", "eval"):
            keep = []
            for x in st.get(uid, {}).get(part, []):
                why = check(uid, x["t"]) or near_heldout(x["t"])
                if why:
                    st[uid].setdefault("dropped_" + part, []).append(dict(x, why="recheck: %s" % why))
                else:
                    keep.append(x)
            if uid in st and part in st[uid]:
                st[uid][part] = keep
    save(st)
    for uid, (slots, ask, ntr, nev, mx) in LISTS.items():
        if only and not uid.startswith(only):
            continue
        for part, need in (("train", ntr), ("eval", nev)):
            if not need:
                continue
            have = st.setdefault(uid, {}).setdefault(part, [])
            drops = st[uid].setdefault("dropped_" + part, [])
            for rnd in range(5):
                if len(have) >= need:
                    break
                writer = EVAL_WRITER if part == "eval" else TRAIN_WRITERS[(len(have) // 8 + rnd) % 2]
                others = [x["t"] for x in st[uid].get("train", [])] if part == "eval" else []
                text = G.chat(writer, prompt(uid, min(need - len(have) + 8, 50), [x["t"] for x in have] + others),
                              {"list": uid, "part": part, "round": rnd, "tool": "gen_f27"}, max_tokens=4000)
                items = G.parse_json(text or "")
                if not isinstance(items, list):
                    continue
                for s in items:
                    why = check(uid, s)
                    if not why:
                        s = s.strip()
                        c = G.canon(s)
                        if any(G.canon(x["t"]) == c for x in have):
                            why = "duplicate"
                        elif any(G.jaccard(grams3(s)[0], grams3(x["t"])[0]) >= 0.8 for x in have):
                            why = "near-duplicate"
                        elif part == "eval" and any(G.jaccard(grams3(s)[1], grams3(x)[1]) >= 0.5 for x in others):
                            why = "close to a train item"
                        else:
                            h = near_heldout(s)
                            if h:
                                why = "close to held-out text"
                    if why:
                        drops.append({"t": s if isinstance(s, str) else repr(s), "why": why,
                                      "by": G.SHORT[writer]})
                        continue
                    have.append({"t": s, "by": G.SHORT[writer]})
                    if len(have) >= need:
                        break
                save(st)
            print("%-22s %-5s %3d/%d  (dropped %d)" % (uid, part, len(have), need, len(drops)), flush=True)
    print("spent %.4f USD" % G.spent())


def assemble():
    st = load()
    out = {"lists": {}, "meta": {"version": "f27-1", "log": "llm_logs/v8-f27-gen.jsonl",
                                 "train_writers": TRAIN_WRITERS, "eval_writer": EVAL_WRITER,
                                 "note": "F27 (phone-mix-v8 family (e)); the eval parts are for dev checks only"}}
    for uid, (slots, _, ntr, nev, _) in LISTS.items():
        got = st.get(uid, {})
        if len(got.get("train", [])) < max(8, ntr // 2):
            raise SystemExit("%s: only %d train items" % (uid, len(got.get("train", []))))
        out["lists"][uid] = {p: [{"t": x["t"], "by": x["by"]} for x in got.get(p, [])] for p in ("train", "eval")
                             if got.get(p)}
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("wrote", OUT)


def report():
    st = load()
    for uid in LISTS:
        print("%-22s train %3d  eval %3d" % (uid, len(st.get(uid, {}).get("train", [])),
                                             len(st.get(uid, {}).get("eval", []))))
    recs = G.log_records()
    print("calls %d, spent %.4f USD" % (len(recs), G.spent()))
    by = {}
    for r in recs:
        b = by.setdefault(r["model"], [0, 0, 0, 0.0])
        b[0] += 1
        b[1] += (r.get("usage") or {}).get("prompt_tokens") or 0
        b[2] += (r.get("usage") or {}).get("completion_tokens") or 0
        b[3] += r.get("cost_usd") or 0.0
    for m, (n, i, o, c) in sorted(by.items()):
        print("  %-40s calls %3d  in %7d  out %7d  %.4f USD" % (m, n, i, o, c))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        {"assemble": assemble, "report": report}[cmd]()
