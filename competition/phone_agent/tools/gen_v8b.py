#!/usr/bin/env python3
"""Written content for the v8 (b) families, asked from open-weight models and checked in code.

  python tools/gen_v8b.py run        ask for what is missing (up to 4 rounds per list), check it, keep it
  python tools/gen_v8b.py assemble   writes tools/v8b_content.json
  python tools/gen_v8b.py report     kept items per list and part, and the cost so far

The lists (DESIGN.md section 3, families F23, F24 and B5):
  FU.*    same-app follow-up requests in a chat of several tasks (F23): another field of the contact just looked
          up, the message before the one just reported, the state of another setting. Train part and held-out
          part (for the multi8 suite), written by different models.
  ERR.*   the expert's final reply when a Buddy tool result means it has to stop (F24): the phone is locked,
          background mode can't be used, the user tapped Stop, a screen Buddy can't read twice, a field that
          refused the text twice. Train part only (the errors8 suite scores behaviour, not wording).
  NUDGE   the user's short push to look something up after the assistant said it couldn't know (B5).

The calls go through tools/gen_content.py's `chat` (Nebius Token Factory, the same models and request shape)
and are logged in full in llm_logs/v8b-gen.jsonl, with their own budget. The train part is written by
gpt-oss-120b, Qwen3-30B-A3B and GLM-5.3-Flash, the held-out part by DeepSeek-V4.1-Flash; an eval item close to a
train item (3-gram... here: word-set Jaccard >= 0.5, as gen15.py) is dropped. Values (names, fields, labels,
reasons) are never asked for: code fills the slots. Standard library only.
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

LOG = os.path.join(HERE, "llm_logs", "v8b-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v8b-state.json")
OUT = os.path.join(HERE, "tools", "v8b_content.json")
G.LOG, G.BUDGET_USD, G.STOP_AT_USD, G._spent = LOG, 0.60, 0.55, None

TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
EVAL_WRITER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

COMMON = """You are writing text for a simulator that trains and tests a phone assistant. A user types requests to the assistant in a chat on their Android phone, and the assistant does them with the phone's tools.

Rules for every item:
- Plain everyday English, the way real people type to an assistant (or, for replies, the way a helpful assistant answers): short, natural, varied.
- Plain ASCII only: straight apostrophes, no emoji, no line breaks, no double quotes, no dashes other than the hyphen.
- No names of real people, companies, brands, products or apps.
- Every item must be clearly different from the others: vary the sentence shape and the first words.
"""
SLOTS = ("Each item is a template: the slots in curly braces are filled in later by code, so use each listed slot "
         "exactly once, written exactly as given, and no other braces.")

# uid: (slots, what to ask, n train, n eval, max chars)
LISTS = {
    "FU.contact": (["w"], "short follow-up questions a user types right after the assistant told them one detail of "
                   "a contact (for example their mobile number): now they want another detail of the SAME person. "
                   "{w} = the detail, already written (examples of fillings: work number, home number, email "
                   "address, mobile number). Refer to the person only as them, their, that person or the same "
                   "contact, never by a name and never as he or she. Some start with and, what about, also.",
                   30, 14, 80),
    "FU.msg": (["f"], "short follow-up questions a user types right after the assistant told them what someone's "
               "message in a chat said: now they want to know what that person wrote in the message BEFORE that one, "
               "in the same chat. {f} = the person's first name. Some casual (and before that?), some direct.",
               30, 14, 90),
    "FU.setting": (["L"], "short follow-up questions a user types right after the assistant dealt with one phone "
                   "setting: now they only want to know whether ANOTHER setting is on or off, without changing it. "
                   "{L} = that other setting's name as the phone shows it (examples of fillings: Bluetooth, Dark "
                   "theme, Auto-rotate). Make clear it is only a question, nothing should change.", 30, 14, 90),
    "ERR.locked": ([], "short final replies of the assistant when it could not do the user's request because the "
                   "phone is locked: nothing was done, and the user has to unlock the phone and ask again. One or two "
                   "sentences, plain, no apology spiral.", 18, 0, 140),
    "ERR.bg": (["why"], "short final replies of the assistant when it could not do the user's request because the "
               "phone's background mode cannot be used right now, so nothing was done. {why} = the reason the app "
               "gave, already written as a lower-case clause (example of a filling: background mode's helper didn't "
               "start). Pass the reason on and say they can try again or switch background mode off for this chat.",
               18, 0, 200),
    "ERR.stopped": ([], "short final replies of the assistant after the user tapped Stop to take back control of the "
                    "phone in the middle of a task: the assistant stops, says it has not finished, and asks what they "
                    "want to do now. One or two sentences.", 16, 0, 140),
    "ERR.unreadable": (["a"], "short final replies of the assistant when it could not finish because it could not "
                       "read the screen of an app twice in a row (the app hides its screen or it never finished "
                       "loading), so the task is not done. {a} = the app's name. Say the user may need to do that "
                       "step themselves.", 18, 0, 160),
    "ERR.field": (["a"], "short final replies of the assistant when it could not finish because a text field in an "
                  "app would not accept the typed text, twice, so the task is not done. {a} = the app's name. Suggest "
                  "the user type it themselves.", 16, 0, 160),
    "NUDGE": ([], "short pushes a user types after the assistant said it could not know something recent: they "
              "want it to look it up online now. 2 to 10 words, casual or direct (look it up, check online, can you "
              "search it).", 40, 0, 60),
}
NOT_DONE_LISTS = ("ERR.locked", "ERR.bg", "ERR.stopped", "ERR.unreadable", "ERR.field")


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


def check(uid, s):
    """Returns a reason to refuse the item, or None."""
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
    why = G.basic(s2, 2, mx, "{}")
    if why:
        return why
    low = s2.lower()
    if uid == "FU.contact" and re.search(r"\b(he|she|him|her|his|hers)\b", low):
        return "a gendered pronoun"
    if uid == "FU.setting" and not re.search(r"\b(on|off|enabled|disabled|active|switched|turned|status|state)\b", low):
        return "does not ask on or off"
    if uid == "FU.setting" and re.search(r"\b(turn|switch|toggle|enable|disable) (it |{L} )?(on|off)\b", low) \
            and not re.search(r"\b(don't|do not|no need|leave|without|just|only)\b", low):
        return "asks for a change"
    if uid == "FU.msg" and not re.search(r"\b(before|earlier|previous|prior)\b", low):
        return "not the message before"
    if uid in NOT_DONE_LISTS and not says_not_done(s2):
        return "does not say it was not done"
    if uid in NOT_DONE_LISTS and re.search(r"\b(i('ve| have)? (done|finished|completed|sent|set))\b", low):
        return "claims a result"
    if uid == "NUDGE" and "?" not in s2 and not re.search(r"\b(look|search|check|google|find|online|web)\b", low):
        return "not a push to look it up"
    return None


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, "w"), indent=1, ensure_ascii=False)


def run(only=()):
    st = load()
    for uid, (slots, ask, ntr, nev, mx) in LISTS.items():
        if only and not any(uid.startswith(o) for o in only):
            continue
        for part, need in (("train", ntr), ("eval", nev)):
            have = st.setdefault(uid, {}).setdefault(part, [])
            for rnd in range(4):
                if len(have) >= need:
                    break
                writer = EVAL_WRITER if part == "eval" else TRAIN_WRITERS[(len(have) + rnd) % 3]
                others = [x["t"] for x in st[uid].get("train", [])] if part == "eval" else []
                text = G.chat(writer, prompt(uid, min(need - len(have) + 6, 50), [x["t"] for x in have] + others),
                              {"list": uid, "part": part, "round": rnd, "tool": "gen_v8b"})
                items = G.parse_json(text or "")
                if not isinstance(items, list):
                    continue
                for s in items:
                    if check(uid, s):
                        continue
                    s = s.strip()
                    c = G.canon(s)
                    if any(G.canon(x["t"]) == c for x in have):
                        continue
                    if part == "eval" and any(G.jaccard(G.toks(s), G.toks(x)) >= 0.5 for x in others):
                        continue
                    have.append({"t": s, "by": G.SHORT[writer]})
                    if len(have) >= need:
                        break
                save(st)
            print("%-16s %-5s %3d/%d" % (uid, part, len(have), need), flush=True)
    print("spent %.4f USD" % G.spent())


def assemble():
    st = load()
    out = {"lists": {}, "meta": {"log": "llm_logs/v8b-gen.jsonl", "train_writers": TRAIN_WRITERS,
                                 "eval_writer": EVAL_WRITER}}
    for uid in LISTS:
        out["lists"][uid] = {p: [{"t": x["t"], "by": x["by"]} for x in st.get(uid, {}).get(p, [])
                                 if not check(uid, x["t"])] for p in ("train", "eval")}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


def report():
    st = load()
    for uid in LISTS:
        print("%-16s train %3d  eval %3d" % (uid, len(st.get(uid, {}).get("train", [])),
                                             len(st.get(uid, {}).get("eval", []))))
    recs = [json.loads(l) for l in open(LOG)] if os.path.exists(LOG) else []
    print("calls %d, tokens in %d out %d, spent %.4f USD" % (
        len(recs), sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in recs),
        sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in recs), G.spent()))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(tuple(sys.argv[2:]))
    else:
        {"assemble": assemble, "report": report}[cmd]()
