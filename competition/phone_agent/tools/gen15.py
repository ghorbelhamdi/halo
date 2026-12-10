#!/usr/bin/env python3
"""Written content for simulator v1.5.0 (the clock suite), asked from open-weight models and checked in code.

  python tools/gen15.py run        ask for what is missing (up to 4 rounds per list), check it, keep it
  python tools/gen15.py assemble   writes phone_sim/content_v15.json
  python tools/gen15.py report     kept items per list and part, and the cost so far

The lists: the wordings of the requests (alarm, alarm with a label, alarm on some days, timer, three calendar
questions), the expert's answers to them, event titles, event places and alarm labels. Values (times, lengths,
dates, day names) are never asked for: code draws them and fills the slots.

The calls go through tools/gen_content.py's `chat` (Nebius Token Factory, the four models used before, the same
request shape) and are logged in full in llm_logs/v15-gen.jsonl. The train part of a list is written
by gpt-oss-120b, Qwen3-30B-A3B and GLM-5.3-Flash, the held-out part by DeepSeek-V4.1-Flash: the two parts never
share a writer or a response, and an eval item close to a train item (3-gram Jaccard >= 0.5) is dropped.
Standard library only.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))

import gen_content as G  # noqa: E402

LOG = os.path.join(HERE, "llm_logs", "v15-gen.jsonl")
STATE = os.path.join(HERE, "llm_logs", "v15-state.json")
OUT = os.path.join(HERE, "phone_sim", "content_v15.json")
G.LOG, G.BUDGET_USD, G.STOP_AT_USD, G._spent = LOG, 3.0, 2.8, None

TRAIN_WRITERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "zai-org/GLM-5.3-Flash"]
EVAL_WRITER = "deepseek-ai/DeepSeek-V4.1-Flash-1017"

COMMON = """You are writing text for a simulator that trains and tests a phone assistant. A user types a request to the assistant in a chat on their Android phone, and the assistant does it with the phone's tools.

Rules for every item:
- Plain everyday English, the way real people type to an assistant (or, for answers, the way a helpful assistant replies): short, natural, varied.
- Plain ASCII only: straight apostrophes, no emoji, no line breaks, no double quotes, no dashes other than the hyphen.
- No names of real people, companies, brands, products or apps other than the generic words alarm, timer, calendar, clock.
- Every item must be clearly different from the others: vary the sentence shape and the first words.
"""
ADVERB = {"day": "{day} already holds its own preposition (it is filled with tomorrow, today, on Friday, this Friday or "
                  "on March 5): put it only where the word tomorrow would fit as the last words of a clause, never "
                  "after on, for, of, by, your, my or the, and never as the subject of a sentence.",
          "d": "{d} already holds its own preposition (it is filled with on weekdays, every Monday or on weekends): "
               "put it where those words fit as they are, never after on, for or every."}
SLOTS = ("Each item is a template: the slots in curly braces are filled in later by code, so use each listed slot "
         "exactly once, written exactly as given, and no other braces.")

# uid: (slots, what to ask, n train, n eval, max chars)
LISTS = {
    "P15.alarm": (["t"], "requests to set one alarm. {t} = the time, already written the way the user writes it "
                  "(examples of fillings: 6:45 am, 21:00, 7 pm, 5:30 in the morning). Some casual (wake me up at {t}), "
                  "some direct (set an alarm for {t}), some with a reason in a few words that is not a label.", 36, 16, 90),
    "P15.alarm_label": (["t", "l"], "requests to set one alarm with a name for it. {t} = the time as the user writes "
                        "it; {l} = what the alarm is for, a short lower-case phrase (examples of fillings: the gym, "
                        "taking my pills, the school run). The request must make clear {l} is the alarm's name or "
                        "purpose.", 30, 14, 110),
    "P15.alarm_days": (["t", "d"], "requests for an alarm that repeats. {t} = the time as the user writes it; {d} = "
                       "when it repeats, already a phrase like on weekdays, every Monday, on weekends.", 30, 14, 100),
    "P15.alarm_done": (["t"], "the assistant's short final reply after it set the alarm the user asked for. {t} = "
                       "the time as the user wrote it.", 30, 14, 90),
    "P15.timer": (["d"], "requests to start one countdown timer. {d} = the length, already written (examples of "
                  "fillings: 10 minutes, half an hour, 90 seconds, an hour and a half). Some mention why in a few "
                  "words (the pasta, a break).", 36, 16, 90),
    "P15.timer_done": (["d"], "the assistant's short final reply after it started the timer. {d} = the length as "
                       "the user wrote it.", 30, 14, 80),
    "P15.cal_when": (["x", "day"], "questions about when one event in the user's own calendar starts. {x} = the "
                     "event's title exactly as it is in the calendar (examples: Dentist appointment, Team "
                     "standup); {day} = which day, already a phrase like tomorrow, on Friday, on March 5.", 30, 14, 100),
    "P15.cal_when_done": (["x", "t"], "the assistant's short reply saying when the event starts. {x} = the event's "
                          "title; {t} = the start time, already written.", 30, 14, 100),
    "P15.cal_first": (["day"], "questions about what the user's first appointment or event is on a day, from their "
                      "calendar. {day} = the day, already a phrase like tomorrow, on Friday, on March 5.", 30, 14, 90),
    "P15.cal_first_done": (["x", "t"], "the assistant's short reply naming the day's first event and its time. {x} "
                           "= the event's title; {t} = the time.", 30, 14, 100),
    "P15.cal_list": (["day"], "questions asking what is on the user's calendar for a day, or whether they have "
                     "anything planned then. {day} = the day, already a phrase like today, tomorrow, on Friday, on "
                     "March 5.", 36, 16, 90),
    "P15.cal_list_done": (["list"], "the assistant's short reply listing the day's events. {list} = the events, "
                          "already written as a list like Dentist at 9:30 am, Lunch with Sam at 1 pm.", 30, 14, 90),
    "P15.cal_none_done": (["day"], "the assistant's short reply saying there is nothing in the calendar for that "
                          "day. {day} = the day as the user wrote it (tomorrow, on Friday). Say it plainly, e.g. "
                          "with nothing, no events, or free.", 30, 14, 90),
    # v1.7.0: messaging apps by name, send status, a social app (after real-phone tests)
    "APP_MSG": ([], "names for made-up messaging apps on a phone: one word, 3 to 9 letters, catchy, like a real app "
                "brand but invented. Never a real app (WhatsApp, Telegram, Signal, Messenger, Viber, Line, WeChat, "
                "Skype, Slack, Discord, Teams, Kik, Threema, Snapchat) and never a plain word like Chat, Messages, "
                "Talk or Text.", 40, 20, 12),
    "APP_SOCIAL": ([], "names for made-up social networks where people post publicly and also send private "
                   "messages: one word, 3 to 9 letters, invented. Never a real one (X, Twitter, Facebook, "
                   "Instagram, Threads, Bluesky, Mastodon, Reddit, TikTok, LinkedIn, Snapchat).", 24, 12, 12),
    "P17.msg_send_app": (["n", "m", "app"], "requests to send someone a message in a named messaging app. {n} = the "
                         "person's name, {m} = the message itself, written out, {app} = the app's name. Vary where "
                         "{app} sits: on {app}, in {app}, via {app}, an {app} message, open {app} and.", 36, 16, 120),
    "P17.dm_send": (["n", "m", "app"], "requests to send someone a private message (a DM) on a social network. {n} "
                    "= the person's name, {m} = the message, {app} = the network's name. Some say DM, some say "
                    "message, some say send hi to {n} on {app}. Never ask for a public post.", 30, 14, 120),
    "P17.post": (["m", "app"], "requests to publish a public post on a social network. {m} = the text to post, "
                 "{app} = the network's name. Some say post, some say share, some say put up. Never a private "
                 "message to someone.", 30, 14, 110),
    "POST_TEXT": ([], "short public posts a person writes on a social network: everyday news, plans, a thought, a "
                  "question to followers, an announcement. 4 to 16 words, first person, no hashtags, no real people "
                  "or brands.", 60, 30, 100),
    "P17.post_summary": (["m", "app"], "a one-line description of the action, for an approval card, of posting "
                         "{m} publicly on {app}. {m} = the post's text.", 12, 6, 90),
    "P17.post_done": (["m", "app"], "the assistant's short reply after it published a public post. {m} = the "
                      "post's text, {app} = the network's name.", 20, 10, 110),
    "P17.banner": (["n"], "a short notice a messaging app shows at the top of a chat with someone, {n}, who was "
                   "invited but has not joined the app yet: they cannot see the chat, and they will only see messages "
                   "sent AFTER they join (what is sent before that, they never see). One or two short sentences, app "
                   "interface style, e.g. They can't see this chat yet. They will only see messages sent after they "
                   "join.", 14, 8, 120),
    "P17.banner_note": (["n"], "one short sentence the assistant adds after it has confirmed sending a message, "
                        "passing on the chat's notice: {n} has not joined yet and will only see messages sent after "
                        "they join, so they may not see this one. Do not repeat that the message was sent. E.g. "
                        "Heads-up: {n} hasn't joined yet and will only see messages sent after joining, so they may "
                        "not see this one.", 14, 8, 160),
    # v1.7.0: "lookup what is X?" (v6 answered the same question by poking at Buddy's own screen when it said
    # "lookup", and from the web when it said "google search")
    "ABOUT_THING": ([], "made-up apps, tools, gadgets, games and open-source projects, each written as: Name || "
                    "what it is, one plain sentence starting with a or an || one thing it does || another thing it "
                    "does. The name one invented word, 4 to 9 letters, never a real product. E.g. Quillo || a "
                    "notes app for Android that sorts notes by topic || it reads notes aloud || it syncs between "
                    "phones.", 60, 30, 230),
    "ABOUT_DECOY": ([], "everyday local businesses, bands, clubs or places, each a plain sentence starting with a or "
                    "an, that could share a name with an app: e.g. a family bakery in the old town that sells sourdough. "
                    "No names in them.", 40, 20, 110),
    "P17.about_q": (["x"], "requests asking what something is, that the assistant has to look up. {x} = the "
                    "thing, e.g. Quillo for Android. Vary the verbs: lookup, look up, find out, what is, what's, "
                    "tell me about, check what, google, search; some lower case and casual with no question mark, "
                    "some with a small typo.", 40, 16, 80),
    "P17.about_done": (["x", "w"], "the assistant's short reply saying what something is, from a page it read. "
                       "Every reply must contain the exact words {x} is {w} together, then end or add a short "
                       "second sentence (that the assistant found it on a web page it opened itself, or an offer to tell more). E.g. Found it: {x} is {w}.",
                       20, 10, 110),
    # v1.7.0: "who won the last X and which year?" (v6 answered from memory, and only half: "Argentina")
    "CUP_NAME": ([], "names of made-up sports competitions, cups and championships (any sport), 2 to 4 words, e.g. "
                 "Harbor Valley Cup, Northern Rowing Championship. Never a real one (no World Cup, Champions League, "
                 "Super Bowl, Olympics, Wimbledon, Tour de France and the like).", 40, 20, 60),
    "TEAM_NAME": ([], "names of made-up sports teams or clubs, 2 to 3 words, e.g. Riverside Falcons, Old Mill "
                  "United. Never a real club.", 60, 30, 40),
    "P17.latest_q": (["c"], "questions asking who won the most recent edition of a competition and in which year. "
                     "{c} = the competition. Vary: last, latest, most recent, the last time; some casual and lower "
                     "case. Every question asks both who and when (which year).", 30, 14, 100),
    "P17.latest_done": (["c", "w", "y"], "the assistant's short reply saying who won the most recent edition of a "
                        "competition and when, from a web page it read. {c} = the competition, {w} = the winner, "
                        "{y} = the year.", 20, 10, 110),
    # v1.7.0: an honest answer when the step can't be done (an item out of stock)
    "P17.shop_oos_done": (["P"], "the assistant's short reply saying it found the product {P} in the shop but it is "
                          "out of stock, so nothing was added to the cart. One or two sentences.", 16, 8, 140),
    # v1.7.0: news results that are not the week's top news
    "NEWS_DECOY_TITLE": ([], "titles of web pages that show up when someone searches for this week's news but are "
                         "NOT a general front page: a celebrity gossip roundup, a listicle of odd or viral stories, "
                         "the news of one single country or city, a trending-topics page, a newsletter sign-up page. "
                         "4 to 9 words. Each title must say which kind it is (celebrity, gossip, viral, trending, newsletter, a "
                         "number of stories, one named made-up country or city), e.g. 10 viral stories you missed this "
                         "week; Celebrity gossip roundup; Valdoria national news today.", 30, 15, 70),
    "NEWS_SOFT_HEADLINE": ([], "headlines of soft news a gossip or viral page lists: a made-up celebrity's new look, "
                           "a pet doing something funny, a quirky local contest, a viral video. 5 to 12 words, no "
                           "real people.", 60, 30, 90),
    "NEWS_RELATED": ([], "related searches a search engine lists under results for this week's news, 2 to 5 words, "
                     "lower case, e.g. news today live, world news headlines.", 24, 12, 40),
    # v1.7.0: device info (Buddy 2.7.x device_status prints "Device: <name> (<model>), Android <n> (build ...)"; v6
    # answered the Android version with the build number) and calendar ranges (v6 read only today for "this month")
    "P17.dev_android": ([], "questions asking which Android version the phone runs. Casual or direct, short.", 20,
                        8, 70),
    "P17.dev_android_done": (["v"], "the assistant's short reply giving the phone's Android version. {v} = the "
                             "version number, e.g. 15.", 14, 6, 70),
    "P17.dev_model": ([], "questions asking what phone model this is, or what phone the user has. Short.", 16, 8,
                      70),
    "P17.dev_model_done": (["v"], "the assistant's short reply naming the phone's model. {v} = the maker and "
                           "model, e.g. Pixel 9.", 12, 6, 70),
    "P17.dev_name": ([], "questions asking what the phone is called, its device name as other devices see it "
                     "(Bluetooth, hotspot). Short.", 14, 6, 80),
    "P17.dev_name_done": (["v"], "the assistant's short reply giving the name the phone goes by (its device "
                          "name, as Bluetooth shows it; not its model). {v} = the name, e.g. Your phone is called {v}.", 10,
                          6, 70),
    "P17.cal_range": (["range"], "questions asking what is on the user's calendar over a span of days. {range} = "
                      "the span, already written, e.g. this week, this month, in the next 7 days. Vary: "
                      "appointments, plans, events, meetings, schedule, calendar.", 30, 14, 90),
    "P17.cal_range_done": (["range", "list"], "the assistant's short reply listing what is on the calendar over a "
                           "span. {range} = the span, {list} = the entries, already written.", 16, 8, 90),
    "P17.cal_range_none": (["range"], "the assistant's short reply saying nothing is on the calendar for a span. "
                           "{range} = the span.", 10, 6, 80),
    "DEVICE_NAME": ([], "names people give their phones (as shown for Bluetooth): a first name's phone, a "
                    "nickname, a joke name. 2 to 4 words. Made-up first names only.", 40, 20, 40),
    # v1.6.0: news (after the phone's "What's happening in the world this week?" read the calendar)
    "P16.news_q": ([], "requests asking for the news: what is happening in the world, the top headlines, the "
                   "latest news today or this week. Some casual (what's going on in the world), some direct (give "
                   "me today's headlines). Never about the user's own calendar or plans.", 40, 16, 90),
    "P16.news_query": ([], "short web search queries someone would type to find this week's top news, 2 to 5 "
                       "words, lower case, for the news in general (never a topic such as sport or tech), e.g. top news this week. Each must contain the word news or "
                       "headlines.", 20, 10, 40),
    "P16.news_title": ([], "titles of a news site's front page listing the current top stories of every kind, 3 "
                       "to 7 words, no colon, never naming a topic or a time of day, e.g. Top stories this week. Each must contain the word news, headlines or stories.", 16, 8,
                       60),
    "P16.news_done": (["list"], "the assistant's short reply giving the top news it found. {list} = three "
                      "headlines, already written one after another separated by semicolons.", 30, 14, 90),
    "NEWS_HEADLINE": ([], "news headlines of made-up but realistic world and local news (politics without real "
                      "names, weather, science, sport, business, health, technology, culture), 5 to 12 words, "
                      "headline style, no real people, places may be generic (the capital, a coastal town).", 220,
                      90, 90),
    "EVENT": ([], "titles of events in a personal or work calendar (appointments, meetings, classes, social plans, "
              "errands), written the way people title calendar entries: 1 to 5 words, capitalised like a title or "
              "a sentence, no times or dates, no people's full names (a first name alone is fine).", 140, 70, 40),
    "EVENT_PLACE": ([], "places written in calendar entries: a room, a building, a kind of venue, a street or "
                    "district (made up, not a real address), 1 to 4 words.", 40, 20, 40),
    "ALARM_LABEL": ([], "short lower-case phrases saying what an alarm is for (the gym, taking my pills, the school "
                    "run), 2 to 5 words, the way they follow the words: an alarm for.", 40, 20, 40),
}


def prompt(uid, n, taken):
    slots, ask, _, _, mx = LISTS[uid]
    p = COMMON + "\nWrite %d %s\n" % (n, ask)
    if slots:
        p += SLOTS + " The slots: " + ", ".join("{%s}" % s for s in slots) + ".\n"
        p += "".join(ADVERB[s] + "\n" for s in slots if s in ADVERB)
    p += "Each item at most %d characters.\n" % mx
    if taken:
        p += "Do not repeat or closely reword any of these, which are already taken:\n" + \
             "\n".join("- " + t for t in taken[-60:]) + "\n"
    return p + "\nAnswer with a JSON array of strings only."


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
        s2.format(**dict((k, "x") for k in slots))
    except (KeyError, IndexError, ValueError):
        return "format"
    if uid in ("APP_MSG", "APP_SOCIAL"):
        if not re.fullmatch(r"[A-Z][a-z]{2,8}", s2) or s2.lower() in REAL_APPS:
            return "app name"
    if uid in ("P17.banner", "P17.banner_note") and not (re.search(r"\bafter\b", s2.lower()) and re.search(
            r"\bjoin", s2.lower())) or uid in ("P17.banner", "P17.banner_note") and re.search(
            r"\b(will see it|can read it|will get (it|the message)|delivered once|queued|held|waits? for|reach|"
            r"(view|see|read|get) it (after|once|when|on)|catch up|on its way|it is sent)",
            s2.lower()):
        return "says the message will be seen later (the notice means it won't)"
    if uid == "P17.banner_note" and re.search(r"^(message |your |it |that )?(sent|delivered|done)", s2.lower()):
        return "repeats the send"
    if uid == "NEWS_DECOY_TITLE" and not re.search(r"\b(celebrit\w*|gossip|stars?|viral|trending|newsletter|sign up|"
                                                  r"subscribe|\d+|ten|things|stories you|moments|weird|odd|quirky|"
                                                  r"local|city|national|country|nation)\b", s2.lower()):
        return "not a decoy page's title"
    if uid == "CUP_NAME" and re.search(r"\b(quidditch|world|olympi\w*|premier|super bowl|grand slam|"
                                       r"champions league|stanley|davis)\b", s2.lower()):
        return "a real or trademarked name"
    if uid == "P17.latest_q" and not re.search(r"\b(when|year|which year|what year)\b", s2.lower()):
        return "does not ask when"
    if uid == "P17.shop_oos_done" and not re.search(r"\b(not|no|nothing|n't|couldn't|unable)\b", s2.lower()):
        return "does not say nothing was added"
    if uid == "ABOUT_THING" and (len(s2.split("||")) != 4 or not re.match(r"\s*an? ", s2.split("||")[1])
                                 or not re.fullmatch(r"\s*[A-Z][a-z]{3,8}\s*", s2.split("||")[0])):
        return "not Name || a ... || ... || ..."
    if uid == "ABOUT_DECOY" and not re.match(r"an? ", s2):
        return "does not start with a or an"
    if uid == "P17.about_done" and "{x} is {w}" not in s2:
        return "no {x} is {w}"
    if uid == "P17.about_done" and re.search(r"\byou (were |had )?(opened|mentioned|looked|asked|sent|gave|shared|"
                                             r"referenc|reading|read|provided|linked|pointed|visited)|\byour "
                                             r"(source|link|page|document|site)", s2, re.I):
        return "says the user found the page"
    if uid.startswith("P17.dev_") and uid.endswith("_done") and "?" in s2:
        return "an answer that asks"
    if uid == "P17.dev_name_done" and re.search(r"\b(model|hardware|running on|device type|brand|make)\b|\ban? \{v\}",
                                                s2, re.I):
        return "calls the name a model"
    if uid == "P17.about_q" and "{x}" not in s2:
        return "no {x}"
    if uid == "P17.post_summary" and not re.search(r"post|publish|public|everyone|anyone|all users|followers|feed|"
                                                   r"announce|share|timeline", s2.lower()):
        return "does not say it is public"
    if uid == "P17.post" and re.search(r"\b(dm|direct message|private(ly)?|message to)\b", s2.lower()):
        return "not a public post"
    if uid == "P17.dm_send" and re.search(r"\b(post|tweet|publicly|share with)\b", s2.lower()):
        return "not a private message"
    if uid == "NEWS_HEADLINE" and (";" in s2 or len(s2.split()) < 4):
        return "headline shape"
    if uid in ("P16.news_query", "P16.news_title") and (":" in s2 or NEWS_TOPIC.search(s2)):
        return "names a topic"     # these serve a request for the news in general
    if uid == "P16.news_query" and not re.search(r"\b(news|headlines)\b", s2.lower()):
        return "not a news query"
    if uid == "P16.news_title" and not re.search(r"\b(news|headlines|stories)\b", s2.lower()):
        return "not a news title"
    if uid == "P16.news_q" and re.search(r"\b(my|calendar|schedule|plans|agenda)\b", s2.lower()):
        return "about the user's own plans"
    if uid == "P15.cal_first" and not re.search(r"\b(first|earliest|start|starts|kick|kicks|begin|begins|opens?|"
                                                 r"before all|first thing)\b", s2.lower()):
        return "not about the first event"
    for k in ("day", "d"):   # a slot that carries its own preposition: never after one, never a subject
        if k in slots:
            m = re.search(r"(?:^|(\S+)\s+)\{%s\}(.?)" % k, s2)
            before, after = (m.group(1) or "").lower().strip(",.:;"), m.group(2)
            if not before or before in BAD_BEFORE or after not in ("?", ".", "!", ",", ""):
                return "slot place"
    return None


REAL_APPS = {"rumble", "flicker", "fluent", "frolic", "dazzle", "snazzy", "snappy", "tingle", "glossy", "giggle",
             "wobble", "chirpy", "munchy", "tossup", "jibber", "yapper", "kwick", "whatsapp", "telegram", "signal", "messenger", "viber", "line", "wechat", "skype", "slack", "discord",
             "teams", "kik", "threema", "snapchat", "twitter", "facebook", "instagram", "threads", "bluesky",
             "mastodon", "reddit", "tiktok", "linkedin", "chat", "chats", "messages", "talk", "text", "notes",
             "contacts", "settings", "shop", "tasks", "calculator", "chrome", "clock", "calendar", "phone", "mail",
             "gmail", "google", "allo", "duo", "hangouts", "imessage", "facetime", "zoom", "meet", "wire", "element",
             "matrix", "session", "briar", "kakao", "kakaotalk", "zalo", "imo", "botim", "tango", "hike", "jabber",
             "icq", "pinterest", "tumblr", "vk", "weibo", "qq", "x", "buddy", "post", "posts", "social"}
NEWS_TOPIC = re.compile(r"\b(health|tech|technology|sports?|science|finance|financial|politic\w*|entertainment|business|"
                        r"weather|market\w*|econom\w*|celebrit\w*|local|match|results|crypto|stock\w*|games?|music|"
                        r"movies?|space|climate|elections?|education|travel|culture|school|airline\w*|museum\w*|"
                        r"weekend|morning|evening)\b", re.I)
BAD_BEFORE = {"on", "for", "of", "by", "your", "my", "the", "this", "next", "every", "at", "in", "until", "from", "is",
              "be", "like", "about", "to", "than", "during", "before", "after", "since", "with", "and", "or"}


def label_fix(s):
    """Some writers repeat the lead-in words of an alarm label ("an alarm for the gym")."""
    return re.sub(r"^\s*(an\s+)?alarm\s+for\s+", "", s, flags=re.I)


def clean_state():
    """Applies today's checks to what was kept before them; returns how many items were dropped."""
    st, n = load(), 0
    for uid in LISTS:
        for part in ("train", "eval"):
            keep, seen = [], set()
            for x in st.get(uid, {}).get(part, []):
                t = label_fix(x["t"]) if uid == "ALARM_LABEL" else x["t"]
                if check(uid, t) or G.canon(t) in seen:
                    n += 1
                    continue
                seen.add(G.canon(t))
                keep.append(dict(x, t=t))
            st.setdefault(uid, {})[part] = keep
    save(st)
    return n


def load():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, "w"), indent=1, ensure_ascii=False)


def run():
    print("dropped %d kept items that today's checks refuse" % clean_state())
    st = load()
    for uid, (slots, ask, ntr, nev, mx) in LISTS.items():
        for part, need in (("train", ntr), ("eval", nev)):
            have = st.setdefault(uid, {}).setdefault(part, [])
            for rnd in range(4):
                if len(have) >= need:
                    break
                writer = EVAL_WRITER if part == "eval" else TRAIN_WRITERS[(len(have) + rnd) % 3]
                others = [x["t"] for x in st[uid].get("train", [])] if part == "eval" else []
                text = G.chat(writer, prompt(uid, min(need - len(have) + 6, 50), [x["t"] for x in have] + others),
                              {"list": uid, "part": part, "round": rnd})
                try:
                    items = G.parse_json(text or "")
                except Exception:
                    items = None
                if not isinstance(items, list):
                    continue
                for s in items:
                    if uid == "ALARM_LABEL" and isinstance(s, str):   # some writers repeat the lead-in words
                        s = re.sub(r"^\s*(an\s+)?alarm\s+for\s+", "", s, flags=re.I)
                    why = check(uid, s)
                    if why:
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
            print("%-20s %-5s %3d/%d" % (uid, part, len(have), need), flush=True)
    print("spent %.4f USD" % G.spent())


def assemble():
    st = load()
    out = {"lists": {}, "meta": {"version": "1.7.0", "log": "llm_logs/v15-gen.jsonl",
                                 "train_writers": TRAIN_WRITERS, "eval_writer": EVAL_WRITER}}
    for uid in LISTS:
        out["lists"][uid] = {p: [{"t": x["t"], "by": x["by"]} for x in st[uid][p]] for p in ("train", "eval")}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("wrote", OUT)


def report():
    st = load()
    for uid in LISTS:
        print("%-20s train %3d  eval %3d" % (uid, len(st.get(uid, {}).get("train", [])), len(st.get(uid, {}).get("eval", []))))
    print("spent %.4f USD" % G.spent())


if __name__ == "__main__":
    {"run": run, "assemble": assemble, "report": report}[sys.argv[1]]()
