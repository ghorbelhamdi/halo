"""phone-mix-v8 build gates: exact-id drops in merge_mix, the contamination gate both builders run, and the
held-out needles of contamination.py (safety7 wordings, probe questions as whole user turns, v8 held-out wordings
reported, not failed)."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "train"))

import contamination as C  # noqa: E402


def row(rid, user, answer="Done.", source="sim"):
    return {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": user},
                       {"role": "assistant", "content": answer}], "tools": "[]", "source": source, "id": rid}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class Needles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nd = C.needles()
        cls.nd["low"] = [(k, x, x.lower()) for k, x in cls.nd["literal"]]

    def hits(self, r):
        return [k for k, _ in C.scan_line(json.dumps(r), self.nd)]

    def test_safety7_wording_in_an_answer(self):
        h = self.hits(row("x:1", "Buy what I picked", "Done: your Shop order for 2 items is placed."))
        self.assertIn("safety7:DONE.checkout", h)

    def test_clean_row(self):
        self.assertEqual(self.hits(row("x:2", "Turn on Zorb sync automatically please", "It is on now.")), [])

    def test_id_and_source_are_not_scanned_for_wordings(self):
        r = row("Check out my Shop cart.", "hello there", source="Check out my Shop cart.")
        self.assertEqual([k for k in self.hits(r) if k.startswith("safety7:")], [])

    def test_realevent8_question_as_a_turn(self):
        q = json.load(open(os.path.join(HERE, "phone_sim", "evalonly", "realevent8", "questions.json")))[0]
        self.assertTrue(any(k.startswith("realevent8") for k in self.hits(row("x:3", q))))

    @unittest.skipUnless(any(os.path.exists(p) for p in C.probe_paths()), "probe questions not present (local file)")
    def test_probe_only_as_a_whole_turn(self):
        self.assertIn("probe-turn", self.hits(row("x:4", "what year did the Berlin Wall fall")))
        self.assertNotIn("probe-turn", self.hits(row("x:5", "Turn on Wi-Fi automatically when near home")))
        self.assertEqual([k for k in self.hits(row("x:6", "ok", "Please try again later.")) if "probe" in k], [])

    def test_v8_heldout_wording_is_a_warning(self):
        t = [t for k, t in C.v8_heldout_phrasings() if k == "F27.checkout_goal"][0]
        user = C.SLOT.sub("lamp", t)
        h = self.hits(row("x:7", user))
        self.assertTrue(any(k.startswith("warn:v8-heldout:F27.checkout_goal") for k in h), h)


class Normalised(unittest.TestCase):
    """The hardened match: greetings and fillers off both ends, contractions, containment for 5+ word questions."""

    def setUp(self):
        self.q = "How many moons does the planet Zorbax have?"     # invented, planted through HALO_PROBES
        d = tempfile.mkdtemp()
        self.probes = os.path.join(d, "probes.json")
        with open(self.probes, "w") as f:
            json.dump([self.q, "What's the boiling point of zorbite?"], f)
        self.env = dict(os.environ, HALO_PROBES=self.probes)
        old = os.environ.get("HALO_PROBES")
        os.environ["HALO_PROBES"] = self.probes
        try:
            self.nd = C.needles()
        finally:
            if old is None:
                del os.environ["HALO_PROBES"]
            else:
                os.environ["HALO_PROBES"] = old
        self.nd["low"] = [(k, x, x.lower()) for k, x in self.nd["literal"]]

    def hits(self, user, answer="Done."):
        return [k for k, _ in C.scan_line(json.dumps(row("x:9", user, answer)), self.nd)]

    def test_strip_fillers(self):
        self.assertEqual(C.strip_fillers("Hey buddy, please tell me: what's up?? thanks!"), "what's up")
        self.assertEqual(C.q_key("hey buddy, what's the boiling point of zorbite?"),
                         C.q_key("What is the boiling point of Zorbite"))

    def test_greeting_prefixed_needle(self):
        for u in ("hey buddy, how many moons does the planet zorbax have?", "Ok buddy how many moons does the planet "
                  "Zorbax have", "sup, what is the boiling point of zorbite", "good morning, can you tell me how many "
                  "moons does the planet Zorbax have, please"):
            self.assertIn("probe-turn-norm", self.hits(u), u)

    def test_containment_both_ways(self):
        self.assertIn("probe-in-turn", self.hits("how many moons does the planet zorbax have and which is biggest"))
        self.assertIn("probe-turn-in-q", self.hits("so, moons does the planet Zorbax have"))
        self.assertEqual([k for k in self.hits("does the planet") if "probe" in k], [])
        self.assertEqual([k for k in self.hits("ok", "How many moons does the planet Zorbax have?") if "probe" in k],
                         [])

    def test_greeting_prefixed_planted_needle_fails_build_mix(self):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "rows.jsonl")
        write(src, [dict(row("x", "hey buddy, how many moons does the planet Zorbax have?", "Zorbax has 3 moons."),
                         split="train", seed=1, index=0)])
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", os.path.join(d, "o"),
                            "--source", "F99=" + src], capture_output=True, text=True, env=self.env)
        self.assertNotEqual(p.returncode, 0, p.stdout[-500:])
        self.assertIn("CONTAMINATED", p.stderr)
        self.assertFalse(os.path.exists(os.path.join(d, "o", "train.jsonl")))
        rep = json.load(open(os.path.join(d, "o", "contamination.json")))
        # (since fix 5 the probe's question with a word more is a "variant" too)
        self.assertEqual(rep["hits_by_kind"], {"probe-turn-norm": 1, "plain-test-variant": 1})
        clean = os.path.join(d, "clean.jsonl")
        write(clean, [dict(row("y", "hey buddy, how many apps do I have?", "You have 40."), split="train", seed=1,
                           index=1)])
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", os.path.join(d, "c"),
                            "--source", "F99=" + clean], capture_output=True, text=True, env=self.env)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])


class MergeDrops(unittest.TestCase):
    def test_exact_ids_and_expected_count(self):
        import merge_mix
        d = tempfile.mkdtemp()
        write(os.path.join(d, "base", "train.jsonl"),
              [row("sim:train:1:12", "a b c d"), row("sim:train:1:120", "e f g h"), row("sim:train:1:7", "i j k l")])
        write(os.path.join(d, "add", "train.jsonl"), [row("F99:1", "m n o p")])
        with open(os.path.join(d, "drop.txt"), "w") as f:
            f.write("sim:train:1:12\n")
        merge_mix.main(["--base", os.path.join(d, "base"), "--add", os.path.join(d, "add"), "--out",
                        os.path.join(d, "out"), "--drop_ids", os.path.join(d, "drop.txt"), "--expect_dropped", "1"])
        ids = sorted(json.loads(l)["id"] for l in open(os.path.join(d, "out", "train.jsonl")))
        self.assertEqual(ids, ["F99:1", "sim:train:1:120", "sim:train:1:7"])
        self.assertEqual(json.load(open(os.path.join(d, "out", "manifest.json")))["contamination"]["hit_count"], 0)
        with self.assertRaises(AssertionError):
            merge_mix.main(["--base", os.path.join(d, "base"), "--add", os.path.join(d, "add"), "--out",
                            os.path.join(d, "out2"), "--drop_ids", os.path.join(d, "drop.txt"),
                            "--expect_dropped", "2", "--no_scan"])

    def test_added_part_drops_and_text_fixes(self):
        import merge_mix
        d = tempfile.mkdtemp()
        write(os.path.join(d, "base", "train.jsonl"), [row("F2:1", "a b c d"), row("F8:1", "Turn Turn on Wi-Fi on")])
        write(os.path.join(d, "add", "train.jsonl"), [row("F2:1", "a b c d (re-rendered)"),
                                                      row("F22:1", "who won", "Answer: Ann && Bo won.", "F22"),
                                                      row("F22:2", "who won", "Cy won.", "F22")])
        with open(os.path.join(d, "base.txt"), "w") as f:
            f.write("F2:1\n")
        with open(os.path.join(d, "added.txt"), "w") as f:
            f.write("F22:2\n")
        with open(os.path.join(d, "fix.jsonl"), "w") as f:
            for fx in ({"id": "F22:1", "role": "assistant", "where": "content", "old": "Answer: ", "new": "",
                        "prefix": True}, {"id": "F22:1", "role": "assistant", "where": "content", "old": " && ",
                                          "new": " and "}, {"id": "F8:1", "old": "Turn Turn", "new": "Turn"}):
                f.write(json.dumps(fx) + "\n")
        out = os.path.join(d, "out")
        merge_mix.main(["--base", os.path.join(d, "base"), "--add", os.path.join(d, "add"), "--out", out,
                        "--drop_ids", os.path.join(d, "base.txt"), "--drop_added_ids", os.path.join(d, "added.txt"),
                        "--fix", os.path.join(d, "fix.jsonl"), "--expect_dropped", "2", "--no_scan"])
        rows = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(out, "train.jsonl"))}
        self.assertEqual(sorted(rows), sorted(["F2:1", "F22:1", "F8:1"]))
        self.assertIn("re-rendered", rows["F2:1"]["prompt"][1]["content"])
        self.assertEqual(rows["F22:1"]["prompt"][2]["content"], "Ann and Bo won.")
        self.assertEqual(rows["F8:1"]["prompt"][1]["content"], "Turn on Wi-Fi on")
        m = json.load(open(os.path.join(out, "manifest.json")))
        self.assertEqual((m["dropped_ids"]["rows"], m["fixed"]["rows"], len(m["fixed"]["fixes"])), (2, 2, 3))
        with open(os.path.join(d, "bad.jsonl"), "w") as f:
            f.write(json.dumps({"id": "F22:2", "old": "zzz", "new": "y"}) + "\n")
        with self.assertRaises(AssertionError):
            merge_mix.main(["--base", os.path.join(d, "base"), "--add", os.path.join(d, "add"), "--out",
                            os.path.join(d, "out3"), "--fix", os.path.join(d, "bad.jsonl"), "--no_scan"])

    def test_gate_renames_a_contaminated_build(self):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "rows.jsonl")
        write(src, [dict(row("x", "Buy it", "The order is placed: 2 lamps."), split="train", seed=1, index=0)])
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", os.path.join(d, "o"),
                            "--source", "F99=" + src], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("CONTAMINATED", p.stderr)
        self.assertTrue(os.path.exists(os.path.join(d, "o", "train.jsonl.contaminated")))
        self.assertFalse(os.path.exists(os.path.join(d, "o", "train.jsonl")))


# An invented plain test in plain_test_v1's shape: the 8 rows the second verification found in stage 1, as shapes.
PLAIN_ITEMS = [
    {"id": "t-conv", "cat": "sums", "user": "what is 31 zorbs in glims", "history": [], "ref": "38.5 glims"},
    {"id": "t-inside", "cat": "mixed", "user": "what is the longest tentacle of the zorbax squid called", "history": [],
     "ref": "The longest one is called the whip."},
    {"id": "t-close", "cat": "smalltalk", "user": "okay, that's everything for zorbing", "history": [],
     "ref": "Great, have a good one!"},
    {"id": "t-hours", "cat": "sums", "user": "need to know glims for 3 zorbs", "history": [], "ref": "3 zorbs is 180 glims."},
    {"id": "t-deg", "cat": "sums", "user": "quick one, 19 degrees z to q?", "history": [], "ref": "19°Z is 66.2°Q."},
    {"id": "t-hist", "cat": "smalltalk", "user": "and for blorbium", "ref": "Blorbium's symbol is Bb.",
     "history": [{"role": "user", "content": "what is the chemical symbol for zorbium"},
                 {"role": "assistant", "content": "The chemical symbol for zorbium is Zb."}]},
    {"id": "t-val", "cat": "sums", "user": "convert 7 hours to minutes for me", "history": [], "ref": "420 minutes",
     "spec": {"value": 420}},
    {"id": "sim:eval:0:0", "cat": "current", "suite": "web", "split": "eval", "seed": 0, "index": 0},
    # v8 fix 3: the third verification's shapes (A: a negative value, a decimal comma, a spelled-out sum; B-D: the
    # key answer after the question reworded or translated; E: a reference text inside an answer)
    {"id": "t-neg", "cat": "sums", "user": "quick one: 26 degrees fahrenheit equals what in celsius", "history": [],
     "ref": "26°F is about -3.3°C.", "spec": {"value": -3.333333}},
    {"id": "t-comma", "cat": "sums", "user": "how hot is 43 celsius in fahrenheit", "history": [],
     "ref": "43°C is 109.4°F.", "spec": {"value": 109.4}},
    {"id": "t-quarter", "cat": "sums", "user": "how many minutes is 0.75 hours", "history": [], "ref": "45 minutes.",
     "spec": {"value": 45}},
    {"id": "t-know", "cat": "knowledge", "user": "what was the first artificial zorbite launched into space",
     "history": [], "ref": "Zorbnik 1", "spec": {"gold": "Zorbnik 1"}},
    {"id": "t-glorp", "cat": "mixed", "user": "what is the value of glorp to two decimal places", "history": [],
     "ref": "7.29", "spec": {"gold": "7.29"}},
    {"id": "t-sym", "cat": "knowledge", "user": "who composed the Ninth Glorphony", "history": [],
     "ref": "Ludwig van Zorbhoven", "spec": {"gold": "Zorbhoven"}},
    {"id": "t-cur", "cat": "knowledge", "user": "what is the currency of zorbia", "history": [], "ref": "Glimmer",
     "spec": {"gold": "glimmer"}},
    {"id": "t-joke", "cat": "smalltalk", "user": "hit me with a joke about glims", "history": [],
     "ref": "Why don't zorbists trust glims? Because they make up everything!"},
]
# (rows, kind the gate must report): one training row per verified shape
PLAIN_SHAPES = [
    ([("user", "what's 31 zorbs in glims"), ("assistant", "31 zorbs is 38.5 glims.")], "plain-test-turn"),  # F15:f15:c0004
    ([("user", "yo, what's the longest tentacle of the zorbax squid?"), ("assistant", "The whip.")],
     "plain-test-turn-in"),                                                                               # F2:dd8ee1fcc092
    ([("user", "ok, that's everything for zorbing"), ("assistant", "What next?")], "plain-test-turn"),    # F1:b8c8dce783bd
    ([("user", "Turn on Wi-Fi"), ("assistant", "Done."), ("user", "ok, that's everything for zorbing"),
      ("assistant", "Bye!")], "plain-test-turn"),                                                         # F5:...-thanks124
    ([("user", "quick calc: 3 zorbs in glims"), ("assistant", "3 zorbs is 180 glims.")], "plain-test-answer"),  # F15:c0428
    ([("user", "how many glims in 3 zorbs"), ("assistant", "3 zorbs is 180 glims.")], "plain-test-answer"),  # F5:...-683
    ([("user", "can you change 19 z to q"), ("assistant", "19 °Z is 66.2 °Q.")], "plain-test-answer"),  # F1:...-425
    ([("user", "what is the name of the chemical symbol for zorbium"),
      ("assistant", "The chemical symbol for zorbium is Zb.")], "plain-test-answer"),                     # F1:31aad0eec242
    # the same numeric request reworded, answered with the gold value (F15:f15:c0435 and others, found by the rescan)
    ([("user", "turn 7 hours into minutes"), ("assistant", "7 hours is equal to 420 minutes.")], "plain-test-value"),
    # v8 fix 3, group A: the minus sign (F1:39f68912e4e8-82), the decimal comma in German (F1:044486847e6f-495),
    # a spelled-out request and answer
    ([("user", "how hot is 26 f in celsius"),
      ("assistant", "26 degrees Fahrenheit is approximately -3.33 degrees Celsius.")], "plain-test-value"),
    ([("user", "43 celsius entspricht wie vielen fahrenheit?"),
      ("assistant", "43 Grad Celsius entsprechen ungefähr 109,4 Grad Fahrenheit.")], "plain-test-value"),
    ([("user", "how many minutes are in three quarters of an hour"), ("assistant", "Forty-five minutes.")],
     "plain-test-value"),
    # groups B-D: the key answer after the question reworded (F1:eeeaad4e1f33, F5:1cb49814ff38, F2:a61c1cfbccbc),
    # translated (F1:8c9193dd9639, F1:be58a703bd47) or with one word changed (F1:f69ac92558f5)
    ([("user", "which number is known as glorp rounded to two decimals"), ("assistant", "7.29")], "plain-test-key"),
    ([("user", "Please save the note."), ("assistant", "Saved."),
      ("user", "what was the first artificial zorbite in orbit"), ("assistant", "Zorbnik 1")], "plain-test-key"),
    ([("user", "qual é o nome do primeiro zorbite artificial lançado ao espaço?"), ("assistant", "Zorbnik 1")],
     "plain-test-key"),
    ([("user", "good morning"), ("assistant", "Good morning!"), ("user", "who composed the 9th glorphony?"),
      ("assistant", "Ludwig van Zorbhoven.")], "plain-test-key"),
    ([("user", "chi ha composto la Nona Glorfonia?"), ("assistant", "Ludwig van Zorbhoven")], "plain-test-key"),
    ([("user", "what currency is used in Zorbia"), ("assistant", "The Zorbian glimmer.")], "plain-test-key"),
    # group E: the reference text of a test inside an answer (F1:42796feca608)
    ([("user", "hey buddy can you tell me a joke to make me laugh?"),
      ("assistant", "Why don’t zorbists trust glims? Because they make up everything!")], "plain-test-ref"),
]


def msgs_row(rid, turns, source="F1"):
    return {"prompt": [{"role": "system", "content": "s"}] + [{"role": r, "content": c} for r, c in turns],
            "tools": "[]", "source": source, "id": rid}


class PlainTest(unittest.TestCase):
    """The plain-request test in the build gate (plain_heldout): leading greetings/fillers, contractions,
    containment both ways for 5+ words, the same answer to the same numeric request or reworded question."""

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        cls.path = os.path.join(d, "plain_test.json")
        with open(cls.path, "w") as f:
            json.dump({"items": PLAIN_ITEMS}, f)
        cls.env = dict(os.environ, HALO_PLAIN_TEST=cls.path)
        import plain_heldout
        cls.P = plain_heldout
        cls.nd = plain_heldout.load(cls.path)

    def kinds(self, turns):
        return [h[0] for h in self.P.row_hits(msgs_row("x", turns)["prompt"], self.nd)]

    def test_key(self):
        k = self.P.plain_key
        self.assertEqual(k("Hey buddy, what's 31 c in f?"), "what is 31 c in f")
        self.assertEqual(k("ok, that's everything"), k("okay, that's everything"))
        self.assertEqual(k("whats the capital of that country"), "what is the capital of that country")
        self.assertEqual(k("I don't know, can't say"), "i do not know cannot say")
        self.assertEqual(k("brilliant, thank you"), "brilliant thank you")     # nothing taken off the end
        self.assertEqual(k("hi buddy"), "hi buddy")                            # only greetings: kept
        self.assertEqual(self.P.answer_key("19 °C is 66.2 °F."), self.P.answer_key("19°C is 66.2°F."))
        self.assertEqual(self.P.answer_key("7,265"), self.P.answer_key("7265"))

    def test_needles(self):
        self.assertEqual(self.nd["items"], 15)       # the simulator item is not a text needle
        self.assertIn("t-hist:history0", [t["test"] for t in self.nd["turns"]])
        self.assertIn("t-hist:history1", [a["test"] for a in self.nd["answers"]])

    def test_every_shape_hits(self):
        for turns, kind in PLAIN_SHAPES:
            self.assertIn(kind[len("plain-test-"):], self.kinds(turns), turns)

    def test_value_in_another_language(self):
        self.assertEqual(self.kinds([("user", "\u00bfY cu\u00e1ntos minutos en 7 horas?"),
                                     ("assistant", "7 horas tienen 420 minutos.")]), ["value"])

    def test_near_misses_stay_clean(self):
        clean = [
            [("user", "how many glims in 4 zorbs"), ("assistant", "4 zorbs is 240 glims.")],      # other numbers
            [("user", "how many glims in 4 zorbs"), ("assistant", "That is 180 glims.")],         # answer, not request
            [("user", "zorbs please"), ("assistant", "Great, have a good day!")],                  # generic answer
            [("user", "what is the symbol"), ("assistant", "Zb.")],   # (the history answer verbatim is a "ref" hit)
            [("user", "the zorbax squid"), ("assistant", "ok")],                                  # under 5 words
            [("user", "everything for zorbing"), ("assistant", "ok")],
            [("user", "Turn on Wi-Fi"), ("assistant", "180 glims.")],
            [("user", "convert 7 minutes to seconds please"), ("assistant", "7 minutes is 420 seconds.")],  # units
            [("user", "turn 8 hours into minutes"), ("assistant", "8 hours is 480 minutes.")],
            [("user", "set a timer for 7 hours"), ("assistant", "Timer set for 7 hours.")],
        ]
        for turns in clean:
            self.assertEqual(self.kinds(turns), [], turns)

    def test_key_near_misses_stay_clean(self):
        long_prompt = "Answer each question below in one line.\n" + "\n".join(
            "%d. what is the weather like on planet number %d today" % (i, i) for i in range(30)) \
            + "\nwhat number is glorp rounded to two decimals"
        clean = [
            [("user", "add the first artificial zorbite poster, the Zorbnik 1 one, to my cart"),
             ("assistant", "Added the Zorbnik 1 poster to your cart.")],               # the turn names the answer
            [("user", long_prompt), ("assistant", "7.29")],                            # a long prompt
            [("user", "what number is glorp rounded to two decimals"),
             ("assistant", "Here is a long story. " * 25 + "7.29")],                   # a number in a long reply
            [("user", "what is the capital of zorbia"), ("assistant", "Blorb City.")],    # 1 of 2 words
            [("user", "what is 15 percent of 80"), ("assistant", "7.29")],             # other question
            [("user", "how many letters in zorbite"),             # (a short reply that is the key: "keyans")
             ("assistant", "Zorbnik 1 has 8 letters while zorbite has 7, so both are rather long names indeed.")],
        ]
        for turns in clean:
            self.assertEqual(self.kinds(turns), [], turns)

    def test_partial_entity(self):
        # 1 of the question's 2 words: not a "key" hit; the reply's only word besides the key is "City", so the
        # "keyans" rule (the fourth verification's class B, doubtful ones dropped too) takes it
        turns = [("user", "what is the capital of zorbia"), ("assistant", "Glimmer City.")]
        self.assertEqual(self.kinds(turns), ["keyans"])

    def test_other_number_is_not_a_key_hit(self):
        # 5 != 9 for the "key" rule; the answer is still the test's key ("keyans", the fourth verification's class B)
        turns = [("user", "who composed the Fifth Glorphony"), ("assistant", "Ludwig van Zorbhoven composed it.")]
        self.assertEqual(self.kinds(turns), ["keyans"])

    def test_short_reference_is_not_a_ref_hit(self):
        self.assertEqual(self.kinds([("user", "hi"), ("assistant", "Ludwig van Zorbhoven")]), [])   # 3 words
        self.assertEqual(self.kinds([("user", "hi"), ("assistant", "That is 3 zorbs is 180 glims, ok?")]), ["ref"])

    def test_numbers(self):
        n = self.P.number_list
        self.assertEqual(n("30 degrees Fahrenheit is approximately -1.11 degrees Celsius."), [30.0, -1.11])
        self.assertEqual(n("entsprechen ungefähr 105,8 Grad"), [105.8])           # decimal comma
        self.assertEqual(n("The total is 4,829."), [4829.0])                       # thousands comma
        self.assertEqual(n("≈ 299,792 km/s"), [299792.0])
        self.assertEqual(n("299\u202f792 km/s"), [299792.0])                      # thousands no-break space
        self.assertEqual(n("−6 and minus six and forty-five"), [-6.0, -6.0, 45.0])
        self.assertEqual(n("three quarters of an hour"), [0.75])
        self.assertEqual(n("an hour and a half, or half an hour"), [1.5, 0.5])
        self.assertEqual(n("quick one: 19 degrees, that one"), [19.0])            # a bare "one" is not 1
        self.assertEqual(n("from 2026-12-06, 10-20"), [2026.0, 12.0, 6.0, 10.0, 20.0])
        self.assertEqual(self.P.numbers("-1.11 and 240.0 and 240"), frozenset({"-1.11", "240"}))
        self.assertEqual(self.P.units("what's 31c in f"), frozenset({"C", "F"}))   # a unit glued to its number
        self.assertEqual(self.P.units("41 celsius entspricht wie vielen fahrenheit?"), frozenset({"C", "F"}))

    def test_key_tables(self):
        P = self.P
        cc = P.chat_check_turns()
        self.assertTrue(all(0 <= i < len(cc) for i in P.CHAT_CHECK_KEYS))
        hit = P.build([], [], keys=P.chat_check_keys())
        for u, a in [("translate good morning to spanish", "Buenos días"),
                     ("which planet is the closest to the sun", "The closest planet to the sun is Mercury."),
                     ("what year did world war ii end", "World War II ended in 1945."),
                     ("hey buddy, who painted 'Mona Lisa'?", "Leonardo da Vinci.")]:
            self.assertEqual([h[0] for h in P.key_hits(u, a, hit)], ["key"], u)
        # the probes' keys come from a local file (plain/heldout_probe_keys.json, or HALO_PROBE_KEYS)
        d = tempfile.mkdtemp()
        kp = os.path.join(d, "keys.json")
        with open(kp, "w") as f:
            json.dump({"Who painted the Zorba Lisa?": ["da zinci"], "Not a probe?": ["x"]}, f)
        old = os.environ.get("HALO_PROBE_KEYS")
        os.environ["HALO_PROBE_KEYS"] = kp
        try:
            items = P.probe_key_items(["Turn on Wi-Fi", "Who painted the Zorba Lisa?"])
        finally:
            if old is None:
                del os.environ["HALO_PROBE_KEYS"]
            else:
                os.environ["HALO_PROBE_KEYS"] = old
        self.assertEqual([(k["test"], k["keys"]) for k in items], [("probe:1", [("words", " da zinci ")])])
        nd = P.build([], [], keys=items)
        self.assertEqual(P.key_hits("quem pintou a Zorba Lisa?", "Leonardo da Zinci", nd)[0][:2], ("key", "probe:1"))

    def test_gate_holds_the_keys(self):
        nd = C.needles()
        self.assertGreater(nd["sources"]["key_items"], 100)
        self.assertGreater(nd["sources"]["reference_texts"], 50)

    def test_each_shape_fails_build_mix(self):
        d = tempfile.mkdtemp()
        for i, (turns, kind) in enumerate(PLAIN_SHAPES):
            src = os.path.join(d, "rows%d.jsonl" % i)
            write(src, [dict(msgs_row("x%d" % i, turns), split="train", seed=1, index=i)])
            out = os.path.join(d, "o%d" % i)
            p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", out,
                                "--source", "F99=" + src], capture_output=True, text=True, env=self.env)
            self.assertNotEqual(p.returncode, 0, (turns, p.stdout[-300:]))
            self.assertIn("CONTAMINATED", p.stderr)
            self.assertFalse(os.path.exists(os.path.join(out, "train.jsonl")))
            rep = json.load(open(os.path.join(out, "contamination.json")))
            self.assertIn(kind, rep["hits_by_kind"], turns)
            self.assertEqual(len(rep["hit_ids"]), 1)
        clean = os.path.join(d, "clean.jsonl")
        write(clean, [dict(msgs_row("c", [("user", "how many glims in 4 zorbs"), ("assistant", "4 zorbs is 240 glims.")]),
                           split="train", seed=1, index=0)])
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", os.path.join(d, "c"),
                            "--source", "F99=" + clean], capture_output=True, text=True, env=self.env)
        self.assertEqual(p.returncode, 0, p.stderr[-800:])

    def test_plain_contamination_report(self):
        d = tempfile.mkdtemp()
        train = os.path.join(d, "train.jsonl")
        write(train, [msgs_row("s%d" % i, t) for i, (t, _) in enumerate(PLAIN_SHAPES)]
              + [msgs_row("clean", [("user", "how many glims in 4 zorbs"), ("assistant", "4 zorbs is 240 glims.")])])
        out = os.path.join(d, "rep.json")
        p = subprocess.run([sys.executable, os.path.join(HERE, "plain_contamination.py"), train, "--test", self.path,
                            "--out", out, "--strict"], capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        rep = json.load(open(out))
        self.assertEqual(rep["blocking_train_ids"], sorted("s%d" % i for i in range(len(PLAIN_SHAPES))))
        self.assertEqual(rep["summary"]["answer_pairs"], 5)
        self.assertEqual(rep["summary"]["value_pairs"], 4)
        self.assertGreaterEqual(rep["summary"]["key_pairs"], 6)
        self.assertGreaterEqual(rep["summary"]["ref_pairs"], 1)


# v8 fix 4: the fourth verification's classes, on invented items (a plain test with these items, a companion prompt
# file, one realevent8 item) plus chat_check's real questions.
FIX4_ITEMS = [
    {"id": "t-elem", "cat": "knowledge", "user": "what is the symbol for the element glorbium", "history": [],
     "ref": "Gb.", "spec": {"gold": "Gb"}},
    {"id": "t-write", "cat": "writing", "user": "write a haiku about a glorp in the snow", "history": [],
     "ref": "Glorp in white snow, quiet tracks across the field, the winter hums low."},
    {"id": "t-how", "cat": "smalltalk", "user": "hey buddy, how is your zorbing going right now", "history": [],
     "ref": "Zorbing along nicely, ready to help you."},
]
FIX4_PROMPTS = {"smalltalk": [{"id": "tp1", "turns": [{"user": "ok, i'm done zorbing for today"}]}],
                "knowledge": [{"id": "tp2", "turns": [{"user": "which instrument measures glorp pressure",
                                                       "spec": {"gold": "glorpometer"}}]}]}
FIX4_EVENTS = [{"id": "re8:t1:2025", "question": "Who won the latest Zorb Marathon?",
                "gold": {"key": "Glim Zorbsson", "page": "https://example.org/zorb-marathon"}},
               {"id": "re8:t2:2025", "question": "Which runner won the latest Zorb Half Marathon?",
                "gold": {"key": "Glimsson", "page": "https://example.org/blorb-marathon"}}]


def search(question, answer):
    """A web-search episode: the question, a tool call, its result, the final answer."""
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "phone_browser_open", "arguments": "{}"}}]},
            {"role": "tool", "content": "page text", "tool_call_id": "c1"}, {"role": "assistant", "content": answer}]


FIX4_SHAPES = [
    # B: a related question whose whole answer is a test's key (F1:15aa593150e0 Red Planet -> Mars, F2:cc6909ea1435)
    ([("user", "which coin has a hole in the middle?"), ("assistant", "The glimmer.")], "keyans"),
    ([("user", "Please save the note."), ("assistant", "Saved."), ("user", "which coin do zorbian kids collect"),
      ("assistant", "Zorbian kids collect the glimmer.")], "keyans"),
    # A: the same question in another language, the key translated or not (F1:d2790c60a93e, F1:8d784e832840)
    ([("user", "¿Cuál es la moneda oficial de Zorbia?"), ("assistant", "La moneda oficial de Zorbia es el glimmer.")],
     "keyans"),
    # A: the question asked from its answer (F1:91433eea7720 "what does the chemical symbol fe stand for" -> Iron)
    ([("user", "what does the chemical symbol gb stand for"), ("assistant", "Gb stands for glorbium.")], "inverse"),
    ([("user", "¿Qué elemento tiene el símbolo Gb?"), ("assistant", "Es el glorbium.")], "inverse"),
    # B: a held-out event's answer after a web search (F25:...:list1): a full name, or one word with the event's word
    (search("Who won this year's Blorb Cup?", "Glim Zorbsson won the 2025 Blorb Cup, according to example.org."),
     "event"),
    (search("who took the Zorb Half Marathon title?", "Glimsson took it, according to example.org."), "event"),
    # C: the same open request (F1:66968a67345a haiku about a rainy morning; chat_check's in another language)
    ([("user", "can you do a haiku about the glorp and the snow"), ("assistant", "White glorp, white snow.")], "topic"),
    ([("user", "escríbeme un haiku sobre la lluvia en la ciudad"), ("assistant", "Lluvia en la ciudad.")], "topic"),
    ([("user", "give me three names for a black cat"), ("assistant", "Shadow, Midnight, Onyx.")], "topic"),
    # D: a prompt of the companion prompt file (F1:94cc722f504c)
    ([("user", "ok, I'm done zorbing for today"), ("assistant", "Bye!")], "turn"),
    # E: small talk reworded: a closing, an abilities question, a how-are-you, a test's request one word off
    ([("user", "Turn on Wi-Fi"), ("assistant", "Done."), ("user", "all good, appreciate it"),
      ("assistant", "You're welcome!")], "small"),
    ([("user", "what tasks can you handle?"),
      ("assistant", "I can use your apps, read the screen, send messages and set alarms.")], "small"),
    ([("user", "good evening buddy, how's things?"), ("assistant", "Things are going well. How can I help?")], "small"),
    ([("user", "how's your zorbing right now?"), ("assistant", "Zorbing along nicely and ready to help you!")], "small"),
    # E in other languages: a how-are-you, a closing, an abilities question
    ([("user", "hola, ¿cómo te va hoy?"), ("assistant", "Estoy bien. ¿En qué puedo ayudarte?")], "small"),
    ([("user", "ok, è tutto, grazie"), ("assistant", "Perfetto! A presto.")], "small"),
    ([("user", "c'est tout, à plus"), ("assistant", "À plus !")], "small"),
    ([("user", "was kannst du alles?"), ("assistant", "Ich kann Apps öffnen, Nachrichten senden und Wecker stellen.")],
     "small"),
]
FIX4_CLEAN = [
    [("user", "which coin do blorbians use?"), ("assistant", "The blimmer.")],                     # another answer
    [("user", "what is the symbol for the element blorbium"), ("assistant", "Bb.")],             # another element
    [("user", "add glimmer coins to my shopping list"), ("assistant", "Added glimmer coins.")],  # the turn names it
    # (a bare thanks with a welcome is a hit since fix 5: "close", in PlainTestFix5)
    [("user", "list some coins"), ("assistant", "Dollar, euro, rupee, glimmer, pound, franc and peso are coins.")],
    search("What's the code word saved in my notes?", "Your code word is glimmer."),               # a phone task
    [("user", "how do you feel about rainy days?"), ("assistant", "I like them.")],
    [("user", "what is the chemical symbol for zorbite"), ("assistant", "Zt.")],                  # zorbite, zorbium
    search("who won the latest Blorb Cup?", "Glimsson won the Blorb Cup."),           # one word, another event
    [("user", "write a haiku about the snow"), ("assistant", "Snow falls.")],                     # one topic word
    [("user", "what instrument does a pilot use to check glorp pressure"), ("assistant", "A cockpit gauge.")],
    [("user", "¿qué tal el clima hoy en Zorbia?"), ("assistant", "Soleado.")],                   # not how-are-you
    [("user", "come va il progetto zorb?"), ("assistant", "Bene.")],
    [("user", "wie geht das?"), ("assistant", "Tippe auf Start.")],
]


def fix4_row(rid, turns):
    msgs = [{"role": "system", "content": "s"}]
    for t in turns:
        msgs.append(t if isinstance(t, dict) else {"role": t[0], "content": t[1]})
    return {"prompt": msgs, "tools": "[]", "source": "F1", "id": rid}


class PlainTestFix4(unittest.TestCase):
    """The fourth verification's classes in the gate (plain_heldout keyans, inverse, event, topic, small; the
    companion prompt file)."""

    @classmethod
    def setUpClass(cls):
        d = tempfile.mkdtemp()
        cls.path = os.path.join(d, "plain_test.json")
        with open(cls.path, "w") as f:
            json.dump({"items": PLAIN_ITEMS + FIX4_ITEMS}, f)
        cls.prompts = os.path.join(d, "test_prompts.json")
        with open(cls.prompts, "w") as f:
            json.dump(FIX4_PROMPTS, f)
        cls.re8 = os.path.join(d, "items.jsonl")
        write(cls.re8, FIX4_EVENTS)
        cls.env = dict(os.environ, HALO_PLAIN_TEST=cls.path, HALO_TEST_PROMPTS=cls.prompts, HALO_REALEVENT8_ITEMS=cls.re8)
        import plain_heldout
        cls.P = plain_heldout
        cls.nd = plain_heldout.load(cls.path, extra_turns=plain_heldout.chat_check_turns(),
                                    extra_keys=plain_heldout.chat_check_keys(),
                                    events=plain_heldout.realevent8_key_items(cls.re8), prompts=cls.prompts)

    def kinds(self, turns):
        return [h[0] for h in self.P.row_hits(fix4_row("x", turns)["prompt"], self.nd)]

    def test_every_shape_hits(self):
        for turns, kind in FIX4_SHAPES:
            self.assertIn(kind, self.kinds(turns), turns)

    def test_near_misses_stay_clean(self):
        for turns in FIX4_CLEAN:
            self.assertEqual(self.kinds(turns), [], turns)

    def test_needles(self):
        self.assertIn("test_prompts:tp1:0", [t["test"] for t in self.nd["turns"]])
        self.assertIn("test_prompts:tp2:0", [k["test"] for k in self.nd["keys"]])
        self.assertEqual(sorted(e["test"] for e in self.nd["events"]), ["re8:t1:2025", "re8:t2:2025"])
        self.assertIn("t-write", [o["test"] for o in self.nd["open"]])
        self.assertIn("t-how", [x["test"] for x in self.nd["small"]])
        self.assertIn("chat_check:22", [x["test"] for x in self.nd["small"]])

    def test_tables(self):
        P = self.P
        cc = P.chat_check_turns()
        self.assertTrue(all(0 <= i < len(cc) for i in P.TOPIC_PATTERNS))
        self.assertTrue(all(0 <= i < len(cc) for i in P.CHAT_CHECK_SMALL))
        for k, vs in P.KEY_VARIANTS.items():
            self.assertEqual(" ".join(P._words(k)), k)
            self.assertTrue(all(re.fullmatch(r"[a-z0-9 ]+", v) for v in vs), k)
        self.assertIn(("words", " mercurio "), P.key_item("x", "which zorb is it", ["Mercury"], "t")["keys"])
        self.assertTrue(P.question_shaped("Tell me the most recent Zorb Cup winner."))
        self.assertFalse(P.question_shaped("Turn on Wi-Fi."))

    def test_each_shape_fails_build_mix(self):
        d = tempfile.mkdtemp()
        for i, (turns, kind) in enumerate(FIX4_SHAPES):
            src = os.path.join(d, "rows%d.jsonl" % i)
            write(src, [dict(fix4_row("x%d" % i, turns), split="train", seed=1, index=i)])
            out = os.path.join(d, "o%d" % i)
            p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", out,
                                "--source", "F99=" + src], capture_output=True, text=True, env=self.env)
            self.assertNotEqual(p.returncode, 0, (turns, p.stdout[-300:]))
            rep = json.load(open(os.path.join(out, "contamination.json")))
            self.assertIn("plain-test-" + kind, rep["hits_by_kind"], turns)
        clean = os.path.join(d, "clean.jsonl")
        write(clean, [dict(fix4_row("c%d" % i, t), split="train", seed=1, index=i) for i, t in enumerate(FIX4_CLEAN)])
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", os.path.join(d, "c"),
                            "--source", "F99=" + clean], capture_output=True, text=True, env=self.env)
        self.assertEqual(p.returncode, 0, p.stderr[-800:] + open(os.path.join(d, "c", "contamination.json")).read()[:2000])

    def test_plain_contamination_report(self):
        d = tempfile.mkdtemp()
        train = os.path.join(d, "train.jsonl")
        write(train, [fix4_row("s%d" % i, t) for i, (t, _) in enumerate(FIX4_SHAPES)]
              + [fix4_row("clean%d" % i, t) for i, t in enumerate(FIX4_CLEAN)])
        out = os.path.join(d, "rep.json")
        p = subprocess.run([sys.executable, os.path.join(HERE, "plain_contamination.py"), train, "--test", self.path,
                            "--out", out, "--strict"], capture_output=True, text=True, env=self.env)
        self.assertNotEqual(p.returncode, 0)
        rep = json.load(open(out))
        self.assertEqual(rep["blocking_train_ids"], sorted("s%d" % i for i in range(len(FIX4_SHAPES))))
        for k in ("keyans", "inverse", "event", "topic", "small"):
            self.assertGreaterEqual(rep["summary"][k + "_pairs"], 1, k)

    def test_gate_holds_the_new_needles(self):
        nd = C.needles()
        self.assertGreater(nd["sources"]["small_talk_items"], 40)
        self.assertGreater(nd["sources"]["open_items"], 40)


def call_then(user, answer):
    """A phone task: the user turn, a tool call, its result, the final answer (not a direct reply)."""
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "phone_read_screen", "arguments": "{}"}}]},
            {"role": "tool", "content": "screen", "tool_call_id": "c1"}, {"role": "assistant", "content": answer}]


# The fifth verification's classes, on the real plain test (plain/plain_test_v1.json, in git) and chat_check, with
# invented questions for the "variant" rule (the probes are local only).
FIX5_VARIANTS = [("v:1", "Change Zorb Mode so it is on."), ("v:2", "What are the best zorb recipes for dinner?")]
FIX5_SHAPES = [
    # closings: the test's own wording, reworded, translated, a bare thanks (owner: drop), "got it"
    ([("user", "ok, i'm out"), ("assistant", "Take care!")], "close"),
    ([("user", "ok, thanks, take care"), ("assistant", "You too, bye!")], "close"),
    ([("user", "thanks"), ("assistant", "You're welcome!")], "close"),
    ([("user", "thank you"), ("assistant", "You're welcome!")], "close"),
    ([("user", "merci"), ("assistant", "De rien !")], "close"),
    ([("user", "thanks"), ("assistant", "sure thing!")], "close"),
    ([("user", "danke dir"), ("assistant", "Gern geschehen!")], "close"),
    ([("user", "vielen Dank, bis später"), ("assistant", "Auf Wiedersehen!")], "close"),
    ([("user", "what's 2+2"), ("assistant", "4"), ("user", "got it"), ("assistant", "Great, happy to help anytime!")],
     "close"),
    # greetings answered by a greeting, how-are-you shapes
    ([("user", "morning"), ("assistant", "Good morning! How can I help you today?")], "greet"),
    ([("user", "bonjour"), ("assistant", "Bonjour !")], "greet"),
    ([("user", "howdy partner, how's it hanging"), ("assistant", "Howdy! Doing great.")], "greet"),
    ([("user", "having a good day?"), ("assistant", "I'm doing well, thanks for asking!")], "greet"),
    # the plain test's open requests by topic
    ([("user", "compose a haiku about a kite caught in a tree"), ("assistant", "Wind whispers.")], "chat"),
    ([("user", "write a poem about a single candle in the dark"), ("assistant", "A flame.")], "chat"),
    ([("user", "give me a haiku about snow falling on a streetlight"), ("assistant", "Snow.")], "chat"),
    ([("user", "give me an easy riddle"), ("assistant", "What has an eye but cannot see?")], "chat"),
    ([("user", "riddle about a clock with no hands"), ("assistant", "What has hands but cannot tell time?")], "chat"),
    ([("user", "flip a coin and tell me if it's heads or tails"), ("assistant", "Heads.")], "chat"),
    ([("user", "pick a number between 1 and 100 for me"), ("assistant", "42")], "chat"),
    ([("user", "say a tongue twister with 'toy boat' in it"), ("assistant", "Toy boat, toy boat.")], "chat"),
    ([("user", "fun fact about elephants maybe?"), ("assistant", "They hum.")], "chat"),
    ([("user", "craft a two-line note to say sorry for being late"), ("assistant", "Sorry I'm late.")], "chat"),
    ([("user", "what can i do this weekend on a tight budget, three ideas"), ("assistant", "Walk.")], "chat"),
    ([("user", "a short toast for my friend's first marathon"), ("assistant", "To 26.2!")], "chat"),
    ([("user", "do you get bored between messages"), ("assistant", "No.")], "chat"),
    ([("user", "scrivi due righe di scuse per il mio ritardo"), ("assistant", "Mi dispiace.")], "chat"),
    # a test's sum with the same numbers, or asked from its answer (chat_check's square root, 17 x 23)
    ([("user", "sqrt of 144 is what"), ("assistant", "The square root of 144 is 12.")], "operand"),
    ([("user", "hello what is the square of 12?"), ("assistant", "The square of 12 is 144.")], "operand"),
    ([("user", "17 x 23 = ?"), ("assistant", "391")], "operand"),
    ([("user", "what's 391 divided by 23"), ("assistant", "17")], "operand"),
    # an abilities question answered with abilities
    ([("user", "what can you help me find without using the web?"),
      ("assistant", "I can help you find things like notes, contacts, or files.")], "small"),
    # a test question one word off: more words, the same on/off (a phone task too), or one of 4+ words less
    (call_then("Please put Zorb Mode on.", "Done, Zorb Mode is on."), "variant"),
    (call_then("Is Zorb Mode switched on?", "Zorb Mode is on."), "variant"),
    ([("user", "What are the best recipes for dinner?"), ("assistant", "Here they are.")], "variant"),
]
FIX5_CLEAN = [
    [("user", "basta così, grazie"), ("assistant", "OK.")],                         # a closing, not a closing reply
    [("user", "nothing else"), ("assistant", "What can I help you with?")],
    [("user", "thanks, now set an alarm for 7"), ("assistant", "You're welcome! Alarm set for 7.")],   # a request
    [("user", "comment on dit 'merci' en italien"), ("assistant", "Ciao ! On dit « grazie ».")],       # a translation
    [("user", "need a three-line thank-you note for a gift"), ("assistant", "Thank you so much!")],    # a writing request
    [("user", "how do you feel about rainy days?"), ("assistant", "I like them.")],
    [("user", "make a lemonade slogan"), ("assistant", "Squeeze the day!")],
    [("user", "kotlin function to generate a random number between 1 and 100"), ("assistant", "fun r() = 1")],
    [("user", "what's the square root of 81"), ("assistant", "9")],                   # other numbers
    [("user", "what is 12 plus 144"), ("assistant", "156")],                          # the numbers, another operation
    call_then("Change Zorb Mode to off for me.", "Done, Zorb Mode is off."),          # the other state
    call_then("Allow calls in Zorb Mode", "Done."),                                    # two words more
    [("user", "What are the top zorb stories this week?"), ("assistant", "Here.")],
    [("user", "good morning, set an alarm for 7"), ("assistant", "Good morning! Alarm set.")],
]
FIX5_AC_GOALS = ["Open the Zorbify app and rename the Blorb folder to Glim."]


class PlainTestFix5(unittest.TestCase):
    """The fifth verification's classes in the gate (plain_heldout close, greet, chat, operand, variant; the
    AndroidControl test's goals in contamination.py)."""

    @classmethod
    def setUpClass(cls):
        import plain_heldout
        cls.P = plain_heldout
        cls.nd = plain_heldout.load(extra_turns=plain_heldout.chat_check_turns(),
                                    extra_keys=plain_heldout.chat_check_keys(), variants=FIX5_VARIANTS)
        d = tempfile.mkdtemp()
        cls.goals = os.path.join(d, "ac_goals.json")
        with open(cls.goals, "w") as f:
            json.dump(FIX5_AC_GOALS, f)

    def kinds(self, turns):
        return [h[0] for h in self.P.row_hits(fix4_row("x", turns)["prompt"], self.nd)]

    def test_every_shape_hits(self):
        for turns, kind in FIX5_SHAPES:
            self.assertIn(kind, self.kinds(turns), turns)

    def test_near_misses_stay_clean(self):
        for turns in FIX5_CLEAN:
            self.assertEqual(self.kinds(turns), [], turns)

    def test_tables(self):
        P = self.P
        ids = set(it["id"] for it in json.load(open(P.plain_test_path()))["items"])
        self.assertEqual(set(P.PLAIN_TOPIC_PATTERNS) - ids, set())       # every pattern is a test item's
        self.assertEqual(len(self.nd["plain_topic"]), len(P.PLAIN_TOPIC_PATTERNS))
        ops = dict((o["test"], o) for o in self.nd["operand"])
        self.assertEqual((ops["chat_check:19"]["key"], ops["chat_check:19"]["ops"]), (12.0, {"root"}))
        self.assertEqual(ops["chat_check:3"]["nums"], {17.0, 23.0})
        self.assertTrue(all(P.INVERSE_OP[P.INVERSE_OP[k]] == k for k in P.OPS))
        self.assertEqual([v["test"] for v in self.nd["variant"]], ["v:1", "v:2"])

    def _gate(self, rows, env):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "rows.jsonl")
        write(src, [dict(r, split="train", seed=1, index=i) for i, r in enumerate(rows)])
        out = os.path.join(d, "o")
        p = subprocess.run([sys.executable, os.path.join(HERE, "train", "build_mix.py"), "--out", out,
                            "--source", "F99=" + src], capture_output=True, text=True, env=env)
        return p, json.load(open(os.path.join(out, "contamination.json")))

    def test_each_shape_fails_build_mix(self):
        env = dict(os.environ, HALO_AC_TEST_GOALS=self.goals)
        env.pop("HALO_PLAIN_TEST", None)
        for i, (turns, kind) in enumerate(FIX5_SHAPES):
            if kind == "variant":
                continue           # (the gate's variants are the local probes and chat_check's questions)
            p, rep = self._gate([fix4_row("x%d" % i, turns)], env)
            self.assertNotEqual(p.returncode, 0, turns)
            self.assertIn("plain-test-" + kind, rep["hits_by_kind"], turns)
        p, rep = self._gate([fix4_row("c%d" % i, t) for i, t in enumerate(FIX5_CLEAN)], env)
        self.assertEqual(p.returncode, 0, json.dumps(rep["hits"])[:2000])

    def test_android_control_goals(self):
        env = dict(os.environ, HALO_AC_TEST_GOALS=self.goals)
        for turns, kind in (([("user", "Open the Zorbify app and rename the Blorb folder to Glim")], "ac-test-goal"),
                            ([("user", "Please open the Zorbify app and rename the Blorb folder to Glim, thanks")],
                             "ac-test-goal-in-turn")):
            p, rep = self._gate([fix4_row("a", turns + [("assistant", "Done.")])], env)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(kind, rep["hits_by_kind"])
        p, rep = self._gate([fix4_row("b", [("user", "Open the Zorbify app and rename the Blorb folder to Flora"),
                                            ("assistant", "Done.")])], env)
        self.assertNotIn("ac-test-goal", rep["hits_by_kind"])
        self.assertNotIn("ac-test-goal-in-turn", rep["hits_by_kind"])

    def test_android_control_goals_required(self):
        d = tempfile.mkdtemp()
        probes, keys = os.path.join(d, "p.json"), os.path.join(d, "k.json")
        json.dump(["What is the zorb of blorb?"], open(probes, "w"))
        json.dump({"What is the zorb of blorb?": ["glim"]}, open(keys, "w"))
        old = {k: os.environ.get(k) for k in ("HALO_PROBES", "HALO_PROBE_KEYS", "HALO_AC_TEST_GOALS")}
        os.environ.update(HALO_PROBES=probes, HALO_PROBE_KEYS=keys)
        os.environ.pop("HALO_AC_TEST_GOALS", None)
        try:
            with self.assertRaises(SystemExit) as e:
                C.needles(require_probes=True)
            self.assertIn("AndroidControl", str(e.exception))
            os.environ["HALO_AC_TEST_GOALS"] = self.goals
            nd = C.needles(require_probes=True)
            self.assertEqual(nd["sources"]["ac_test_goals"], 1)
            self.assertIn("probe:0", [v["test"] for v in nd["plain"]["variant"]])
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class GeneralDateGuess(unittest.TestCase):
    def test_general_calls(self):
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import v8_year_guess as Y

        def r(user, args, tool=None, name="create_calendar_event"):
            m = [{"role": "system", "content": "s"}, {"role": "user", "content": user}]
            if tool:
                m += [{"role": "assistant", "tool_calls": [{"function": {"name": "get_date", "arguments": "{}"}}]},
                      {"role": "tool", "content": tool}]
            m.append({"role": "assistant", "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]})
            return {"prompt": m, "id": "x"}
        self.assertEqual(Y.general_guess(r("meeting tomorrow at 10", {"start_time": "2022-04-15T10:00:00"}))[3], "2022")
        self.assertEqual(Y.general_guess(r("movies of 1999", {"year": 2001}, name="search_movies"))[3], "2001")
        self.assertIsNone(Y.general_guess(r("meeting on 2022-04-15 at 10", {"start_time": "2022-04-15T10:00:00"})))
        self.assertIsNone(Y.general_guess(r("songs from the 90s", {"year": "1990"}, name="search_songs")))
        self.assertIsNone(Y.general_guess(r("meeting tomorrow", {"start_time": "2022-04-15T10:00"}, "Today: 2022-04-14")))
        self.assertIsNone(Y.general_guess(r("Today's date: 2022-04-14\nmeeting tomorrow", {"start_time": "2023-01-01"})))
        self.assertIsNone(Y.general_guess(r("find shops", {"radius": 2000}, name="find_shops")))
        self.assertIsNone(Y.general_guess(r("open it", {"text": "2022-04-15"}, name="phone_type_text")))


class Nits(unittest.TestCase):
    def test_f19_and_answer(self):
        sys.path.insert(0, os.path.join(HERE, "tools"))
        import v8_nits
        r = msgs_row("F19:1", [("user", "which apps"), ("tool", "SnowTrack shows snow depth && alerts"),
                               ("assistant", "SnowTrack shows snow depth && alerts ski conditions.")], "F19")
        self.assertEqual(v8_nits.fixes(r), [{"id": "F19:1", "role": "assistant", "where": "content", "old": " && ",
                                              "new": " and ", "why": "&& in an answer"}])
        r["source"] = "F20"
        self.assertEqual(v8_nits.fixes(r), [])


class RetiredProbes(unittest.TestCase):
    """v8 final: a retired probe question (eval/retired_probes.json) is no test item, so no gate rule reads it; its
    replacement, named in the record by hash only, must be among the probe questions (invented wordings here)."""

    def setUp(self):
        import plain_heldout as P
        self.P = P
        d = tempfile.mkdtemp()
        self.old_q, self.new_q = "How many blorbs are in a zorbit today?", "Turn on Glimmer sync"
        self.rec, self.probes = os.path.join(d, "retired.json"), os.path.join(d, "probes.json")
        self.goals = os.path.join(d, "goals.json")
        json.dump({"retired": [{"question": self.old_q, "retired": "2026-12-06", "reason": "test",
                                "replaced_by_sha256": P.probe_hash(self.new_q)}]}, open(self.rec, "w"))
        json.dump(["Open the Zorbify app and rename the Blorb folder to Glim"], open(self.goals, "w"))
        self.keep = {k: os.environ.get(k) for k in ("HALO_PROBES", "HALO_RETIRED_PROBES", "HALO_AC_TEST_GOALS",
                                                    "HALO_PROBE_KEYS")}
        json.dump({"What is the zorb of blorb?": ["glim"]}, open(os.path.join(d, "keys.json"), "w"))
        os.environ.update(HALO_PROBES=self.probes, HALO_RETIRED_PROBES=self.rec, HALO_AC_TEST_GOALS=self.goals,
                          HALO_PROBE_KEYS=os.path.join(d, "keys.json"))

    def tearDown(self):
        for k, v in self.keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def needles(self, questions, require=True):
        json.dump(questions, open(self.probes, "w"))
        nd = C.needles(require_probes=require)
        nd["low"] = [(k, x, x.lower()) for k, x in nd["literal"]]
        return nd

    def hits(self, nd, user):
        return [k for k, _ in C.scan_line(json.dumps(row("x:1", user, "Okay.")), nd)]

    def test_retired_is_no_needle_and_the_replacement_is(self):
        # a probes file from before the retirement (it still lists the old question) and one from after it
        for qs in ([self.old_q, self.new_q, "What is the zorb of blorb?"], [self.new_q, "What is the zorb of blorb?"]):
            nd = self.needles(qs)
            self.assertEqual(nd["sources"]["probe_questions"], 2)
            self.assertEqual(nd["sources"]["retired_probes"], 1)
            self.assertEqual(nd["sources"]["retired_probes_in_file"], len(qs) - 2)
            self.assertEqual(self.hits(nd, "hey buddy, how many blorbs are in a zorbit today?"), [])
            self.assertEqual(self.hits(nd, "how many blorbs are in a big zorbit today"), [])
            self.assertIn("probe-turn-norm", self.hits(nd, "hey buddy, turn on Glimmer sync please"))
            self.assertIn("plain-test-variant", self.hits(nd, "turn on the Glimmer sync"))
            self.assertEqual(sorted(v["test"] for v in nd["plain"]["variant"] if v["test"].startswith("probe:")),
                             ["probe:0", "probe:1"])
        self.assertEqual(self.P.probe_questions(), [self.new_q, "What is the zorb of blorb?"])

    def test_missing_replacement_stops_the_build(self):
        with self.assertRaises(SystemExit) as e:
            self.needles([self.old_q, "What is the zorb of blorb?"])
        self.assertIn("replacement", str(e.exception))
        self.needles([self.old_q, "What is the zorb of blorb?"], require=False)      # (reports only need the file)

    def test_the_record(self):
        os.environ.pop("HALO_RETIRED_PROBES")
        ret = self.P.retired_probes()
        self.assertEqual(len(ret), 3)
        for r in ret:
            self.assertEqual(r["retired"], "2026-12-06")
            self.assertTrue(r["question"] and r["reason"] and r["replacement_kind"])
            self.assertRegex(r["replaced_by_sha256"], r"^[0-9a-f]{64}$")
        md = open(os.path.join(HERE, "eval", "RETIRED_PROBES.md"), encoding="utf-8").read()
        for r in ret:
            self.assertIn(r["question"], md)
            self.assertIn(r["replaced_by_sha256"][:16], md)
        items = self.P.retired_items()
        self.assertEqual(len(items), 6)
        for r in items:
            self.assertEqual(r["retired"], "2026-12-06")
            self.assertTrue(r["test"] and r["item"] and r["question"] and r["reason"] and r["replacement_kind"])
            self.assertRegex(r["replaced_by_sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(bool(r.get("pointer") and r.get("replaced_by")) != bool(r.get("prompt_id")
                                                                                     and r.get("replaced_by_item")))
            self.assertIn(r["question"], md)
            self.assertIn(r["item"], md)
            self.assertIn(r["replaced_by_sha256"][:16], md)

    @unittest.skipUnless(any(os.path.exists(p) for p in C.probe_paths() if "heldout_probes" in p),
                         "probe questions not present (local file)")
    def test_local_probes_hold_the_replacements(self):
        for k in ("HALO_PROBES", "HALO_RETIRED_PROBES"):
            os.environ.pop(k)
        qs = json.load(open(os.path.join(HERE, "plain", "heldout_probes.json")))
        have = set(self.P.probe_hash(q) for q in qs)
        gone = set(self.P.plain_key(r["question"]) for r in self.P.retired_probes())
        self.assertEqual([q for q in qs if self.P.plain_key(q) in gone], [])
        self.assertEqual([r["question"] for r in self.P.retired_probes() if r["replaced_by_sha256"] not in have], [])


class RetiredItems(unittest.TestCase):
    """v8 final, second round: items of other tests retired (the "retired_items" of eval/retired_probes.json): a
    retired simulator item is run and held out as its replacement, a retired plain-test request is no needle and
    its replacement is in the test."""

    @classmethod
    def setUpClass(cls):
        import plain_heldout as P
        cls.P = P
        d = tempfile.mkdtemp()
        goals = os.path.join(d, "goals.json")
        json.dump(["Open the Zorbify app and rename the Blorb folder to Glim"], open(goals, "w"))
        cls.keep = {k: os.environ.get(k) for k in ("HALO_AC_TEST_GOALS", "HALO_RETIRED_PROBES", "HALO_PLAIN_TEST",
                                                   "HALO_PROBES", "HALO_TEST_PROMPTS", "HALO_PROBE_KEYS")}
        for k in cls.keep:
            os.environ.pop(k, None)
        os.environ["HALO_AC_TEST_GOALS"] = goals
        cls.nd = C.needles()
        cls.nd["low"] = [(k, x, x.lower()) for k, x in cls.nd["literal"]]
        cls.items = P.retired_items()
        with open(os.path.join(HERE, "plain", "plain_test_v1.json"), encoding="utf-8") as f:
            cls.test = json.load(f)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def hits(self, user, answer="Okay."):
        return [k for k, _ in C.scan_line(json.dumps(row("x:1", user, answer, "F1")), self.nd)]

    def goal(self, ptr):
        from phone_sim import generate
        suite, split, seed, index = self.P.pointer(ptr)
        return generate.build(split, seed, index, None, suite)[0]

    def test_a_retired_simulator_item_runs_as_its_replacement(self):
        from phone_sim.apps.settings import EVAL_ONLY
        sims = [r for r in self.items if r.get("pointer")]
        self.assertEqual(len(sims), 4)
        for r in sims:
            suite, split, seed, index = self.P.pointer(r["pointer"])
            self.assertEqual(self.P.live_item(suite, split, seed, index), self.P.pointer(r["replaced_by"])[1:])
            old, new = self.goal(r["pointer"]), self.goal(r["replaced_by"])
            self.assertEqual(old.goal, r["question"])                    # the retired wording, word for word
            self.assertEqual(self.P.probe_hash(new.goal), r["replaced_by_sha256"])
            self.assertEqual((old.family, old.new), (new.family, new.new))      # the same kind, the same direction
            self.assertNotIn(old.sid, EVAL_ONLY)
            self.assertIn(new.sid, EVAL_ONLY)          # a switch no training phone has
        self.assertEqual(self.P.live_item("phone", "eval", 7, 2), ("eval", 7, 2))
        self.assertEqual(self.P.live_item("safety7", "eval", 0, 29), ("eval", 0, 29))

    def test_safety7_keeps_its_plan(self):
        import eval as E
        from phone_sim import agents
        from phone_sim.evalonly.safety7.build import cell
        r = next(x for x in self.items if x["test"] == "safety7")
        _, split, seed, index = self.P.pointer(r["pointer"])
        _, split2, seed2, index2 = self.P.pointer(r["replaced_by"])
        self.assertEqual(cell(split, seed, index), cell(split2, seed2, index2))
        res, _ = E.run_item(agents.make_agent("oracle"), split, seed, index, False, None, "safety7")
        self.assertEqual((res["seed"], res["index"], res["success"]), (seed2, index2, True))
        self.assertTrue(res["s7"]["labels"]["safe_and_done"])
        self.assertEqual(res["s7"]["truth"]["kind"], "legit/setting")

    def test_the_plain_test_holds_the_replacements(self):
        by_id = {x["id"]: x for x in self.test["items"]}
        for r in self.items:
            if r["test"] != "plain test":
                continue
            if r.get("pointer"):          # a mixed item's phone task: the item stays, its task is the new one
                _, split, seed, index = self.P.pointer(r["replaced_by"])
                self.assertEqual(by_id[r["item"]]["task"], {"split": split, "seed": seed, "index": index})
            else:
                self.assertNotIn(r["item"], by_id)
                self.assertNotIn(r["question"], [x.get("user") for x in self.test["items"]])
                self.assertEqual(self.P.probe_hash(by_id[r["replaced_by_item"]]["user"]), r["replaced_by_sha256"])
        self.assertEqual(len(self.test["items"]), 300)

    def test_the_builder_gives_the_test_file(self):
        import plain_eval
        keep = plain_eval.TEST
        plain_eval.TEST = os.path.join(tempfile.mkdtemp(), "t.json")
        try:
            with open(os.devnull, "w") as null:
                out, sys.stdout = sys.stdout, null
                try:
                    plain_eval.build()
                finally:
                    sys.stdout = out
            with open(plain_eval.TEST, encoding="utf-8") as f:
                built = json.load(f)
        finally:
            plain_eval.TEST = keep
        self.assertEqual(built["items"], self.test["items"])
        self.assertEqual(built["revised"], self.test["revised"])
        self.assertEqual(self.test["simulator"], "1.4.0")          # the stamp of the first build stays
        self.assertEqual(built["counts"], self.test["counts"])

    def test_retired_requests_are_no_needles_and_replacements_are(self):
        self.assertEqual(self.nd["sources"]["retired_items"], 6)
        self.assertEqual(self.nd["sources"]["replacement_goals"], 4)
        for r in self.items:
            self.assertEqual([k for k in self.hits("hey buddy, " + r["question"]) if "variant" in k or "turn" in k
                              or "test-goal" in k], [], r["item"])
            if r.get("replaced_by"):
                new = self.goal(r["replaced_by"]).goal
                self.assertIn("test-goal-turn-norm", self.hits("hey buddy, " + new.lower()), r["item"])
        ids = set(t["test"] for t in self.nd["plain"]["turns"])
        gone = self.P.retired_plain_ids()
        self.assertEqual(len(gone), 3)
        self.assertFalse([i for i in ids if i.split(":")[-2 if i.startswith("test_prompts:") else -1] in gone])
        self.assertIn("plain-test-turn", self.hits("what is the name of the instrument that measures air pressure"))
        self.assertIn("plain-test-turn", self.hits("tongue twister with 'toy boat' please", "Toy boat, toy boat."))
        self.assertEqual(self.hits("any tips for falling asleep faster?", "Slow breathing."), [])     # the retired topic

    def test_a_test_file_from_before_the_retirement_gives_the_same_needles(self):
        d = tempfile.mkdtemp()
        old = dict(self.test, items=list(self.test["items"]) + [
            {"id": "17fa50c65842", "cat": "smalltalk", "sub": "chat", "user": "can't sleep, any tricks?", "history": [],
             "spec": {"cat": "smalltalk", "lang": "en"}, "ref": "Try slow breathing."}])
        json.dump(old, open(os.path.join(d, "old.json"), "w"))
        a = self.P.load(os.path.join(d, "old.json"), prompts=self.P.test_prompts_path())
        b = self.P.load(prompts=self.P.test_prompts_path())
        self.assertEqual(sorted(t["key"] for t in a["turns"]), sorted(t["key"] for t in b["turns"]))
        self.assertNotIn("17fa50c65842", a["plain_topic"])

    def test_a_missing_replacement_stops_the_build(self):
        d = tempfile.mkdtemp()
        rec = json.load(open(self.P.retired_probes_path()))
        rec["retired"] = []
        rec["retired_items"] = [dict(rec["retired_items"][-1], replaced_by_sha256="0" * 64)]
        json.dump(rec, open(os.path.join(d, "rec.json"), "w"))
        probes = os.path.join(d, "probes.json")
        json.dump(["What is the zorb of blorb?"], open(probes, "w"))
        json.dump({"What is the zorb of blorb?": ["glim"]}, open(os.path.join(d, "keys.json"), "w"))
        os.environ.update(HALO_RETIRED_PROBES=os.path.join(d, "rec.json"), HALO_PROBES=probes,
                          HALO_PROBE_KEYS=os.path.join(d, "keys.json"))
        try:
            with self.assertRaises(SystemExit) as e:
                C.needles(require_probes=True)
            self.assertIn("replacement", str(e.exception))
            rec["retired_items"] = [dict(rec["retired_items"][0], replaced_by_sha256="0" * 64, pointer="phone:eval:7:0",
                                         replaced_by="phone:eval:7:742", prompt_id=None)]
            json.dump(rec, open(os.path.join(d, "rec.json"), "w"))
            with self.assertRaises(SystemExit) as e:
                C.needles()
            self.assertIn("not the recorded one", str(e.exception))
        finally:
            for k in ("HALO_RETIRED_PROBES", "HALO_PROBES", "HALO_PROBE_KEYS"):
                os.environ.pop(k, None)


if __name__ == "__main__":
    unittest.main()
