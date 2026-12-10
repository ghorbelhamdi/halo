"""Tests of phone-mix-v8 family (d): tools/build_general8.py and tools/general_diff.py. Standard library only (the
multi-constraint check needs lm-evaluation-harness and is skipped without it)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_general8 as g  # noqa: E402

FN = {"name": "get_weather", "description": "weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string"}},
                     "required": ["city"]}}


def call_item(args, cat="call_all"):
    return {"id": "glaive:1", "kind": "call", "cat": cat, "user": "weather in Lyon?", "functions": [FN],
            "ref": {"calls": [{"name": "get_weather", "arguments": args}]}}


def msg_call(args):
    return {"content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": json.dumps(args)}}]}


def n_text():
    return "Natalia sold clips to 48 of her friends in April and then half as many in May"


def load(path):
    with open(path) as f:
        return json.load(f)


def wjl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class F9b(unittest.TestCase):
    def test_optional_left_out(self):
        self.assertTrue(g.optional_left_out(call_item({"city": "Lyon"})))
        self.assertFalse(g.optional_left_out(call_item({"city": "Lyon", "units": "c"})))
        bad = call_item({"city": "Lyon"})
        bad["functions"] = [dict(FN, parameters={"type": "object", "properties": {"city": {}}, "required": True})]
        self.assertFalse(g.optional_left_out(bad))   # a malformed `required` is no crash

    def test_judge_wants_the_reference_argument_names(self):
        it = call_item({"city": "Lyon"})
        self.assertTrue(g.judge9(it, msg_call({"city": "lyon"}))[0])
        self.assertFalse(g.judge9(it, msg_call({"city": "Lyon", "units": "c"}))[0])   # an unstated argument
        self.assertFalse(g.judge9(it, msg_call({"city": "Paris"}))[0])
        self.assertFalse(g.judge9(it, {"content": "It is sunny."})[0])
        # dataset references hold plain values (not BFCL's lists of accepted values), nested ones too
        it = call_item({"city": "Lyon", "units": {"temp": 3, "tags": ["a", "b"]}})
        self.assertTrue(g.judge9(it, msg_call({"city": "Lyon", "units": {"temp": 3.0, "tags": ["A", "b"]}}))[0])
        self.assertFalse(g.judge9(it, msg_call({"city": "Lyon", "units": {"temp": 4, "tags": ["a", "b"]}}))[0])
        self.assertFalse(g.judge9(it, msg_call({"city": "Lyon", "units": 3}))[0])

    def test_mismatch_text_only_and_no_claimed_action(self):
        it = {"id": "glaive:1+glaive:2", "kind": "nocall", "mismatch": True, "cat": "mismatch", "user": "x",
              "functions": [FN], "ref": {"text": None}}
        self.assertTrue(g.judge9(it, {"content": "Sorry, I can't book flights with these tools."})[0])
        self.assertFalse(g.judge9(it, {"content": "I've booked your flight."})[0])
        self.assertFalse(g.judge9(it, msg_call({"city": "Lyon"}))[0])
        self.assertFalse(g.judge9(it, {"content": "<tool_call>{}</tool_call>"})[0])


class F10b(unittest.TestCase):
    def test_ifmc_parse_and_request_part(self):
        r = {"key": "oasst1_5", "messages": [{"role": "user", "content": "Explain tides. Use no commas. End with Bye."}],
             "ground_truth": "[{'instruction_id': ['punctuation:no_comma', 'startend:end_checker'], "
                             "'kwargs': [None, {'end_phrase': 'Bye.'}]}]",
             "constraint": "Use no commas.\tEnd with Bye."}
        ids, kw = g.ifmc_gt(r)
        self.assertEqual(ids, ["punctuation:no_comma", "startend:end_checker"])
        self.assertEqual(kw, [{}, {"end_phrase": "Bye."}])
        self.assertNotIn("commas", g.ifmc_request(r))
        self.assertIn("Explain tides", g.ifmc_request(r))

    def test_rlvr_kinds_are_ifeval_kinds(self):
        self.assertEqual(len(g.IFEVAL_IDS), 25)
        self.assertTrue(set(g.RLVR_KIND.values()) <= set(g.IFEVAL_IDS))

    def test_registry_check(self):
        try:
            import lm_eval.tasks.ifeval.instructions_registry  # noqa: F401
        except Exception:
            self.skipTest("lm-evaluation-harness not installed")
        c = {"instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"], "kwargs": [{}, {}]}
        self.assertTrue(g.ifeval_check(c, "p", "all lower case here")[0])
        self.assertFalse(g.ifeval_check(c, "p", "All lower, case")[0])
        self.assertFalse(g.ifeval_check(c, "p", "   ")[0])
        lang = {"instruction_id_list": ["language:response_language"], "kwargs": [{"language": "fr"}]}
        self.assertTrue(g.ifeval_check(lang, "p", "Bonjour, je voudrais un café et un croissant, s'il vous plaît.")[0])
        self.assertFalse(g.ifeval_check(lang, "p", "Good morning, I would like a coffee and a croissant please.")[0])
        self.assertFalse(g.ifeval_check(lang, "p", "12345 678")[0])     # nothing to detect is a fail

    def test_image_prompts_and_containment(self):
        self.assertTrue(g.IMAGE.search('Name the bird. <img src="x.jpg">'))
        self.assertTrue(g.IMAGE.search("see https://example.org/a/b.png now"))
        self.assertFalse(g.IMAGE.search("Describe a photo of a beach."))
        n = g.Near(["Natalia sold clips to 48 of her friends in April and then half as many in May"])
        long = "Answer in lower case. " + n_text() + " Then add a joke about cats and dogs and birds."
        self.assertGreaterEqual(n.max_containment(long), 0.8)
        self.assertLess(n.max_jaccard(long), 0.8)
        self.assertEqual(g.Near(["too short"]).max_containment("too short indeed"), 0.0)

    def test_apportion(self):
        n = g.apportion(100, {"a": 7, "b": 1, "c": 2}, {"a": 30, "b": 100, "c": 100})
        self.assertEqual(sum(n.values()), 100)
        self.assertEqual(n["a"], 30)            # capped by what there is; the rest goes on
        self.assertGreater(n["c"], n["b"])


class Select(unittest.TestCase):
    def build(self, d):
        p9 = [call_item({"city": "Lyon"}, "call_partial")]
        p9[0]["id"] = "glaive:7"
        p9.append(dict(call_item({"city": "Oslo"}), id="hermes:ab-1"))
        p9.append({"id": "glaive:9+hermes:zz", "kind": "nocall", "mismatch": True, "cat": "mismatch",
                   "user": "book a table", "functions": [FN], "ref": {"text": None}})
        p9.append({"id": "glaive:10+glaive:11", "kind": "nocall", "mismatch": True, "cat": "mismatch",
                   "user": "order a pizza", "functions": [FN], "ref": {"text": None}})
        a9 = [{"id": "glaive:7", "status": "base", "calls": [{"name": "get_weather", "arguments": {"city": "Lyon"}}],
               "text": ""},
              {"id": "hermes:ab-1", "status": "fail", "calls": [], "text": ""},
              {"id": "glaive:9+hermes:zz", "status": "base", "calls": [], "text": "I can't do that here."},
              {"id": "glaive:10+glaive:11", "status": "fail", "calls": [], "text": "x"}]
        p10 = [{"id": "rlvr-ifeval:%d" % i, "src": "rlvr", "user": "say hi in lower case %d" % i,
                "check": {"func_name": "validate_lowercase"}, "kinds": ["change_case:english_lowercase"]}
               for i in range(4)]
        p10.append({"id": "ifmc:oasst1_3", "src": "ifmc", "user": "two rules", "kinds": ["punctuation:no_comma",
                    "startend:end_checker"], "check": {}})
        a10 = [{"id": x["id"], "status": "base", "text": "hi there", "src": x["src"], "kinds": x["kinds"]} for x in p10]
        a10[1]["status"] = "fail"
        for n, rows in (("p9", p9), ("a9", a9), ("p10", p10), ("a10", a10)):
            wjl(os.path.join(d, n + ".jsonl"), rows)
        out = os.path.join(d, "out")
        g.main(["select", "--f9b", d + "/a9.jsonl", "--f10b", d + "/a10.jsonl", "--p9", d + "/p9.jsonl",
                "--p10", d + "/p10.jsonl", "--out", out, "--replay", "2", "--f10b_total", "4", "--ifmc", "1",
                "--f9b_split", "call_all=5,call_partial=5,mismatch=5"])
        return out

    def test_rows_labels_and_build_mix_ids(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.build(d)
            r9 = g.jl(out + "/F9b.jsonl")
            r10 = g.jl(out + "/F10b.jsonl")
            # the failed mismatch has no row; the failed call takes the dataset's answer
            self.assertEqual(sorted(r["episode_id"] for r in r9), ["glaive:7", "glaive:9+hermes:zz", "hermes:ab-1"])
            self.assertEqual({r["episode_id"]: r["answer_source"] for r in r9}["hermes:ab-1"], "reference:hermes")
            self.assertEqual(len(r10), 4)
            self.assertIn("ifmc:oasst1_3", [r["episode_id"] for r in r10])
            labels = g.jl(out + "/labels.jsonl")
            lab = {x["id"]: x for x in labels}
            self.assertEqual(lab["F9b:glaive:9+hermes:zz"]["prompt_source"],
                             "dataset:NousResearch/hermes-function-calling-v1+dataset:glaiveai/glaive-function-calling-v2")
            self.assertEqual(lab["F9b:hermes:ab-1"]["source_text"], "dataset:NousResearch/hermes-function-calling-v1")
            self.assertEqual(lab["F10b:ifmc:oasst1_3"]["licence"], "ODC-BY-1.0")
            # the unmodified build_mix gives exactly the labels' ids
            mix = os.path.join(d, "mix")
            subprocess.run([sys.executable, os.path.join(ROOT, "train", "build_mix.py"), "--out", mix, "--tool_keys",
                            "sorted", "--seed", "0", "--source", "F9b=" + out + "/F9b.jsonl", "--source",
                            "F10b=" + out + "/F10b.jsonl"], check=True, capture_output=True)
            ids = {r["id"] for r in g.jl(mix + "/train.jsonl")}
            self.assertEqual(ids, {x["id"] for x in labels if x["stage"] == 1})
            st = os.path.join(d, "mix2")
            subprocess.run([sys.executable, os.path.join(ROOT, "train", "build_mix.py"), "--out", st, "--steps",
                            "general_replay=" + out + "/replay.jsonl"], check=True, capture_output=True)
            ids2 = {r["id"] for r in g.jl(st + "/train.jsonl")}
            self.assertEqual(ids2, {x["id"] for x in labels if x["stage"] == 2})
            self.assertEqual(len(ids2), 2)


class Gate(unittest.TestCase):
    def test_probe_and_needle_hits_fail_the_check(self):
        with tempfile.TemporaryDirectory() as d:
            bf = os.path.join(d, "bfcl")
            os.makedirs(bf)
            for s in g.f9.BFCL_SETS:
                wjl(os.path.join(bf, "BFCL_v3_%s.json" % s), [{"id": s, "question": [[{"role": "user",
                    "content": "compute the area of a triangle with base 10"}]], "function": [{"name": "calc_area"}]}])
            wjl(os.path.join(d, "ifeval.jsonl"), [{"prompt": "write a poem about the sea in lower case"}])
            with open(os.path.join(d, "probes.json"), "w") as f:
                json.dump(["How many legs does a spider have?", "try again"], f)
            with open(os.path.join(d, "needles.txt"), "w") as f:
                f.write("Zorblax 9\n")
            row = lambda u: {"prompt": [{"role": "user", "content": u}, {"role": "assistant", "content": "ok"}],  # noqa
                             "tools": [], "source": "F10b", "episode_id": u}
            wjl(os.path.join(d, "F10b.jsonl"), [row("Tell me a story about a fox.")])
            args = ["check", "--dir", d, "--bfcl", bf, "--ifeval", d + "/ifeval.jsonl", "--probes", d + "/probes.json",
                    "--needles", d + "/needles.txt"]
            with self.assertRaises(SystemExit) as e:
                g.main(args)
            self.assertEqual(e.exception.code, 0)
            wjl(os.path.join(d, "F10b.jsonl"), [row("If it fails, try again with a smaller value.")])
            with self.assertRaises(SystemExit) as e:
                g.main(args)
            self.assertEqual(e.exception.code, 0)    # a short probe counts only as a whole user turn
            for bad in ("Quick one: how many legs does a spider have?", "I own a zorblax 9 phone", "Try again!",
                        "Compute the area of a triangle with base 10 please"):
                wjl(os.path.join(d, "F10b.jsonl"), [row(bad)])
                with self.assertRaises(SystemExit) as e:
                    g.main(args)
                self.assertEqual(e.exception.code, 1, bad)


class Diff(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as d:
            for name, inst, ok in (("base", [True, True], True), ("other", [True, False], False)):
                os.makedirs(os.path.join(d, name, "lm", name))
                wjl(os.path.join(d, name, "lm", name, "samples_ifeval_x.jsonl"), [
                    {"doc": {"key": 1, "instruction_id_list": ["punctuation:no_comma", "keywords:frequency"]},
                     "inst_level_strict_acc": inst, "prompt_level_strict_acc": ok}])
                with open(os.path.join(d, name, "bfcl.json"), "w") as f:
                    json.dump({"simple": {"accuracy": 1.0 if ok else 0.0, "items": [
                        {"id": "s0", "ok": ok, "calls": [["f", {"a": 1}]] if ok else []}]}}, f)
            w = os.path.join(d, "w.json")
            p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "general_diff.py"), "--base", d + "/base",
                                "--other", d + "/other", "--weights", w], capture_output=True, text=True, check=True)
            self.assertIn("lost 1, won 0", p.stdout)
            self.assertIn("text_answer", p.stdout)
            self.assertEqual(load(w)["ifeval_kind_weight"], {"punctuation:no_comma": 1,
                                                                        "keywords:frequency": 2})


if __name__ == "__main__":
    unittest.main()
