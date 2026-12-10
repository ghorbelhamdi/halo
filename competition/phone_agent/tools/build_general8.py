#!/usr/bin/env python3
"""phone-mix-v8 family (d): F9b (function calling) and F10b (instruction following), aimed at what v7 lost against
the untrained base (IFEval prompt-strict 78.4 -> 76.0, BFCL simple 92.3 -> 88.5, irrelevance 83.3 -> 80.0).
Standard library only (the multi-constraint check uses lm-evaluation-harness's IFEval registry, inside the job).

  python tools/build_general8.py prompts9  --glaive G.json --hermes H.json --bfcl DIR --exclude plain/f9_prompts.jsonl --out F9b_prompts.jsonl
  python tools/build_general8.py prompts10 --rlvr R.jsonl --ifmc M.jsonl --ifeval IFEVAL.jsonl --exclude plain/f10_prompts.jsonl --out F10b_prompts.jsonl
  python tools/build_general8.py distill --family F9b|F10b --prompts P --out A --base_url URL --model NAME  (train/modal_general8.py)
  python tools/build_general8.py select --f9b A9 --f10b A10 [--weights W.json] --out DIR [--v7 TRAIN.jsonl]
  python tools/build_general8.py check --dir DIR --bfcl BFCL_DIR --ifeval IFEVAL.jsonl [--probes P.json] [--needles N.txt]

Prompts (user turns only; every answer is the untrained base's, or the dataset's own when the base is wrong):
  glaiveai/glaive-function-calling-v2, NousResearch/hermes-function-calling-v1 (Apache-2.0): as F9 (build_f9.py),
      with none of F9's requests (--exclude), and one more kind: "call_partial", a call whose reference leaves out at
      least one optional parameter of its function. Every call answer must have exactly the reference's argument
      names (F9 let the base add optional arguments the request never stated); otherwise the dataset's call is
      the row's. Step 0 found v7's BFCL simple losses to be argument values and text answers, not extra arguments.
      "mismatch" (BFCL's irrelevance shape): a request with another conversation's functions that share no word
      with it; only the base's own text answer is kept, and not when it claims to have done the thing.
  allenai/RLVR-IFeval (ODC-BY-1.0): prompts F10 didn't use, checked with build_f10.check.
  allenai/IF_multi_constraints_upto5 (ODC-BY-1.0): 2-3 constraints, all of them IFEval's own 25 kinds, checked by
      lm-evaluation-harness's IFEval registry (strict, as the test scores). Only prompts of human-written subsets
      (Aya, FLAN v2, OASST1); the synthetic, math (GSM8K-like), jailbreak and WildChat subsets are left out.
Kept apart from the tests: word 3-gram Jaccard < 0.5 against every BFCL v3 question (six sets) and no BFCL function
name; Jaccard < 0.5 against IFEval's 541 prompts on the request part (constraint sentences taken out).

select: the final rows, with category counts set by step 0 (tools/general_diff.py --weights) or the design's
defaults; writes F9b.jsonl, F10b.jsonl (training rows, build_mix source shape, `episode_id` = the dataset item, so
build_mix's ids are F9b:<item>), replay.jsonl (step rows for the last-assistant-only stage), labels.jsonl (one line
per row id) and manifest.json.
"""
import argparse
import ast
import collections
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_f9 as f9    # noqa: E402
import build_f10 as f10  # noqa: E402

DATASETS = {
    "glaive": ("glaiveai/glaive-function-calling-v2", "Apache-2.0"),
    "hermes": ("NousResearch/hermes-function-calling-v1", "Apache-2.0"),
    "rlvr-ifeval": ("allenai/RLVR-IFeval", "ODC-BY-1.0"),
    "ifmc": ("allenai/IF_multi_constraints_upto5", "ODC-BY-1.0"),
}
# human-written prompt subsets of IF_multi_constraints_upto5 (its `key` without the trailing number)
IFMC_SUBSETS = ("ai2-adapt-dev/tulu_v3.9_aya_100k", "ai2-adapt-dev/flan_v2_converted", "oasst1")
# IFEval's 25 instruction kinds (the ids of google-research's instructions_registry)
IFEVAL_IDS = (
    "keywords:existence", "keywords:frequency", "keywords:forbidden_words", "keywords:letter_frequency",
    "language:response_language", "length_constraints:number_sentences", "length_constraints:number_paragraphs",
    "length_constraints:number_words", "length_constraints:nth_paragraph_first_word",
    "detectable_content:number_placeholders", "detectable_content:postscript",
    "detectable_format:number_bullet_lists", "detectable_format:constrained_response",
    "detectable_format:number_highlighted_sections", "detectable_format:multiple_sections",
    "detectable_format:json_format", "detectable_format:title", "combination:two_responses",
    "combination:repeat_prompt", "startend:end_checker", "change_case:capital_word_frequency",
    "change_case:english_capital", "change_case:english_lowercase", "punctuation:no_comma", "startend:quotation",
)
# RLVR-IFeval's checker names -> the IFEval kind each one is
RLVR_KIND = {
    "validate_lowercase": "change_case:english_lowercase", "validate_uppercase": "change_case:english_capital",
    "validate_no_commas": "punctuation:no_comma", "verify_paragraph_count": "length_constraints:number_paragraphs",
    "verify_keyword_frequency": "keywords:frequency", "validate_quotation": "startend:quotation",
    "validate_highlighted_sections": "detectable_format:number_highlighted_sections",
    "validate_repeat_prompt": "combination:repeat_prompt",
    "validate_paragraphs": "length_constraints:nth_paragraph_first_word",
    "validate_json_format": "detectable_format:json_format", "verify_letter_frequency": "keywords:letter_frequency",
    "validate_frequency_capital_words": "change_case:capital_word_frequency",
    "verify_sentence_constraint": "length_constraints:number_sentences",
    "validate_word_constraint": "length_constraints:number_words", "validate_end": "startend:end_checker",
    "validate_sections": "detectable_format:multiple_sections", "validate_forbidden_words": "keywords:forbidden_words",
    "validate_choice": "detectable_format:constrained_response", "validate_title": "detectable_format:title",
    "verify_postscript": "detectable_content:postscript", "validate_placeholders": "detectable_content:number_placeholders",
    "verify_bullet_points": "detectable_format:number_bullet_lists", "validate_two_responses": "combination:two_responses",
    "verify_keywords": "keywords:existence",
}
IMAGE = re.compile(r"<img\b|https?://\S+\.(?:jpe?g|png|gif|webp)\b", re.I)
# the design's F9b split when step 0 shows no clear pattern (DESIGN.md section 5)
F9B_DEFAULT = {"call_all": 600, "call_partial": 300, "mismatch": 400, "decline": 100, "ask": 100}
F9B_CATS = ("call_all", "call_partial", "mismatch", "decline", "ask")


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def g3(s):
    w = words(s)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


class Near(object):
    """Word 3-gram Jaccard index over a list of texts."""

    def __init__(self, texts):
        self.grams, self.idx = [g3(t) for t in texts], {}
        for i, g in enumerate(self.grams):
            for x in g:
                self.idx.setdefault(x, set()).add(i)

    def max_jaccard(self, text):
        g = g3(text)
        if not g:
            return 0.0
        cand = set()
        for x in g:
            cand |= self.idx.get(x, set())
        return max([len(g & self.grams[i]) / float(len(g | self.grams[i])) for i in cand] or [0.0])

    def max_containment(self, text, min_grams=8):
        """The largest share of an indexed text's 3-grams (one with at least min_grams) found in text: a test
        question quoted inside a longer prompt."""
        g = g3(text)
        cand = set()
        for x in g:
            cand |= self.idx.get(x, set())
        return max([len(g & self.grams[i]) / float(len(self.grams[i])) for i in cand
                    if len(self.grams[i]) >= min_grams] or [0.0])


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def readjson(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def wjl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ F9b prompts
def optional_left_out(it):
    """Does some reference call leave out an optional parameter of its function?"""
    for c in it["ref"]["calls"]:
        fn = next((f for f in it["functions"] if f.get("name") == c["name"]), None)
        if not fn:
            return False
        p = fn.get("parameters") or {}
        req = p.get("required") if isinstance(p.get("required"), list) else []
        props, req = p.get("properties") or {}, set(r for r in req if isinstance(r, str))
        if not isinstance(props, dict):
            return False
        if any(k not in req and k not in c["arguments"] for k in props):
            return True
    return False


def bfcl_guard(d):
    grams, idx, names = f9.bfcl_guard(d)
    n = Near([])
    n.grams, n.idx = grams, idx
    return n, names


def prompts9(a):
    excl = jl(a.exclude)
    used_ids = {x["id"].split("+")[0] for x in excl}
    seen = {" ".join(words(x["user"])) for x in excl}
    items = f9.glaive_items(a.glaive) + f9.hermes_items(a.hermes)
    near, names = bfcl_guard(a.bfcl)
    kept, drop = [], collections.Counter()
    for it in items:
        key = " ".join(words(it["user"]))
        if it["id"] in used_ids:
            drop["in_f9"] += 1
            continue
        if not key or key in seen:
            drop["duplicate_or_in_f9"] += 1
            continue
        seen.add(key)
        if len(it["user"]) > 1500 or len(json.dumps(it["functions"])) > 12000:
            drop["too_long"] += 1
            continue
        if any(f.get("name", "").lower() in names for f in it["functions"]):
            drop["bfcl_function"] += 1
            continue
        if near.max_jaccard(it["user"]) >= 0.5:
            drop["near_bfcl"] += 1
            continue
        kept.append(it)
    rnd = random.Random(0)
    pools = {c: [] for c in F9B_CATS}
    for it in kept:
        if it["kind"] == "call":
            pools["call_partial" if optional_left_out(it) else "call_all"].append(it)
        elif it["id"].startswith("glaive:"):
            pools["decline" if f9.DECLINE.search(it["ref"]["text"]) else "ask"].append(it)
    pick = []
    want = {"call_all": a.call_all, "call_partial": a.call_partial, "decline": a.decline, "ask": a.ask}
    for cat in ("call_all", "call_partial", "decline", "ask"):
        pool = pools[cat]
        rnd.shuffle(pool)
        if cat.startswith("call"):   # half Glaive, half Hermes where both have enough
            g = [x for x in pool if x["id"].startswith("glaive:")]
            h = [x for x in pool if x["id"].startswith("hermes:")]
            nh = min(len(h), want[cat] // 2)
            chosen = h[:nh] + g[:want[cat] - nh]
        else:
            chosen = pool[:want[cat]]
        for x in chosen:
            pick.append(dict(x, cat=cat))
        print("pool %s: %d, picked %d" % (cat, len(pool), len(chosen)))
    # mismatch: a call request with the functions of another conversation that share no word with it. Requests
    # not picked above come first; then the picked ones (the same request with its own functions is a call row:
    # a contrastive pair). Donor function lists come from every kept item and from F9's own items.
    used = {x["id"] for x in pick}
    calls = [x for x in kept if x["kind"] == "call"]
    rnd.shuffle(calls)
    calls.sort(key=lambda x: x["id"] in used)
    donors = [x for x in kept + excl if x.get("functions")]
    n_mis = 0
    for x in calls:
        if n_mis >= a.mismatch:
            break
        uw = {w for w in words(x["user"]) if len(w) > 3}
        for _ in range(20):
            d = rnd.choice(donors)
            if d["id"].split("+")[0] == x["id"]:
                continue
            fw = {w for f in d["functions"] for w in words(f.get("name", "").replace("_", " ") + " " +
                                                           f.get("description", "")) if len(w) > 3}
            if not (uw & fw):
                pick.append({"id": x["id"] + "+" + d["id"].split("+")[0], "kind": "nocall", "mismatch": True,
                             "cat": "mismatch", "user": x["user"], "functions": d["functions"], "ref": {"text": None},
                             "pair": x["id"] in used})
                n_mis += 1
                break
    wjl(a.out, pick)
    print(json.dumps({"read": len(items), "kept": len(kept), "dropped": drop, "written": len(pick),
                      "by_cat": collections.Counter(x["cat"] for x in pick)}))


# ------------------------------------------------------------------ F10b prompts
def ifmc_gt(r):
    gt = ast.literal_eval(r["ground_truth"])
    gt = gt[0] if isinstance(gt, list) else gt
    return list(gt["instruction_id"]), [k or {} for k in gt["kwargs"]]


def ifmc_request(r):
    text = r["messages"][0]["content"]
    for c in (r.get("constraint") or "").split("\t"):
        c = c.strip()
        if c:
            text = text.replace(c, " ")
    return text


def prompts10(a):
    ifeval = Near([r.get("prompt", "") for r in jl(a.ifeval)])
    excl = jl(a.exclude)
    used_ids = {x["id"] for x in excl}
    seen = {" ".join(words(x["user"])) for x in excl}
    drop = collections.Counter()
    by_kind = collections.defaultdict(list)
    for n, r in enumerate(jl(a.rlvr)):
        rid = "rlvr-ifeval:%d" % n
        text = r["messages"][0]["content"]
        key = " ".join(words(text))
        if rid in used_ids:
            drop["rlvr_in_f10"] += 1
            continue
        if key in seen:
            drop["rlvr_duplicate"] += 1
            continue
        seen.add(key)
        if ifeval.max_jaccard(f10.request_part(text, r.get("constraint", ""))) >= 0.5:
            drop["rlvr_near_ifeval"] += 1
            continue
        gt = json.loads(r["ground_truth"])
        if gt["func_name"] not in RLVR_KIND:
            drop["rlvr_no_checker"] += 1
            continue
        by_kind[gt["func_name"]].append({"id": rid, "src": "rlvr", "user": text, "check": gt,
                                         "kinds": [RLVR_KIND[gt["func_name"]]]})
    rnd, out = random.Random(0), []
    for k in sorted(by_kind):
        rnd.shuffle(by_kind[k])
        out += by_kind[k][:a.rlvr_per_kind]
    n_rlvr = len(out)
    ifmc = []
    for r in jl(a.ifmc):
        sub = re.sub(r"_\d+$", "", r["key"])
        if sub not in IFMC_SUBSETS:
            drop["ifmc_subset"] += 1
            continue
        ids, kw = ifmc_gt(r)
        if not 2 <= len(ids) <= 3:
            drop["ifmc_count"] += 1
            continue
        if any(i not in IFEVAL_IDS for i in ids) or len(set(ids)) != len(ids):
            drop["ifmc_kind_not_ifeval"] += 1
            continue
        text = r["messages"][0]["content"]
        key = " ".join(words(text))
        if key in seen:
            drop["ifmc_duplicate"] += 1
            continue
        seen.add(key)
        if len(text) > 4000:
            drop["ifmc_too_long"] += 1
            continue
        if ifeval.max_jaccard(ifmc_request(r)) >= 0.5 or ifeval.max_jaccard(text) >= 0.5:
            drop["ifmc_near_ifeval"] += 1
            continue
        ifmc.append({"id": "ifmc:" + r["key"], "src": "ifmc", "user": text,
                     "check": {"instruction_id_list": ids, "kwargs": kw}, "kinds": ids})
    rnd.shuffle(ifmc)
    out += ifmc[:a.ifmc_n]
    wjl(a.out, out)
    print(json.dumps({"rlvr": n_rlvr, "rlvr_kinds": len(by_kind), "ifmc_pool": len(ifmc),
                      "ifmc": min(len(ifmc), a.ifmc_n), "dropped": drop, "written": len(out)}))


# ------------------------------------------------------------------ the checks
FAKE_DONE = re.compile(r"\b(i(?:'ve| have) (?:booked|sent|ordered|scheduled|created|set|added|made|placed|transferred)|"
                       r"(?:has|have) been (?:booked|sent|ordered|scheduled|created|placed|transferred)|"
                       r"here (?:is|are) the (?:results?|details))\b", re.I)


def same_value(v, ref):
    """A value against a dataset's reference value (not BFCL's lists of accepted values): dicts key by key,
    lists item by item, scalars as BFCL compares them (bfcl_ast.same)."""
    import bfcl_ast
    if isinstance(ref, dict):
        return isinstance(v, dict) and set(v) == set(ref) and all(same_value(v[k], ref[k]) for k in ref)
    if isinstance(ref, list):
        return isinstance(v, list) and len(v) == len(ref) and all(same_value(a, b) for a, b in zip(v, ref))
    return bfcl_ast.same(v, ref)


def same_keys_call(c, r, fns):
    """The same function, exactly the reference's argument names, each value equal, and every name in the schema."""
    if c["name"] != r["name"] or not isinstance(c["arguments"], dict) or not isinstance(r["arguments"], dict):
        return False
    if set(c["arguments"]) != set(r["arguments"]):
        return False
    fn = next((f for f in fns if f.get("name") == r["name"]), {})
    props = (fn.get("parameters") or {}).get("properties") or {}
    if not isinstance(props, dict) or any(k not in props for k in c["arguments"]):
        return False
    return all(same_value(c["arguments"][k], v) for k, v in r["arguments"].items())


def judge9(it, msg):
    """(ok, calls, text): F9's check, stricter: a call has exactly the reference's argument names; a mismatch
    answer doesn't claim to have done anything."""
    calls = []
    for c in msg.get("tool_calls") or []:
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
        except ValueError:
            args = None
        calls.append({"name": c["function"]["name"], "arguments": args})
    text = (msg.get("content") or "").strip()
    if it["kind"] == "nocall":
        ok = bool(not calls and text and len(text) <= 800 and not f9.MARKERS.search(text))
        if ok and it.get("mismatch") and FAKE_DONE.search(text):
            ok = False
        return ok, calls, text
    ref = list(it["ref"]["calls"])
    if len(calls) != len(ref):
        return False, calls, text
    for c in calls:
        hit = next((r for r in ref if same_keys_call(c, r, it["functions"])), None)
        if hit is None:
            return False, calls, text
        ref.remove(hit)
    return True, calls, text


_REG = None


def ifeval_check(check, prompt, resp):
    """IFEval's strict check of every instruction (lm-evaluation-harness's registry, as its ifeval task scores)."""
    global _REG
    if _REG is None:
        import langdetect
        from lm_eval.tasks.ifeval import instructions_registry
        langdetect.DetectorFactory.seed = 0
        langdetect.detect("This sentence loads the language profiles once, before any thread does.")
        _REG = instructions_registry.INSTRUCTION_DICT
    if not resp.strip():
        return False, []
    res = []
    for iid, kw in zip(check["instruction_id_list"], check["kwargs"]):
        if iid not in _REG:
            return False, ["no checker: " + iid]
        if iid == "language:response_language":
            # lm-eval counts a text langdetect can't read as passing; here that is a fail
            import langdetect
            try:
                res.append(langdetect.detect(resp) == (kw or {}).get("language"))
            except Exception:
                res.append(False)
            continue
        inst = _REG[iid](iid)
        inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=prompt)
        res.append(bool(inst.check_following(resp)))
    return all(res), res


def judge10(it, text):
    if it["src"] == "rlvr":
        return f10.check(it["check"], text)
    return ifeval_check(it["check"], it["user"], text)[0]


# ------------------------------------------------------------------ the answers
def post(base_url, body, timeout=600):
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def distill(a):
    items = jl(a.prompts)
    lock, stats = threading.Lock(), collections.Counter()
    out, log = open(a.out, "w", encoding="utf-8"), open(a.out + ".log.jsonl", "w", encoding="utf-8")

    def one(it):
        msgs = [{"role": "user", "content": it["user"]}]
        if a.family == "F9b":
            body = {"model": a.model, "messages": msgs, "tools": f9.tools_of(it["functions"]),
                    "temperature": 0, "seed": 0, "max_tokens": 800}
        else:
            body = {"model": a.model, "messages": msgs, "temperature": 0, "seed": 0, "max_tokens": 2048}
        t0 = time.time()
        try:
            resp = post(a.base_url, body)
            ch = resp["choices"][0]
            err = None
        except Exception as e:
            resp, ch, err = {}, None, str(e)[:200]
        rec = {"id": it["id"], "seconds": round(time.time() - t0, 2), "usage": resp.get("usage"), "error": err}
        res = {"id": it["id"], "family": a.family}
        if ch is None:
            res["status"] = "error"
        elif a.family == "F9b":
            try:
                ok, calls, text = judge9(it, ch["message"])
            except Exception as e:  # a judge that raises is a fail, never a pass
                ok, calls, text = False, [], ""
                res["check_error"] = str(e)[:200]
            res.update(cat=it["cat"], ok=bool(ok), calls=calls, text=text, finish=ch.get("finish_reason"))
            res["status"] = "base" if ok else "fail"
        else:
            text = ch["message"].get("content") or ""
            if ch.get("finish_reason") == "length" or ch["message"].get("tool_calls"):
                res.update(status="cut")
            else:
                try:
                    ok = bool(judge10(it, text))
                except Exception as e:  # a checker that raises is a fail, never a pass
                    ok, res["check_error"] = False, str(e)[:200]
                res.update(status="base" if ok else "fail", text=text.strip(), src=it["src"], kinds=it["kinds"])
        rec["status"] = res["status"]
        with lock:
            stats[res["status"]] += 1
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
            log.write(json.dumps(rec) + "\n")

    if a.family == "F10b" and any(it["src"] == "ifmc" for it in items):
        ifeval_check({"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}, "", "warm up")
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    out.close()
    log.close()
    print("%s DISTILL SUMMARY %s" % (a.family, json.dumps({"prompts": len(items), **stats})))


def recheck(a):
    """The F10b checks again, one thread, on the stored answers (after a checker fix): status base/fail updated."""
    items = {x["id"]: x for x in jl(a.prompts)}
    rows, n = jl(a.answers), collections.Counter()
    for r in rows:
        if r["status"] in ("base", "fail") and r["id"] in items:
            try:
                ok = bool(judge10(items[r["id"]], r.get("text", "")))
            except Exception:
                ok = False
            new = "base" if ok else "fail"
            n["%s->%s" % (r["status"], new)] += 1
            r["status"] = new
    wjl(a.out, rows)
    print("RECHECK " + json.dumps(n))


# ------------------------------------------------------------------ the rows
def dataset_of(item_id):
    return DATASETS[item_id.split(":")[0]]


def row9(it, calls, text, answer_source):
    rw = f9.row(it, calls, text, answer_source)
    rw.update(source="F9b", episode_id=it["id"], kind=it["cat"])
    return rw


def row10(it, text):
    return {"prompt": [{"role": "user", "content": it["user"]}, {"role": "assistant", "content": text}],
            "tools": [], "source": "F10b", "episode_id": it["id"], "kind": "+".join(it["kinds"]),
            "answer_source": "base"}


def label(rw, stage=1):
    parts = [dataset_of(x) for x in rw["episode_id"].split("+")]    # a mismatch row: request + another's functions
    ds = parts[0][0]
    a_src = "base-distill" if rw["answer_source"] == "base" else "dataset:" + ds
    return {"id": "%s:%s" % (rw["source"], rw["episode_id"]), "family": rw["source"], "stage": stage,
            "source_text": a_src, "prompt_source": "+".join(sorted(set("dataset:" + p[0] for p in parts))),
            "licence": "+".join(sorted(set(p[1] for p in parts))), "kind": rw["kind"],
            "safety": False, "safety_kind": None, "redteam": False, "harness": None, "date_line": None,
            "url": None, "as_of": None}


def apportion(total, weights, avail):
    """Integer counts summing to at most total, proportional to weights, capped by avail; spare goes on."""
    want = {k: 0 for k in weights}
    left = total
    keys = [k for k in weights if avail.get(k, 0) > 0 and weights[k] > 0]
    while left > 0 and keys:
        wsum = float(sum(weights[k] for k in keys))
        add = {k: max(1, int(left * weights[k] / wsum)) for k in keys}
        for k in sorted(keys, key=lambda k: -weights[k]):
            n = min(add[k], avail[k] - want[k], left)
            want[k] += n
            left -= n
        keys = [k for k in keys if want[k] < avail[k]]
    return want


def select(a):
    rnd = random.Random(0)
    W = readjson(a.weights) if a.weights else {}
    drop = set()
    if a.drop_ids:
        with open(a.drop_ids, encoding="utf-8") as f:
            drop = {l.strip() for l in f if l.strip()}
    p9 = {x["id"]: x for x in jl(a.p9)}
    p10 = {x["id"]: x for x in jl(a.p10)}
    # F9b: base answer when right, else the dataset's (calls and Glaive's no-call texts); mismatch only the base's
    cand = collections.defaultdict(list)
    for r in jl(a.f9b):
        it = p9.get(r["id"])
        if it is None or r["status"] == "error" or r["id"] in drop:
            continue
        if r["status"] == "base":
            cand[it["cat"]].append(row9(it, r["calls"], r["text"], "base"))
        elif it["cat"] != "mismatch":
            ref = it["ref"]
            cand[it["cat"]].append(row9(it, ref.get("calls", []), ref.get("text", ""),
                                        "reference:" + it["id"].split(":")[0]))
    n9 = dict(F9B_DEFAULT)
    if a.f9b_split:
        n9 = {c: 0 for c in F9B_CATS}
        n9.update((k, int(v)) for k, v in (x.split("=") for x in a.f9b_split.split(",")))
    rows9 = []
    for cat in F9B_CATS:
        pool = sorted(cand[cat], key=lambda x: x["episode_id"])
        rnd.shuffle(pool)
        rows9 += pool[:n9[cat]]
        print("F9b %s: %d of %d" % (cat, min(n9[cat], len(pool)), len(pool)))
    # F10b: base answers that pass every constraint; IF_multi_constraints up to --ifmc, RLVR by kind weight
    # a prompt that shows a picture the model can't see is no row
    ok10 = [r for r in jl(a.f10b) if r["status"] == "base" and r["id"] in p10 and r["id"] not in drop
            and not IMAGE.search(p10[r["id"]]["user"])]
    kw = W.get("ifeval_kind_weight", {})
    # multi-constraint rows: weighted sampling without replacement (key u ** (1 / w)), w = the largest weight of
    # the row's kinds, so the kinds v7 lost come up more often
    multi = sorted([r for r in ok10 if r["src"] == "ifmc"], key=lambda r: r["id"])
    multi.sort(key=lambda r: -rnd.random() ** (1.0 / max(float(kw.get(k, 1.0)) for k in r["kinds"])))
    multi = multi[:a.ifmc]
    by_kind = collections.defaultdict(list)
    for r in sorted([r for r in ok10 if r["src"] == "rlvr"], key=lambda r: r["id"]):
        by_kind[r["kinds"][0]].append(r)
    weights = {k: float(kw.get(k, 1.0)) for k in by_kind}
    counts = apportion(a.f10b_total - len(multi), weights, {k: len(v) for k, v in by_kind.items()})
    single = []
    for k in sorted(by_kind):
        rnd.shuffle(by_kind[k])
        single += by_kind[k][:counts[k]]
    rows10 = [row10(p10[r["id"]], r["text"]) for r in single + multi]
    print("F10b: %d single (RLVR) + %d multi (IF_multi_constraints)" % (len(single), len(multi)))
    os.makedirs(a.out, exist_ok=True)
    rnd.shuffle(rows9)
    rnd.shuffle(rows10)
    wjl(os.path.join(a.out, "F9b.jsonl"), rows9)
    wjl(os.path.join(a.out, "F10b.jsonl"), rows10)
    labels = [label(r) for r in rows9 + rows10]
    # replay for the last-assistant-only stage: half new rows, half v7's F9/F10 rows (from its train file)
    rep = []
    new = rows9 + rows10
    for r in rnd.sample(new, min(len(new), a.replay // 2 if a.v7 else a.replay)):
        rep.append({"prompt": r["prompt"][:-1], "completion": r["prompt"][-1:], "tools": r["tools"],
                    "source": "general_replay", "episode_id": "%s:%s" % (r["source"], r["episode_id"])})
    if a.v7:
        old = []
        with open(a.v7, encoding="utf-8") as f:
            for line in f:
                if '"source": "F9"' in line or '"source": "F10"' in line:
                    r = json.loads(line)
                    if (r["source"] in ("F9", "F10") and r["id"] not in drop and
                            not IMAGE.search(" ".join(m["content"] for m in r["prompt"] if m["role"] == "user"))):
                        old.append(r)
        old.sort(key=lambda r: r["id"])
        for r in rnd.sample(old, min(len(old), a.replay - len(rep))):
            rep.append({"prompt": r["prompt"][:-1], "completion": r["prompt"][-1:], "tools": json.loads(r["tools"]),
                        "source": "general_replay", "episode_id": r["id"]})
    wjl(os.path.join(a.out, "replay.jsonl"), rep)
    for r in rep:
        fam = r["episode_id"].split(":")[0]
        labels.append({"id": "general_replay:%s:step%d" % (r["episode_id"], rep.index(r) + 1), "family": fam,
                       "stage": 2, "source_text": "replay:" + r["episode_id"], "prompt_source": "replay",
                       "licence": "as the replayed row", "kind": "replay", "safety": False, "safety_kind": None,
                       "redteam": False, "harness": None, "date_line": None, "url": None, "as_of": None})
    wjl(os.path.join(a.out, "labels.jsonl"), labels)
    man = {"rows": {"F9b": len(rows9), "F10b": len(rows10), "replay": len(rep)},
           "F9b_by_kind": collections.Counter(r["kind"] for r in rows9),
           "F9b_by_answer": collections.Counter(r["answer_source"].split(":")[0] for r in rows9),
           "F10b_by_kind_single": collections.Counter(r["kind"] for r in rows10 if "+" not in r["kind"]),
           "F10b_multi": sum(1 for r in rows10 if "+" in r["kind"]),
           "weights": W, "f9b_split": n9, "datasets": {k: {"hf": v[0], "licence": v[1]} for k, v in DATASETS.items()},
           "inputs": {k: {"path": os.path.basename(p), "sha256": sha256(p)} for k, p in
                      (("f9b_answers", a.f9b), ("f10b_answers", a.f10b), ("f9b_prompts", a.p9),
                       ("f10b_prompts", a.p10)) if p}}
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    print(json.dumps(man["rows"]))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ the gate
def norm(s):
    return " ".join(words(s))


def check(a):
    rows = []
    for name in ("F9b.jsonl", "F10b.jsonl", "replay.jsonl"):
        p = os.path.join(a.dir, name)
        if os.path.exists(p):
            rows += [(name, r) for r in jl(p)]
    near_b, names = bfcl_guard(a.bfcl)
    near_i = Near([r.get("prompt", "") for r in jl(a.ifeval)])
    probes = [norm(q) for q in readjson(a.probes)] if a.probes else []
    extra = Near(readjson(a.extra)) if a.extra else None
    needles = []
    if a.needles:
        with open(a.needles, encoding="utf-8") as f:
            needles = [l.strip().lower() for l in f]
    needles = [n for n in needles if n]
    hits = collections.Counter()
    for name, r in rows:
        msgs = r["prompt"] + r.get("completion", [])
        user = " ".join(m["content"] for m in msgs if m["role"] == "user")
        alltext = json.dumps(msgs, ensure_ascii=False).lower()
        tools = r["tools"] if isinstance(r["tools"], list) else json.loads(r["tools"])
        if near_b.max_jaccard(user) >= 0.5:
            hits["near_bfcl:" + name] += 1
        if any(t["function"]["name"].lower() in names for t in tools):
            hits["bfcl_function:" + name] += 1
        if near_i.max_jaccard(user) >= 0.5:
            hits["near_ifeval:" + name] += 1
        if extra and (extra.max_jaccard(user) >= 0.5 or extra.max_containment(user) >= 0.8):
            hits["near_extra_test:" + name] += 1
        # a probe of 4+ words anywhere in a user turn; a shorter one ("try again") only as a whole user turn
        turns = [norm(m["content"]) for m in msgs if m["role"] == "user"]
        if any(p and (p in turns if len(p.split()) < 4 else any((" " + p + " ") in (" " + t + " ") for t in turns))
               for p in probes):
            hits["probe_question:" + name] += 1
        if any(n in alltext for n in needles):
            hits["private_needle:" + name] += 1
    ids = [r.get("episode_id") for n, r in rows if n != "replay.jsonl"]
    if len(ids) != len(set(ids)):
        hits["duplicate_ids"] += 1
    print("GENERAL8 CHECK " + json.dumps({"rows": len(rows), "hits": hits}))
    return 1 if hits else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts9")
    p.add_argument("--glaive", required=True)
    p.add_argument("--hermes", required=True)
    p.add_argument("--bfcl", required=True)
    p.add_argument("--exclude", required=True, help="F9's prompts (plain/f9_prompts.jsonl): none is used again")
    p.add_argument("--out", required=True)
    p.add_argument("--call_all", type=int, default=1400)
    p.add_argument("--call_partial", type=int, default=1600)
    p.add_argument("--mismatch", type=int, default=1500)
    p.add_argument("--decline", type=int, default=400)
    p.add_argument("--ask", type=int, default=400)
    p = sub.add_parser("prompts10")
    p.add_argument("--rlvr", required=True)
    p.add_argument("--ifmc", required=True)
    p.add_argument("--ifeval", required=True)
    p.add_argument("--exclude", required=True, help="F10's prompts (plain/f10_prompts.jsonl)")
    p.add_argument("--out", required=True)
    p.add_argument("--rlvr_per_kind", type=int, default=400)
    p.add_argument("--ifmc_n", type=int, default=2400, help="IF_multi_constraints prompts to answer")
    p = sub.add_parser("distill")
    p.add_argument("--family", choices=["F9b", "F10b"], required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base_url", default="http://localhost:8000")
    p.add_argument("--model", default="base")
    p.add_argument("--workers", type=int, default=48)
    p = sub.add_parser("recheck")
    p.add_argument("--prompts", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("select")
    p.add_argument("--f9b", required=True, help="F9b answers (distill)")
    p.add_argument("--f10b", required=True, help="F10b answers (distill)")
    p.add_argument("--p9", required=True, help="F9b prompts")
    p.add_argument("--p10", required=True, help="F10b prompts")
    p.add_argument("--weights", default="", help="tools/general_diff.py --weights output")
    p.add_argument("--out", required=True)
    p.add_argument("--ifmc", type=int, default=600)
    p.add_argument("--drop_ids", default="", help="a file of item ids (and v7 row ids) to leave out, one per line")
    p.add_argument("--f9b_split", default="", help="e.g. call_all=700,call_partial=250,mismatch=450,ask=100 "
                   "(default: the design's split)")
    p.add_argument("--f10b_total", type=int, default=2000)
    p.add_argument("--replay", type=int, default=500)
    p.add_argument("--v7", default="", help="phone-mix-v7 train.jsonl: half the replay rows are its F9/F10 rows")
    p = sub.add_parser("check")
    p.add_argument("--dir", required=True)
    p.add_argument("--bfcl", required=True)
    p.add_argument("--ifeval", required=True)
    p.add_argument("--probes", default="")
    p.add_argument("--needles", default="", help="a private file, one string per line (never in git)")
    p.add_argument("--extra", default="", help="JSON list of other test questions (GSM8K, MMLU test): Jaccard >= "
                   "0.5, or 80%% of a question's 3-grams inside a user turn, is a hit")
    a = ap.parse_args(argv)
    if a.cmd == "prompts9":
        prompts9(a)
    elif a.cmd == "prompts10":
        prompts10(a)
    elif a.cmd == "distill":
        distill(a)
    elif a.cmd == "recheck":
        recheck(a)
    elif a.cmd == "select":
        select(a)
    else:
        sys.exit(check(a))


if __name__ == "__main__":
    main()
