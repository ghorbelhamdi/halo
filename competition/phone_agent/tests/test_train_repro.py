"""The training and eval scripts: recipe values, run_sft.sh's arguments, the Modal defaults and commands,
run_eval.sh's and build_v2_mix.sh's input checks, strip_audio.py's revision, to_gguf.sh's quantisation types and
gen_content's API key lookup. No GPU, no network."""
import json
import ast
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))

QAT = "google/gemma-4-E2B-it-qat-q4_0-unquantized"
NOAUDIO = "/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio"


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def recipe(name="sft-gemma4-e2b.yaml"):
    """Top-level `key: value` scalars of a recipe (no YAML package needed)."""
    out = {}
    for line in read(os.path.join(HERE, "train", name)).splitlines(True):
        m = re.match(r"^([a-z_]+):\s*([^#\n]*?)\s*(#.*)?$", line)
        if m and m.group(2):
            out[m.group(1)] = m.group(2)
    return out


def functions(path):
    return {n.name: n for n in ast.parse(read(path)).body
            if isinstance(n, ast.FunctionDef)}


def constants(path):
    """Module-level NAME = "text" assignments."""
    out = {}
    for n in ast.parse(read(path)).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError:
                pass
    return out


def defaults(fn, names=None):
    a = fn.args
    val = lambda d: names[d.id] if isinstance(d, ast.Name) else ast.literal_eval(d)
    return {x.arg: val(d) for x, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults)}


class Recipe(unittest.TestCase):
    def test_values_of_the_submitted_runs(self):
        r = recipe()
        self.assertEqual(r["model_name_or_path"], NOAUDIO)
        self.assertEqual(float(r["learning_rate"]), 5e-6)
        self.assertEqual(int(r["warmup_steps"]), 100)
        self.assertEqual(int(r["gradient_accumulation_steps"]), 4)
        # unchanged values
        self.assertEqual(int(r["per_device_train_batch_size"]), 1)
        self.assertEqual(int(r["max_length"]), 16384)
        self.assertEqual(r["lr_scheduler_type"], "cosine")

    def test_model_path_is_strip_audio_output(self):
        # strip_audio.py and modal_app.strip_audio write <root>/<last part of the id>-noaudio
        self.assertEqual("/mnt/halo/models/" + QAT.split("/")[-1] + "-noaudio", NOAUDIO)


class RunSft(unittest.TestCase):
    def dry(self, *args):
        p = subprocess.run(["bash", os.path.join(HERE, "train", "run_sft.sh"), *args],
                           env=dict(os.environ, DRY_RUN="1"), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return dict(line.split("=", 1) for line in p.stdout.splitlines())

    def test_syntax(self):
        subprocess.run(["bash", "-n", os.path.join(HERE, "train", "run_sft.sh")], check=True)

    def test_optional_values(self):
        d = self.dry("r", "m", "d")
        self.assertEqual((d["OUT"], d["CHANGES"], d["EXTRA"]), ("/outputs", "{}", ""))
        d = self.dry("r", "m", "d", "/o", '{"x": 1}', "--", "--a=1", "--b=2")
        self.assertEqual((d["RUN"], d["MODEL"], d["DATA"]), ("r", "m", "d"))
        self.assertEqual((d["OUT"], d["CHANGES"], d["EXTRA"]), ("/o", '{"x": 1}', "--a=1 --b=2"))

    def test_changes_left_out_before_overrides(self):
        d = self.dry("r", "m", "d", "/o", "--", "--max_steps=3")
        self.assertEqual((d["OUT"], d["CHANGES"], d["EXTRA"]), ("/o", "{}", "--max_steps=3"))
        d = self.dry("r", "m", "d", "--", "--max_steps=3")
        self.assertEqual((d["OUT"], d["CHANGES"], d["EXTRA"]), ("/outputs", "{}", "--max_steps=3"))
        d = self.dry("r", "m", "d", "/o", "--max_steps=3")
        self.assertEqual((d["CHANGES"], d["EXTRA"]), ("{}", "--max_steps=3"))

    def test_empty_values_take_defaults(self):
        d = self.dry("r", "m", "d", "", "")
        self.assertEqual((d["OUT"], d["CHANGES"]), ("/outputs", "{}"))

    def test_too_few_arguments(self):
        p = subprocess.run(["bash", os.path.join(HERE, "train", "run_sft.sh"), "r", "m"],
                           env=dict(os.environ, DRY_RUN="1"), capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)


class Modal(unittest.TestCase):
    APP = os.path.join(HERE, "train", "modal_app.py")
    EVAL = os.path.join(HERE, "train", "modal_eval.py")

    def test_eval_defaults_100_per_seed(self):
        self.assertEqual(defaults(functions(self.APP)["evaluate"], constants(self.APP))["n"], 100)
        self.assertRegex(read(self.EVAL), r'add_argument\("--n", type=int, default=100\b')

    def test_untrained_model_is_the_training_base(self):
        c = constants(self.APP)
        self.assertEqual((c["QAT"], c["NOAUDIO"]), (QAT, NOAUDIO))
        fns = functions(self.APP)
        for fn in ("strip_audio", "speed", "evaluate"):
            self.assertIn(defaults(fns[fn], c)["model"], (QAT, NOAUDIO), fn)
        self.assertEqual(constants(self.EVAL)["BASE"], NOAUDIO)
        self.assertIn("default=BASE", read(self.EVAL))
        for path in (self.APP, self.EVAL):      # the non-QAT model is named only as the first runs' start
            self.assertNotIn('"google/gemma-4-E2B-it"', read(path), path)
            self.assertNotIn("--model google/gemma-4-E2B-it ", read(path), path)

    def test_no_default_job(self):
        self.assertNotIn("local_entrypoint", read(self.APP))

    def test_suite_split_and_seeds(self):
        fn = functions(self.APP)["suite"]
        d = defaults(fn, constants(self.APP))
        self.assertEqual((d["split"], d["seeds"]), ("dev", "500000 500001 500002"))
        call = re.search(r'\["bash", "train/run_eval.sh", ([^\]]*)\]', ast.get_source_segment(read(self.APP), fn))
        self.assertEqual([x.strip() for x in call.group(1).split(",")],
                         ["name", "model", '"/mnt/halo"', "split", "seeds", '"100"', "parser", "extra"])
        self.assertEqual((d["parser"], d["extra"]), ("gemma4", "{}"))     # as before for a Gemma: run_eval.sh's own
        sh = read(os.path.join(HERE, "train", "run_eval.sh"))
        self.assertIn('SPLIT=${4:-dev}; SEEDS=${5:-"500000 500001 500002"}; N=${6:-100}', sh)
        self.assertIn('PARSER=${7:-gemma4}; EXTRA=${8:-"{}"}', sh)

    def test_scoring_command(self):
        """train/halo_eval.sh: one model and one seed through run_eval.sh, the AndroidControl file in the repo."""
        sh = read(os.path.join(HERE, "train", "halo_eval.sh"))
        self.assertIn('bash "$HERE/train/run_eval.sh" "$NAME" "$MODEL" "$OUT" "$SPLIT" "$SEED" "$N" &', sh)
        self.assertIn("ACFILE=$HERE/ac/test-v1/steps.jsonl.gz", sh)
        self.assertTrue(os.path.isfile(os.path.join(HERE, "ac", "test-v1", "steps.jsonl.gz")))
        for args, code in ((["--seed", "1"], 2), (["--model", "a/b", "--seed", "x"], 2),
                           (["--model", "a/b", "--seed", "1", "--bogus"], 2),
                           (["--model", "a/b", "--seed"], 2), (["--model"], 2)):       # a value left out: no hang
            r = subprocess.run(["bash", os.path.join(HERE, "train", "halo_eval.sh")] + args, capture_output=True,
                               timeout=20)
            self.assertEqual(r.returncode, code, args)
        # a run starts with its own result folders empty, and reports its exit code
        self.assertIn('rm -rf "$OUT/eval/$NAME-$SPLIT" "$WORK/eval-$NAME-$SPLIT"', sh)
        self.assertIn('"exit_code": int(rc)', sh)
        fn = functions(self.APP)["evalcmd"]
        self.assertIn('["bash", "train/halo_eval.sh", "--model", model, "--seed", seed]',
                      ast.get_source_segment(read(self.APP), fn))

    def ac_missing(self):
        tree = ast.parse(read(self.APP))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ac_missing")
        ns = {"os": os, "AC_DATA": constants(self.APP)["AC_DATA"]}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), self.APP, "exec"), ns)
        return ns["ac_missing"]

    def test_suite_needs_the_ac_file(self):
        f = self.ac_missing()
        all_tests = constants(self.APP)["ALL_TESTS"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "steps.jsonl.gz")
            msg = f(all_tests, path)
            self.assertIn(path, msg)
            self.assertIn("modal volume put halo-phone out/ac-test-v1/steps.jsonl.gz /data/ac-test-v1/steps.jsonl.gz", msg)
            self.assertIn("ac_eval.py build", msg)
            self.assertEqual(f("PHONE CLOCK_TEST", path), "")
            open(path, "w").close()
            self.assertEqual(f(all_tests, path), "")
        src = ast.get_source_segment(read(self.APP), functions(self.APP)["suite"])
        self.assertLess(src.index("ac_missing(tests)"), src.index("_run_logged"))

    def test_docstring_commands(self):
        tree = ast.parse(read(self.APP))
        doc = ast.get_docstring(tree)
        fns = functions(self.APP)
        c = constants(self.APP)
        lines = re.sub(r"\\\n\s*", " ", doc).splitlines()
        runs = [shlex.split(l.split("#")[0]) for l in lines if l.strip().startswith("modal run train/modal_app.py::")]
        puts = [shlex.split(l.split("#")[0]) for l in lines if l.strip().startswith("modal volume put")]
        self.assertTrue(runs and puts)
        uploaded = {"/mnt/halo" + p[-1] for p in puts}
        made = {l.split(">")[1].split()[0] for l in lines if l.strip().startswith("head ") and ">" in l}
        for p in puts:      # a local file the commands above it make, the built training file or the AC test file
            self.assertTrue(p[-2] in made or p[-2].endswith("/train.jsonl")
                            or p[-2] == "out/ac-test-v1/steps.jsonl.gz", p)
        self.assertIn(c["AC_DATA"], uploaded)
        seen, stripped, sft_copy = set(), None, None
        for cmd in runs:
            fn = cmd[2].split("::")[1]
            seen.add(fn)
            self.assertIn(fn, fns)
            params = {a.arg for a in fns[fn].args.args}
            opts = dict(zip(cmd[3::2], cmd[4::2]))
            for k in opts:
                self.assertIn(k[2:], params, cmd)
            for need in [a.arg for a in fns[fn].args.args][:len(fns[fn].args.args) - len(fns[fn].args.defaults)]:
                self.assertIn("--" + need, opts, cmd)
            if fn == "strip_audio":
                stripped = "/mnt/halo/models/" + opts["--model"].split("/")[-1] + "-noaudio"
            if fn == "speed":
                self.assertEqual(opts["--model"], stripped)
                self.assertIn(opts.get("--data", defaults(fns["speed"], c)["data"]), uploaded)
            if fn == "sft":
                self.assertIn(opts["--data"], uploaded)
                self.assertEqual(opts["--model"], QAT)
                sft_copy = "/mnt/halo/models/" + opts["--model"].split("/")[-1] + "-noaudio"
            if fn == "suite" and opts["--name"] == "base":      # the untrained model: the copy sft starts from
                self.assertEqual(opts["--model"], sft_copy)
            if fn == "suite" and opts.get("--split") == "eval":
                self.assertEqual(opts["--seeds"].split(), ["0", "1", "2"])
            if fn == "train":       # the recipe file as it is: its model and data must exist on the Volume
                self.assertEqual(recipe()["model_name_or_path"], stripped)
        self.assertLess(doc.index("::suite"), doc.index("::strip_audio"))   # the submitted path comes first
        self.assertTrue({"sft", "suite", "strip_audio", "speed", "train", "evaluate"} <= seen)
        r = read(os.path.join(HERE, "train", "sft-gemma4-e2b.yaml"))
        self.assertIn(re.search(r"dataset:\n- (\S+)", r).group(1), uploaded)


class RunEval(unittest.TestCase):
    def test_syntax(self):
        subprocess.run(["bash", "-n", os.path.join(HERE, "train", "run_eval.sh")], check=True)

    def test_missing_ac_file_stops_first(self):
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, AC_TEST="1", AC_DATA=os.path.join(d, "none.jsonl.gz"), WORK=os.path.join(d, "w"))
            p = subprocess.run(["bash", os.path.join(HERE, "train", "run_eval.sh"), "n", "m", os.path.join(d, "o")],
                               env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 6, p.stdout + p.stderr)
            self.assertIn("ac_eval.py build", p.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "o")))      # nothing started


class BuildV2Mix(unittest.TestCase):
    SH = os.path.join(HERE, "train", "build_v2_mix.sh")

    def run_sh(self, env, *args):
        return subprocess.run(["bash", self.SH, *args], env=env, capture_output=True, text=True)

    def test_ac_required(self):
        env = {k: v for k, v in os.environ.items() if k != "AC"}
        for e, args in ((env, ("g",)), (dict(env, AC="/no/such/file"), ("g",)), (dict(env, AC=self.SH), ())):
            p = self.run_sh(e, *args)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn("usage: AC=", p.stderr)
        self.assertNotIn("$HOME", read(self.SH))


class StripAudio(unittest.TestCase):
    PY = os.path.join(HERE, "train", "strip_audio.py")

    def done(self, root, revision, asked="main"):
        d = os.path.join(root, "m-noaudio")
        os.makedirs(d)
        with open(os.path.join(d, "noaudio.json"), "w") as fh:
            json.dump({"source": "org/m", "revision": revision, "asked": asked, "out": d}, fh)
        return d

    def cli(self, *args, env=None):
        e = {k: v for k, v in os.environ.items() if k != "MODEL_REVISION"}
        e.update(env or {})
        return subprocess.run([sys.executable, "-I", self.PY, *args], env=e, capture_output=True, text=True)

    def test_resolved_is_the_snapshot_commit(self):
        sys.path.insert(0, os.path.join(HERE, "train"))
        try:
            import strip_audio
        finally:
            sys.path.pop(0)
        self.assertEqual(strip_audio.resolved("/hf/hub/models--org--m/snapshots/0123abcd"), "0123abcd")

    def test_prints_the_revision_of_a_finished_copy(self):
        with tempfile.TemporaryDirectory() as root:
            d = self.done(root, "0123abcd")
            for args in ((), ("--revision", "main"), ("--revision", "0123")):
                p = self.cli("org/m", root, *args)
                self.assertEqual(p.returncode, 0, p.stderr)
                out = p.stdout.splitlines()
                self.assertIn("REVISION 0123abcd", out)
                self.assertEqual(out[-1], d)        # run_sft.sh reads the last line

    def test_same_tag_used_again(self):
        with tempfile.TemporaryDirectory() as root:
            d = self.done(root, "0123abcd", asked="v1")
            p = self.cli("org/m", root, "--revision", "v1")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.splitlines()[-1], d)
            self.assertNotEqual(self.cli("org/m", root, "--revision", "v2").returncode, 0)

    def test_other_revision_refused(self):
        with tempfile.TemporaryDirectory() as root:
            self.done(root, "0123abcd")
            for p in (self.cli("org/m", root, "--revision", "ffff"), self.cli("org/m", root, env={"MODEL_REVISION": "ffff"})):
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("0123abcd", p.stderr)


class ToGguf(unittest.TestCase):
    """to_gguf.sh with stand-ins for llama.cpp, the converter and the venv (nothing is downloaded)."""

    def run_script(self, qtypes=None):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        tmp = d.name
        ckpt, out = os.path.join(tmp, "ckpt"), os.path.join(tmp, "out")
        os.makedirs(ckpt)
        for f, text in (("tokenizer_config.json", '{"extra_special_tokens": ["<|video|>"]}'),
                        ("config.json", "{}"), ("model.safetensors", "w")):
            with open(os.path.join(ckpt, f), "w") as fh:
                fh.write(text)
        os.makedirs(os.path.join(out, "llama.cpp-src"))
        with open(os.path.join(out, "llama.cpp-src", "convert_hf_to_gguf.py"), "w") as fh:
            fh.write("import sys\nopen(sys.argv[sys.argv.index('--outfile') + 1], 'w').write('f16')\n")
        b = os.path.join(out, "llama-bin", "llama-b12800")
        os.makedirs(b)
        os.makedirs(os.path.join(out, "venv", "bin"))
        for path, text in ((os.path.join(b, "llama-quantize"), '#!/bin/sh\nprintf "%s" "$3" > "$2"\n'),
                           (os.path.join(out, "venv", "bin", "python"), '#!/bin/sh\nexec "%s" "$@"\n' % sys.executable)):
            with open(path, "w") as fh:
                fh.write(text)
            os.chmod(path, 0o755)
        env = dict(os.environ, LLAMA_TAG="b12800")
        env.pop("QTYPES", None)
        if qtypes is not None:
            env["QTYPES"] = qtypes
        p = subprocess.run(["bash", os.path.join(HERE, "tools", "to_gguf.sh"), ckpt, out, "m"], env=env,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return sorted(f for f in os.listdir(out) if f.endswith(".gguf")), out

    def test_default_makes_q6_k(self):
        files, out = self.run_script()
        self.assertEqual(files, ["m-F16.gguf", "m-Q6_K.gguf"])
        self.assertEqual(read(os.path.join(out, "m-Q6_K.gguf")), "Q6_K")

    def test_q4_0_optional(self):
        files, _ = self.run_script("Q6_K Q4_0")
        self.assertEqual(files, ["m-F16.gguf", "m-Q4_0.gguf", "m-Q6_K.gguf"])


class ApiKey(unittest.TestCase):
    def setUp(self):
        import gen_content
        self.G = gen_content
        self.G._key = None
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = d.name

    def tearDown(self):
        self.G._key = None

    def keyfile(self, text):
        path = os.path.join(self.tmp, "keys")
        with open(path, "w") as fh:
            fh.write(text)
        return path

    def test_environment_first(self):
        path = self.keyfile("NEBIUS_API_KEY=from-file\n")
        with mock.patch.dict(os.environ, {"NEBIUS_API_KEY": "from-env", "NEBIUS_KEY_FILE": path}):
            self.assertEqual(self.G._api_key(), "from-env")

    def test_file_named_by_variable(self):
        path = self.keyfile("OTHER=1\nexport NEBIUS_API_KEY='from-file'\n")
        env = {k: v for k, v in os.environ.items() if k != "NEBIUS_API_KEY"}
        env["NEBIUS_KEY_FILE"] = path
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(self.G._api_key(), "from-file")

    def test_missing_key(self):
        env = {k: v for k, v in os.environ.items() if k != "NEBIUS_API_KEY"}
        for path in (os.path.join(self.tmp, "none"), self.keyfile("OTHER=secret-value\n")):
            env["NEBIUS_KEY_FILE"] = path
            self.G._key = None
            with mock.patch.dict(os.environ, env, clear=True):
                with self.assertRaises(SystemExit) as cm:
                    self.G._api_key()
            self.assertIn("NEBIUS_API_KEY not found", str(cm.exception.code))
            self.assertNotIn("secret-value", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()
