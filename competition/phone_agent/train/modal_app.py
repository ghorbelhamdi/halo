r"""Modal jobs for the phone-agent entry on Halo's images: training (`sft`) and the eval (`suite`).

From the repository's root, with the training file of a mix in out/phone-mix (train/build_mix.py,
train/merge_mix.py) and the AndroidControl test file in out/ac-test-v1 (`python3 ac_eval.py build`, see
ac/README.md):

  modal volume put halo-phone out/phone-mix/train.jsonl /data/phone-mix/train.jsonl
  modal volume put halo-phone out/ac-test-v1/steps.jsonl.gz /data/ac-test-v1/steps.jsonl.gz
  modal run train/modal_app.py::sft --run RUN --model google/gemma-4-E2B-it-qat-q4_0-unquantized \
      --data /mnt/halo/data/phone-mix/train.jsonl                                       # train/run_sft.sh
  modal run train/modal_app.py::suite --name base \
      --model /mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio              # the untrained model
  modal run train/modal_app.py::suite --name RUN --model /mnt/halo/checkpoints/RUN/checkpoint-N
  modal run train/modal_app.py::suite --name RUN --model /mnt/halo/checkpoints/RUN/checkpoint-N \
      --split eval --seeds "0 1 2"                                                      # the held-out split

`sft` first writes the base model without its audio tower to /mnt/halo/models/<name>-noaudio
(train/strip_audio.py; `--revision` picks the Hub revision, default main, and the copy's noaudio.json records
the commit it was made from). Every model starts from that copy, so it is also the untrained model the trained
ones are compared with. `suite` scores the dev split (seeds 500000 500001 500002, used to choose checkpoints)
unless --split and --seeds say otherwise; results go to /mnt/halo/eval/NAME-SPLIT.

The Volume is mounted at /mnt/halo, so a file put at /data/... is /mnt/halo/data/... in the jobs.

Jobs of the first runs (before mix v2; history only, see train/README.md). Those runs started from
google/gemma-4-E2B-it; the lines below name the base of the submitted runs:

  head -1000 out/phone-mix/train.jsonl > out/phone-mix/speed-1000.jsonl                 # the speed test's slice
  modal volume put halo-phone out/phone-mix/speed-1000.jsonl /data/phone-mix/speed-1000.jsonl
  modal run train/modal_app.py::strip_audio --model google/gemma-4-E2B-it-qat-q4_0-unquantized   # sft's copy, no training
  modal run train/modal_app.py::speed --model /mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio
  modal run train/modal_app.py::train --run e2b-full                     # sft-gemma4-e2b.yaml with its own model and data
  modal run train/modal_app.py::evaluate --model /mnt/halo/checkpoints/e2b-full/<checkpoint>

Halo's prebuilt images are used as they are (pinned to 1.3.0). Everything a job writes goes to the Volume
`halo-phone` under /mnt/halo. No Hugging Face token is used: the models are not gated. Nothing in this file
may depend on the local environment (Modal imports it again inside the container and the two must agree).
There is no default job: name one with `modal run train/modal_app.py::JOB`.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

HALO = "1.3.0"
HERE = Path(__file__).resolve().parent            # .../phone_agent/train
ROOT = HERE.parent if modal.is_local() else Path("/phone_agent")   # .../phone_agent (only read on the local side)
GPU = "H100"                                      # H100/H200 use the hopper image; a B200 needs the blackwell one
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-%s" % HALO
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-%s" % HALO
ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "HALO_IN_CONTAINER": "1",
}
QAT = "google/gemma-4-E2B-it-qat-q4_0-unquantized"       # the base model of every submitted run
NOAUDIO = "/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio"   # its copy without the audio tower
IGNORE = ["out", "ac_data", "llm_logs", "__pycache__", ".git"]

app = modal.App("halo-phone-agent")
volume = modal.Volume.from_name("halo-phone", create_if_missing=True, version=2)
secrets = []

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE).entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==%s'" % HALO)
    .env(ENV)
    .add_local_dir(str(ROOT), "/phone_agent", ignore=IGNORE)
)
vllm_image = (
    # The vLLM image has no `python` on PATH (Halo issue #402), and its sitecustomize hides Modal's own
    # packages (#350), so Modal's client goes into the image's Python, as #350's workaround does.
    modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python', "python3 -m pip install modal==1.7.0")
    .env({k: v for k, v in ENV.items() if k.startswith(("HF_", "TMPDIR"))})
    .add_local_dir(str(ROOT), "/phone_agent", ignore=IGNORE)
)


def _dirs():
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "eval"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


def _run_logged(cmd, log, cwd=None, env=None):
    """Runs cmd, copies its output to the job's own output and to a log file on the Volume."""
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="")
            f.write(line)
        rc = p.wait()
    return rc, time.time() - t0


def _write_config(src, dst, changes):
    """The recipe with a few top-level keys replaced (`dataset` cannot be overridden on the command line)."""
    import yaml
    cfg = yaml.safe_load(Path(src).read_text())
    cfg.update(changes)
    Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


@app.function(image=train_image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=4, memory=49152)
def strip_audio(model: str = QAT, revision: str = "main") -> dict:
    """Writes a copy of a small Gemma 4 model without its audio tower to /mnt/halo/models/<name>-noaudio, with
    train/strip_audio.py (the same copy `sft` makes before it trains).

    Why: Halo 1.3.0 runs Gemma 4 on SDPA attention only, the audio tower of E2B/E4B has no SDPA path
    ("Gemma4AudioModel does not support ... scaled_dot_product_attention"), and `text_only_model: true` is
    refused for gemma4. The larger Gemma 4 models have no audio tower either. Every other weight is copied
    unchanged; `config.json` gets `audio_config: null`.
    """
    import sys
    sys.path.insert(0, "/phone_agent/train")
    from strip_audio import strip
    _dirs()
    dst, result = strip(model, "/mnt/halo/models", revision)
    print("REVISION %s" % result.get("revision"))
    print("RESULT " + json.dumps(result))
    volume.commit()
    return result


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=3600)
def speed(model: str = NOAUDIO, steps: int = 30, max_length: int = 16384, batch: int = 1,
          peft: bool = False, checkpointing: bool = True, config: str = "sft-gemma4-e2b.yaml",
          data: str = "/mnt/halo/data/phone-mix/speed-1000.jsonl", save: bool = False) -> dict:
    """A short run of the recipe on a slice of the real training file: does it load, how fast, how much
    memory. With `save` the last step is saved, to try the checkpoint -> vLLM -> eval path."""
    _dirs()
    name = "speed-%s-%d-b%d-%s%s%s" % (model.rstrip("/").split("/")[-1], max_length, batch, "lora" if peft else "full",
                                       "" if checkpointing else "-nockpt", "-save" if save else "")
    cfg_path = "/mnt/halo/tmp/%s.yaml" % name
    _write_config("/phone_agent/train/" + config, cfg_path, {
        "model_name_or_path": model, "max_length": max_length, "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": 1, "gradient_checkpointing": checkpointing, "use_peft": peft,
        "learning_rate": 1.0e-4 if peft else 1.0e-5, "eval_strategy": "no",
        "save_strategy": "steps" if save else "no", "save_steps": steps, "dataset": [data],
        "warmup_steps": 2, "output_dir": "/mnt/halo/checkpoints/" + name})
    card = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
                            "-l", "5"], stdout=subprocess.PIPE, text=True)
    rc, secs = _run_logged(["halo", "launch", "sft", cfg_path, "-n", "1", "--", "--max_steps=%d" % steps],
                           "/mnt/halo/logs/%s.log" % name, cwd="/workspace")
    smi.terminate()
    used = [int(l.split(",")[0]) for l in smi.stdout.read().splitlines() if l.strip()]
    result = {"name": name, "returncode": rc, "seconds": round(secs), "gpu_asked": GPU, "gpu_got": card,
              "peak_gpu_memory_mib": max(used) if used else None, "log": "/mnt/halo/logs/%s.log" % name,
              "saved": sorted(str(p) for p in Path("/mnt/halo/checkpoints/" + name).glob("*")) if save else []}
    Path("/mnt/halo/logs/%s.result.json" % name).write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result))
    volume.commit()
    return result


@app.function(image=train_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=4 * 3600)
def train(run: str, config: str = "sft-gemma4-e2b.yaml", model: str = "", data: str = "", changes: str = "{}",
          overrides: str = "") -> int:
    """The recipe, with output under /mnt/halo/checkpoints/<run>. `model` and `data` replace the recipe's
    model and training file; `changes` is a JSON object of further top-level keys; `overrides`: "--key=value ...".
    What ran is written to <run>/recipe.json."""
    _dirs()
    cfg_path = "/mnt/halo/tmp/%s.yaml" % run
    new = {"output_dir": "/mnt/halo/checkpoints/" + run}
    if model:
        new["model_name_or_path"] = model
    if data:
        new["dataset"] = [data]
    new.update(json.loads(changes))
    cfg = _write_config("/phone_agent/train/" + config, cfg_path, new)
    Path("/mnt/halo/checkpoints/%s" % run).mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/logs/%s.recipe.json" % run).write_text(json.dumps(
        {"config": cfg, "overrides": overrides, "halo": HALO, "gpu": GPU}, indent=1))
    card = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()
    cmd = ["halo", "launch", "sft", cfg_path, "-n", "1"] + (["--"] + overrides.split() if overrides else [])
    rc, secs = _run_logged(cmd, "/mnt/halo/logs/%s.log" % run, cwd="/workspace")
    result = {"run": run, "returncode": rc, "seconds": round(secs), "gpu_got": card,
              "saved": sorted(str(p) for p in Path("/mnt/halo/checkpoints/" + run).glob("*"))}
    Path("/mnt/halo/logs/%s.result.json" % run).write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result))
    volume.commit()
    return rc


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=9 * 3600)
def sft(run: str, model: str, data: str, changes: str = "{}", revision: str = "main") -> int:
    """train/run_sft.sh as it runs on Hugging Face Jobs (the v2 and v3 runs), here with OUT = the Volume. Its
    work folder is on the Volume too, so the checkpoints Halo saves on the way (every save_steps) are kept even
    if the job is stopped before the end; the end copy to /mnt/halo/checkpoints/<run> is size-checked.
    `revision` is the Hub revision of `model` that strip_audio.py downloads (MODEL_REVISION)."""
    _dirs()
    env = dict(os.environ, WORK="/mnt/halo/work/" + run, MODEL_REVISION=revision)
    rc, secs = _run_logged(["bash", "/phone_agent/train/run_sft.sh", run, model, data, "/mnt/halo", changes],
                           "/mnt/halo/logs/%s.modal.log" % run, env=env)
    result = {"run": run, "returncode": rc, "seconds": round(secs),
              "saved": sorted(str(p) for p in Path("/mnt/halo/checkpoints/" + run).glob("*"))}
    Path("/mnt/halo/logs/%s.result.json" % run).write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result))
    volume.commit()
    return rc


def vllm_command(model, port=8000, seed=0, max_model_len=49152, served_name=None):
    """The server the eval expects (the same line is in VLLM.md). The model length is the context Buddy gives
    its on-phone models (OnPhone.CONTEXT)."""
    return ["vllm", "serve", model, "--port", str(port), "--dtype", "auto", "--seed", str(seed),
            "--max-model-len", str(max_model_len), "--gpu-memory-utilization", "0.85",
            "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
            "--served-model-name", served_name or model]


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=4 * 3600)
def evaluate(model: str = NOAUDIO, split: str = "dev", seeds: str = "500000 500001 500002",
             n: int = 100, name: str = "", workers: int = 16) -> dict:
    """Starts the vLLM server in this container and runs eval.py against it (`n` items per seed)."""
    import urllib.request
    _dirs()
    name = name or model.strip("/").replace("/", "_")
    out = "/mnt/halo/eval/%s-%s" % (name, split)
    server_log = open("/mnt/halo/logs/vllm-%s.log" % name, "w")
    server = subprocess.Popen(vllm_command(model, served_name=name), stdout=server_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise SystemExit("the vLLM server stopped: see /mnt/halo/logs/vllm-%s.log" % name)
            try:
                urllib.request.urlopen("http://localhost:8000/health", timeout=5)
                break
            except Exception:
                time.sleep(10)
        else:
            raise SystemExit("the vLLM server was not ready after 30 minutes")
        env = dict(os.environ, VLLM_SERVER_URL="http://localhost:8000")
        rc, secs = _run_logged(["python3", "eval.py", "--model", name, "--split", split, "--seeds", *seeds.split(),
                                "--n", str(n), "--workers", str(workers), "--out", out],
                               "/mnt/halo/logs/eval-%s-%s.log" % (name, split), cwd="/phone_agent", env=env)
    finally:
        server.terminate()
        server_log.close()
        volume.commit()
    report = Path(out) / "report.json"
    result = {"name": name, "returncode": rc, "seconds": round(secs), "out": out,
              "report": json.loads(report.read_text()) if report.exists() else None}
    Path("/mnt/halo/logs/eval-%s-%s.result.json" % (name, split)).write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result)[:3000])
    volume.commit()
    return result


ALL_TESTS = "PHONE CHAT_CHECK PLAIN_TEST CLOCK_TEST NEWS_TEST V7_TESTS CODE_CHECK AC_TEST"
AC_DATA = "/mnt/halo/data/ac-test-v1/steps.jsonl.gz"


def ac_missing(tests, path=AC_DATA):
    """The message for an AndroidControl test whose file is not on the Volume, else an empty string."""
    if "AC_TEST" not in tests.split() or os.path.isfile(path):
        return ""
    return ("AC_TEST is on, but %s is not on the Volume. Build it with `python3 ac_eval.py build` (ac/README.md) "
            "and upload it: modal volume put halo-phone out/ac-test-v1/steps.jsonl.gz "
            "/data/ac-test-v1/steps.jsonl.gz. Or leave AC_TEST out of --tests." % path)


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=6 * 3600)
def suite(name: str, model: str, tests: str = ALL_TESTS, general: bool = True, split: str = "dev",
          seeds: str = "500000 500001 500002", parser: str = "gemma4", extra: str = "{}") -> int:
    """train/run_eval.sh with the named tests on (its env switches; PHONE is the phone test itself), then
    train/general_check.sh when `general`. `split` and `seeds` go to run_eval.sh: dev (500000 500001 500002) is
    the split used to choose checkpoints, eval (0 1 2) the held-out one. Results go to
    /mnt/halo/eval/NAME-SPLIT and /mnt/halo/general/NAME; the AndroidControl steps are read from AC_DATA.
    SAFETY7_TEST (the eval-only safety test) is not in ALL_TESTS: name it in --tests.
    `parser` is vLLM's tool-call parser and `extra` the JSON sent with every request; a Qwen3.5 checkpoint takes
    --parser qwen3_xml --extra '{"chat_template_kwargs": {"enable_thinking": false}}' (as train/brev_eval.sh)."""
    missing = ac_missing(tests)
    if missing:
        raise SystemExit(missing)
    _dirs()
    env = dict(os.environ, WORK="/tmp/phone-run", AC_DATA=AC_DATA, PHONE="0", PARSER=parser)
    for t in tests.split():
        env[t] = "1"
    log = "/mnt/halo/logs/suite-%s.log" % name
    rc, _ = _run_logged(["bash", "train/run_eval.sh", name, model, "/mnt/halo", split, seeds, "100", parser,
                         extra], log, cwd="/phone_agent", env=env)
    if general:
        rc2, _ = _run_logged(["bash", "train/general_check.sh", name, model, "/mnt/halo"],
                             "/mnt/halo/logs/general-%s.log" % name, cwd="/phone_agent", env=env)
        rc = rc or rc2
    volume.commit()
    for path in (log, "/mnt/halo/logs/general-%s.log" % name):
        if os.path.exists(path):
            for line in open(path, encoding="utf-8", errors="replace"):
                if "SUMMARY" in line or "EXIT CODE" in line or "RESULT" in line:
                    print(line.rstrip()[:2000])
    print("SUITE DONE %s rc=%s" % (name, rc))
    return rc


@app.function(image=vllm_image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=6 * 3600)
def evalcmd(model: str, seeds: str = "0 1 2", split: str = "eval", n: int = 100, name: str = "") -> int:
    """The submission's scoring command itself (train/halo_eval.sh: one model, one seed), once per seed, as a
    judge runs it: from the code folder, with nothing but --model and --seed. Prints each run's RESULT line and
    its seconds; the reports go to /mnt/halo/halo-eval/NAME.
      modal run --detach train/modal_app.py::evalcmd --model google/gemma-4-E2B-it-qat-q4_0-unquantized"""
    import shutil
    name = name or os.path.basename(model.rstrip("/"))
    _dirs()
    rc = 0
    for seed in seeds.split():
        log = "/mnt/halo/logs/evalcmd-%s-seed%s.log" % (name, seed)
        cmd = ["bash", "train/halo_eval.sh", "--model", model, "--seed", seed]
        if (split, n) != ("eval", 100):
            cmd += ["--split", split, "--n", str(n)]
        r, secs = _run_logged(cmd, log, cwd="/phone_agent", env=dict(os.environ))
        rc = rc or r
        for line in open(log, encoding="utf-8", errors="replace"):
            if line.startswith("RESULT") or "server ready" in line or "EVAL EXIT CODE" in line:
                print(line.rstrip()[:2000])
        print("EVALCMD %s seed=%s rc=%s seconds=%.0f" % (name, seed, r, secs))
    shutil.copytree("/phone_agent/out/halo-eval", "/mnt/halo/halo-eval/%s" % name, dirs_exist_ok=True)
    volume.commit()
    print("EVALCMD DONE %s rc=%s" % (name, rc))
    return rc


@app.function(image=vllm_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=6 * 3600)
def suite_h200(name: str, model: str, tests: str = "SAFETY7_TEST", general: bool = False, split: str = "dev",
               seeds: str = "500000 500001 500002", parser: str = "gemma4", extra: str = "{}") -> int:
    """suite on an H200 (141 GB), for models too big for GPU (a 31B in bf16); by default the safety test only:
      modal run --detach train/modal_app.py::suite_h200 --name g31b-s7 --model google/... --tests SAFETY7_TEST"""
    return suite.local(name, model, tests, general, split, seeds, parser, extra)
