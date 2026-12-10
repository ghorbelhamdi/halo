r"""Modal jobs for phone-mix-v8's general-skill family (d): step 0 (where did v7 lose against the base?) and the
answer pass of F9b/F10b (tools/build_general8.py). Its own app, so it never touches the training or suite jobs.

  # step 0: IFEval with per-sample output (per instruction kind) and BFCL v3 per item, one model per job
  modal run --detach train/modal_general8.py::step0 --name base8 \
      --model /mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio
  modal run --detach train/modal_general8.py::step0 --name v7-4161 --model /mnt/halo/checkpoints/buddy-e2b-v7-1/checkpoint-4161
  python3 tools/general_diff.py --base DIR/base8 --other DIR/v7-4161          # after `modal volume get`

  # the answers: the UNTRAINED base answers every F9b/F10b prompt (greedy, seed 0)
  modal volume put halo-phone F9b_prompts.jsonl /general8/prompts/F9b_prompts.jsonl   (and F10b_prompts.jsonl)
  modal run --detach train/modal_general8.py::distill

Results go to /mnt/halo/general8/ on the Volume `halo-phone`. The vLLM server is the one of train/general_check.sh
(context 8,192, tool calls on, gemma4 parser); lm-evaluation-harness 0.4.13 as there. Step 0 keeps the sample files
on the Volume only: they hold the benchmark's prompts, which no builder reads (tools/general_diff.py prints counts
per instruction kind and BFCL category, never item text).
"""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

HALO = "1.3.0"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if modal.is_local() else Path("/phone_agent")
GPU = "H100"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-%s" % HALO
NOAUDIO = "/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio"
LM_EVAL = "0.4.13"
IGNORE = ["out", "ac_data", "llm_logs", "__pycache__", ".git", "plain", "trajectories"]

app = modal.App("halo-phone-general8")
volume = modal.Volume.from_name("halo-phone", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
    .run_commands('ln -sf "$(command -v python3)" /usr/local/bin/python', "python3 -m pip install modal==1.7.0",
                  "python3 -m pip install 'lm-eval[api,ifeval]==%s'" % LM_EVAL)
    .env({"HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp"})
    .add_local_dir(str(ROOT), "/phone_agent", ignore=IGNORE)
)


def _server(model, name, log, max_len=8192):
    import urllib.request
    for sub in ("hf", "tmp", "general8", "logs"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    f = open(log, "w")
    p = subprocess.Popen(["vllm", "serve", model, "--port", "8000", "--dtype", "auto", "--seed", "0",
                          "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.85",
                          "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--served-model-name", name],
                         stdout=f, stderr=subprocess.STDOUT)
    for i in range(180):
        if p.poll() is not None:
            raise SystemExit("the vLLM server stopped: see " + log)
        try:
            urllib.request.urlopen("http://localhost:8000/health", timeout=5)
            print("server ready after %d s" % (i * 10), flush=True)
            return p
        except Exception:
            time.sleep(10)
    raise SystemExit("the vLLM server was not ready after 30 minutes")


def _run(cmd, cwd="/phone_agent"):
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=cwd).returncode
    print("RC %d after %d s: %s" % (rc, time.time() - t0, " ".join(cmd)[:200]), flush=True)
    return rc


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def step0(name: str, model: str = NOAUDIO) -> dict:
    """IFEval (541, chat template, greedy, seed 0) with --log_samples, and BFCL v3 simple/multiple/irrelevance per
    item (tools/bfcl_ast.py), both as train/general_check.sh runs them. Output: /mnt/halo/general8/NAME/."""
    t0 = time.time()
    out = "/mnt/halo/general8/" + name
    os.makedirs(out, exist_ok=True)
    srv = _server(model, name, out + "/vllm.log")
    try:
        chat = ("model=%s,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=32,max_retries=3,"
                "tokenized_requests=False" % name)
        rc1 = _run(["lm_eval", "--model", "local-chat-completions", "--model_args", chat, "--tasks", "ifeval",
                    "--apply_chat_template", "--gen_kwargs", "temperature=0", "--seed", "0", "--log_samples",
                    "--output_path", out + "/lm"])
        rc2 = _run(["python3", "tools/bfcl_ast.py", "--base_url", "http://localhost:8000", "--model", name,
                    "--dir", "/mnt/halo/tmp/bfcl", "--out", out + "/bfcl.json"])
    finally:
        srv.terminate()
    res = {"name": name, "model": model, "rc": [rc1, rc2], "seconds": round(time.time() - t0), "gpu": GPU}
    Path(out + "/result.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    print("RESULT " + json.dumps(res))
    return res


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def distill(prompts: str = "/mnt/halo/general8/prompts", out: str = "/mnt/halo/general8/distill",
            model: str = NOAUDIO, workers: int = 48) -> dict:
    """The untrained base answers F9b_prompts.jsonl and F10b_prompts.jsonl (tools/build_general8.py distill).
    The pass can be started again: a family whose output is already there is skipped."""
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    srv = _server(model, "base", out + "/vllm.log")
    rcs = {}
    try:
        for fam in ("F9b", "F10b"):
            src, dst = "%s/%s_prompts.jsonl" % (prompts, fam), "%s/%s_answers.jsonl" % (out, fam)
            if not os.path.exists(src) or os.path.exists(dst + ".done"):
                continue
            rcs[fam] = _run(["python3", "tools/build_general8.py", "distill", "--family", fam, "--prompts", src,
                             "--out", dst, "--base_url", "http://localhost:8000", "--model", "base",
                             "--workers", str(workers)])
            if rcs[fam] == 0:
                Path(dst + ".done").write_text("ok\n")
            volume.commit()
    finally:
        srv.terminate()
    res = {"rc": rcs, "seconds": round(time.time() - t0), "gpu": GPU, "model": model}
    Path(out + "/result.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    print("RESULT " + json.dumps(res))
    return res
