"""The eval on Modal: a vLLM server and `eval.py` in one Sandbox on Halo's vLLM image.

  python train/modal_eval.py --probe                                   # what the image holds (no GPU)
  python train/modal_eval.py --name base                               # the untrained model (default --model)
  python train/modal_eval.py --model /mnt/halo/checkpoints/<run>/checkpoint-N --name <run>
  python train/modal_eval.py --model ... --name <run> --split eval --seeds "0 1 2"   # the held-out split

The untrained model is the base of every submitted run, google/gemma-4-E2B-it-qat-q4_0-unquantized without
its audio tower, as `modal_app.py::sft` (or `::strip_audio`) leaves it on the Volume.

A Sandbox runs plain commands in the image, so Modal's own Python runner does not have to start inside
it (as a Function it does not: the runner fails there with "No module named 'typing_extensions'").
Results: /mnt/halo/eval/<name>-<split>/ and /mnt/halo/logs/ on the Volume `halo-phone`.
"""
import argparse
import shlex
import sys
from pathlib import Path

import modal

HALO = "1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-%s" % HALO
ROOT = Path(__file__).resolve().parent.parent
BASE = "/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio"
IGNORE = ["out", "ac_data", "llm_logs", "__pycache__", ".git"]

SERVE = ("vllm serve {model} --port 8000 --dtype auto --seed {seed} --max-model-len {max_len} "
         "--gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser {parser} "
         "--served-model-name {name}")

SCRIPT = r"""
set -u
mkdir -p /mnt/halo/hf /mnt/halo/tmp /mnt/halo/logs /mnt/halo/eval
export HF_HOME=/mnt/halo/hf TMPDIR=/mnt/halo/tmp
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "SERVER COMMAND: {serve}"
{serve} > /mnt/halo/logs/vllm-{name}.log 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  if ! kill -0 $SERVER 2>/dev/null; then echo "THE SERVER STOPPED"; tail -40 /mnt/halo/logs/vllm-{name}.log; exit 4; fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then echo "server ready after $((i*10)) s"; break; fi
  sleep 10
done
cd /phone_agent
HALO_EVAL_EXTRA_BODY={extra} VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model {name} --split {split} --seeds {seeds} --n {n} \
  --workers {workers} --out /mnt/halo/eval/{name}-{split} 2>&1 | tee /mnt/halo/logs/eval-{name}-{split}.log
RC=${{PIPESTATUS[0]}}
echo "EVAL EXIT CODE $RC"
grep -c -i "error" /mnt/halo/logs/vllm-{name}.log | sed 's/^/server log lines with error: /'
kill $SERVER; sync
exit $RC
"""

PROBE = r"""
echo PATH=$PATH; echo PYTHONPATH=${PYTHONPATH:-}; env | grep -i -E "^PYTHON|^VIRTUAL|^VLLM" ; 
for p in python python3 vllm pip curl; do printf "%s -> " $p; command -v $p || echo none; done
python3 -V; python3 -c "import vllm, sys; print('vllm', vllm.__version__, sys.executable)"
python3 -c "import typing_extensions; print('typing_extensions', typing_extensions.__file__)"
vllm serve --help 2>/dev/null | grep -E "tool-call-parser" -A3 | head -8
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--model", default=BASE, help="a Hub id or a folder on the Volume (default: the untrained model)")
    ap.add_argument("--name", default="")
    ap.add_argument("--split", default="dev", help="dev (to choose checkpoints) or eval (held out)")
    ap.add_argument("--seeds", default="500000 500001 500002", help='dev: "500000 500001 500002"; eval: "0 1 2"')
    ap.add_argument("--n", type=int, default=100, help="items per seed")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=49152, help="Buddy's on-phone context (OnPhone.CONTEXT)")
    ap.add_argument("--parser", default="gemma4", help="vLLM tool-call parser: gemma4, or hermes for Qwen")
    ap.add_argument("--extra_body", default="{}",
                    help='JSON merged into every request, for example {"chat_template_kwargs": '
                         '{"enable_thinking": false}} (Buddy runs Qwen with thinking off)')
    ap.add_argument("--gpu", default="H100")
    ap.add_argument("--timeout", type=int, default=2 * 3600)
    a = ap.parse_args()
    name = a.name or a.model.strip("/").replace("/", "_")
    app = modal.App.lookup("halo-phone-eval", create_if_missing=True)
    image = modal.Image.from_registry(VLLM_IMAGE).entrypoint([]).add_local_dir(str(ROOT), "/phone_agent", ignore=IGNORE)
    volume = modal.Volume.from_name("halo-phone", create_if_missing=True, version=2)
    if a.probe:
        script, gpu, timeout = PROBE, None, 600
    else:
        serve = SERVE.format(model=shlex.quote(a.model), seed=0, max_len=a.max_len, name=shlex.quote(name),
                             parser=a.parser)
        script = SCRIPT.format(serve=serve, name=name, split=a.split, seeds=a.seeds, n=a.n, workers=a.workers,
                               extra=shlex.quote(a.extra_body))
        gpu, timeout = a.gpu, a.timeout
    sb = modal.Sandbox.create("bash", "-c", script, image=image, gpu=gpu, volumes={"/mnt/halo": volume},
                              timeout=timeout, app=app)
    print("sandbox", sb.object_id, flush=True)
    for line in sb.stdout:
        print(line, end="", flush=True)
    sb.wait()
    err = sb.stderr.read()
    if err.strip():
        print("STDERR:", err[-3000:])
    print("SANDBOX EXIT CODE", sb.returncode)
    sys.exit(sb.returncode or 0)


if __name__ == "__main__":
    main()
