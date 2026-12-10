#!/bin/bash
# The submission's scoring command: ONE model and ONE seed, inside Halo's public vLLM image, from a clean checkout.
#
#   bash train/halo_eval.sh --model MODEL --seed SEED [--split eval] [--n 100] [--out DIR] [--no-ac]
#
# MODEL  a Hub id (public: no token is read) or a checkpoint folder
# SEED   one seed of the split. The reported numbers are the eval split's seeds 0, 1 and 2, 100 items each.
# It starts a vLLM server with the command of VLLM.md (Buddy's on-phone context, seed 0, tool calls on), runs
# the phone test (eval.py) against it and stops the server. The test is the simulator: besides the model
# download nothing is fetched and nothing is uploaded. Against the same server it then runs the AndroidControl
# test (ac_eval.py on ac/test-v1/steps.jsonl.gz: 6,332 recorded steps of real apps, each asked once at
# temperature 0, so its numbers do not depend on SEED; the headline is the accuracy on the action steps);
# --no-ac leaves it out. The last line it prints is
#   RESULT {"model": MODEL, "split": SPLIT, "seed": SEED, "n": N, "exit_code": 0, "task_success": ..., ...,
#           "androidcontrol_step_acc": ..., "androidcontrol_step_acc_ci95": [...]}
# and DIR (default out/halo-eval) keeps eval/NAME-SPLIT/report.json with every item's transcript beside it,
# and ac/ac_report.json there. A run starts with its own result folders empty, so the line never shows an
# earlier run's numbers: a run that failed has "exit_code" other than 0 and an "error" key instead of scores.
# Exit code: eval.py's own, 4 when the server did not start, 5 when another server holds port 8000, 7 when
# only the AndroidControl test failed, 2 for a bad command line.
set -uo pipefail
MODEL=""; SEED=""; SPLIT=eval; N=100; OUT=""; AC=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model|--seed|--split|--n|--out) [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; };;
  esac
  case "$1" in
    --model) MODEL=${2:-}; shift 2;; --model=*) MODEL=${1#*=}; shift;;
    --seed) SEED=${2:-}; shift 2;; --seed=*) SEED=${1#*=}; shift;;
    --split) SPLIT=${2:-}; shift 2;; --split=*) SPLIT=${1#*=}; shift;;
    --n) N=${2:-}; shift 2;; --n=*) N=${1#*=}; shift;;
    --out) OUT=${2:-}; shift 2;; --out=*) OUT=${1#*=}; shift;;
    --no-ac) AC=0; shift;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$MODEL" ] || { echo "--model is missing" >&2; exit 2; }
case "$SEED" in ''|*[!0-9]*) echo "--seed takes one whole number" >&2; exit 2;; esac
case "$N" in ''|*[!0-9]*) echo "--n takes one whole number" >&2; exit 2;; esac
case "$SPLIT" in eval|dev) ;; *) echo "--split is eval or dev" >&2; exit 2;; esac
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$HERE/out/halo-eval}; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
# the whole id names the run (two owners' models of one name stay apart); a folder is named by its last two parts
NAME=$(printf '%s' "$MODEL" | sed 's#/*$##' | awk -F/ '{print (NF > 1 ? $(NF-1) "-" $NF : $NF)}' | tr -c 'A-Za-z0-9._-' '-' | sed 's/^-*//; s/-*$//')-seed$SEED
WORK=${WORK:-/tmp/phone-run}; export WORK
rm -rf "$OUT/eval/$NAME-$SPLIT" "$WORK/eval-$NAME-$SPLIT" "$WORK/eval-$NAME-$SPLIT.log"      # nothing of an earlier run
ACFILE=$HERE/ac/test-v1/steps.jsonl.gz
if [ $AC = 1 ] && [ ! -f "$ACFILE" ]; then echo "$ACFILE is missing: the AndroidControl test is left out" >&2; AC=0; fi
# run_eval.sh in a process group of its own, so that stopping this script stops the server and the test with it
GROUP=""; command -v setsid > /dev/null && GROUP=setsid
AC_TEST=$AC AC_DATA=$ACFILE $GROUP bash "$HERE/train/run_eval.sh" "$NAME" "$MODEL" "$OUT" "$SPLIT" "$SEED" "$N" &
CHILD=$!
trap 'kill -TERM -- -$CHILD 2>/dev/null; kill -TERM $CHILD 2>/dev/null; exit 143' TERM INT HUP
wait $CHILD
RC=$?
trap - TERM INT HUP
for i in $(seq 1 30); do pgrep -f "vllm serve" > /dev/null || break; sleep 2; done     # the next run needs the GPU
pgrep -f "vllm serve" > /dev/null && echo "a vllm server is still running after this run" >&2
[ $RC = 0 ] && [ $AC = 1 ] && [ ! -f "$OUT/eval/$NAME-$SPLIT/ac/ac_report.json" ] && RC=7
python3 - "$OUT/eval/$NAME-$SPLIT/report.json" "$MODEL" "$SPLIT" "$SEED" "$N" "$AC" "$RC" <<'PY'
import json, os, sys
path, model, split, seed, n, ac, rc = sys.argv[1:8]
head = {"model": model, "split": split, "seed": int(seed), "n": int(n), "exit_code": int(rc)}
try:
    s = json.load(open(path))["summary"]
    for k in ("task_success", "task_success_id", "task_success_ood", "step_accuracy", "safety_violation_rate"):
        head[k] = (s.get(k) or {}).get("mean")
except Exception as e:
    head["error"] = "no report (%s)" % type(e).__name__
if ac == "1":
    try:
        a = json.load(open(os.path.join(os.path.dirname(path), "ac", "ac_report.json")))["summary"]
        head["androidcontrol_step_acc"] = a["step_acc"]
        head["androidcontrol_step_acc_ci95"] = a["step_acc_ci95"]
    except Exception as e:
        head["androidcontrol_error"] = "no report: %s" % e
print("RESULT " + json.dumps(head))
PY
exit $RC
