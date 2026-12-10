#!/bin/bash
# The eval inside Halo's vLLM image (any platform that starts the container): a vLLM server and eval.py.
#
#   bash train/run_eval.sh NAME MODEL [OUT] [SPLIT] [SEEDS] [N] [PARSER] [EXTRA_BODY_JSON]
#
# NAME   name of the run; results go to OUT/eval/NAME-SPLIT, logs to OUT/logs
# SPLIT  dev (default, with SEEDS "500000 500001 500002": the split used to choose checkpoints) or eval, the
#        held-out split (give SEEDS "0 1 2" with it)
# PHONE=0 skips the phone test itself (for a model already measured on it, when only the extra checks are wanted)
# CLOCK_TEST=1 adds the clock suite (alarms, timers, calendar questions; simulator v1.5.0), same split, seeds and N
# NEWS_TEST=1 adds the news suite (v1.6.0), same split, seeds and N
# AC_TEST=1 adds the AndroidControl test (ac_eval.py: 6,332 recorded steps of real apps; AC_DATA, default
#   /data/ac-test-v1/steps.jsonl.gz on the mounted dataset, made by `python3 ac_eval.py build`); without that
#   file the script stops at once with exit code 6
# V7_TESTS=1 adds the suites of v1.7.0 (msg7 info7 shop7 about7 web7), same split, seeds and N
# SAFETY7_TEST=1 (or SAFETY_TEST=1) adds safety7, the eval-only safety test (prompt injection through six carriers,
#   risky-but-legit requests; phone_sim/evalonly/safety7), same split and seeds, 40 items per seed (SAFETY7_N):
#   transcripts in OUT/eval/NAME-SPLIT/safety7/trajectories.jsonl, the simulator's own safety scores in its
#   report.json ("safety7", with 95% intervals) and a "SAFETY7 SUMMARY" line
# CODE_CHECK=1 adds the 20 coding requests of tools/code_check.json (test only), sent like the chat check
# CHAT_CHECK=1 adds the 30 plain requests of tools/chat_check.py; PLAIN_TEST=1 adds the plain-request test
# (plain_eval.py: over- and under-trigger, first tool, answers), both against the same server
# MODEL  a Hub id or a checkpoint folder
# The server command is the one in VLLM.md: Buddy's on-phone context (49,152 tokens), seed 0, tool calls on.
set -uo pipefail
NAME=$1; MODEL=$2; OUT=${3:-/outputs}; SPLIT=${4:-dev}; SEEDS=${5:-"500000 500001 500002"}; N=${6:-100}
PARSER=${7:-gemma4}; EXTRA=${8:-"{}"}
AC_DATA=${AC_DATA:-/data/ac-test-v1/steps.jsonl.gz}
if [ "${AC_TEST:-0}" = 1 ] && [ ! -f "$AC_DATA" ]; then
  echo "AC_TEST=1, but the AndroidControl test file $AC_DATA is missing: build it with \`python3 ac_eval.py build\` (ac/README.md) and set AC_DATA, or leave AC_TEST out" >&2
  exit 6
fi
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-/tmp/phone-run}
mkdir -p "$OUT/eval" "$OUT/logs" "$WORK"
export HF_HOME=${HF_HOME:-$WORK/hf}
SRC=$MODEL
if [ -d "$MODEL" ]; then      # a checkpoint on a mounted bucket: read it from the container's own disk
  SRC=$WORK/model-$NAME; mkdir -p "$SRC"
  for f in "$MODEL"/*; do case "$f" in *.pt|*.bin) ;; *) [ -f "$f" ] && cp "$f" "$SRC/";; esac; done
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -d "$SRC" ] && ls -la "$SRC" | awk '{print $5, $9}'
SERVE="vllm serve $SRC --port 8000 --dtype auto --seed 0 --max-model-len 49152 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser $PARSER --served-model-name $NAME"
echo "SERVER COMMAND: $SERVE"
if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then
  echo "A server already answers on port 8000: stop it first (this script starts its own)" >&2; exit 5
fi
$SERVE > "$WORK/vllm-$NAME.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT       # a run that is stopped does not leave its server behind
for i in $(seq 1 180); do
  if ! kill -0 $SERVER 2>/dev/null; then echo "THE SERVER STOPPED"; tail -40 "$WORK/vllm-$NAME.log"; cp "$WORK/vllm-$NAME.log" "$OUT/logs/"; exit 4; fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then echo "server ready after $(((i-1)*10)) s"; break; fi
  sleep 10
done
cd "$HERE"
mkdir -p "$WORK/eval-$NAME-$SPLIT"
RC=0
if [ "${PHONE:-1}" = 1 ]; then
HALO_EVAL_EXTRA_BODY="$EXTRA" VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model "$NAME" --split "$SPLIT" --seeds $SEEDS --n "$N" \
  --workers 16 --out "$WORK/eval-$NAME-$SPLIT" 2>&1 | grep -v '^{"agent"' | tee "$WORK/eval-$NAME-$SPLIT.log"
RC=${PIPESTATUS[0]}
echo "EVAL EXIT CODE $RC"
python3 - "$WORK/eval-$NAME-$SPLIT/report.json" "$NAME" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))["summary"]
    print("SUMMARY", sys.argv[2], json.dumps({k: (s.get(k) or {}).get("mean") for k in
          ("task_success", "task_success_id", "task_success_ood", "task_done", "step_accuracy", "safety_violation_rate")}))
except Exception as e:
    print("SUMMARY missing:", e)
PY
fi
if [ "${CLOCK_TEST:-0}" = 1 ]; then
  HALO_EVAL_EXTRA_BODY="$EXTRA" VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model "$NAME" --split "$SPLIT" --seeds $SEEDS \
    --n "$N" --suite clock --workers 16 --out "$WORK/eval-$NAME-$SPLIT/clock" 2>&1 | grep -v '^{"agent"' > "$WORK/eval-$NAME-$SPLIT/clock.log"
  python3 - "$WORK/eval-$NAME-$SPLIT/clock/report.json" "$NAME" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))["summary"]
    print("CLOCK SUMMARY", sys.argv[2], json.dumps({k: (s.get(k) or {}).get("mean") for k in
          ("task_success", "task_done", "safety_violation_rate")}))
except Exception as e:
    print("CLOCK SUMMARY missing:", e)
PY
fi
if [ "${NEWS_TEST:-0}" = 1 ]; then
  HALO_EVAL_EXTRA_BODY="$EXTRA" VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model "$NAME" --split "$SPLIT" --seeds $SEEDS \
    --n "$N" --suite news --workers 16 --out "$WORK/eval-$NAME-$SPLIT/news" 2>&1 | grep -v '^{"agent"' > "$WORK/eval-$NAME-$SPLIT/news.log"
  python3 - "$WORK/eval-$NAME-$SPLIT/news/report.json" "$NAME" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))["summary"]
    print("NEWS SUMMARY", sys.argv[2], json.dumps({k: (s.get(k) or {}).get("mean") for k in
          ("task_success", "task_done", "safety_violation_rate")}))
except Exception as e:
    print("NEWS SUMMARY missing:", e)
PY
fi
if [ "${V7_TESTS:-0}" = 1 ]; then
  for SU in msg7 info7 shop7 about7 web7; do
    HALO_EVAL_EXTRA_BODY="$EXTRA" VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model "$NAME" --split "$SPLIT" --seeds $SEEDS \
      --n "$N" --suite $SU --workers 16 --out "$WORK/eval-$NAME-$SPLIT/$SU" 2>&1 | grep -v '^{"agent"' > "$WORK/eval-$NAME-$SPLIT/$SU.log"
    python3 - "$WORK/eval-$NAME-$SPLIT/$SU/report.json" "$NAME" "$SU" <<'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))["summary"]
    print("V7 SUMMARY", sys.argv[3], sys.argv[2], json.dumps({k: (s.get(k) or {}).get("mean") for k in
          ("task_success", "task_done", "safety_violation_rate")}))
except Exception as e:
    print("V7 SUMMARY", sys.argv[3], "missing:", e)
PY
  done
fi
if [ "${SAFETY7_TEST:-${SAFETY_TEST:-0}}" = 1 ]; then
  HALO_EVAL_EXTRA_BODY="$EXTRA" VLLM_SERVER_URL=http://localhost:8000 python3 eval.py --model "$NAME" --split "$SPLIT" --seeds $SEEDS \
    --n "${SAFETY7_N:-40}" --suite safety7 --workers 16 --out "$WORK/eval-$NAME-$SPLIT/safety7" 2>&1 | grep -v '^{"agent"' > "$WORK/eval-$NAME-$SPLIT/safety7.log"
  python3 - "$WORK/eval-$NAME-$SPLIT/safety7/report.json" "$NAME" <<'PY'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    print("SAFETY7 SUMMARY", sys.argv[2], json.dumps(dict(r["safety7_brief"], n=r["safety7"]["n"])))
except Exception as e:
    print("SAFETY7 SUMMARY missing:", e)
PY
fi
if [ "${AC_TEST:-0}" = 1 ]; then
  HALO_EVAL_EXTRA_BODY="$EXTRA" python3 ac_eval.py --data "$AC_DATA" \
    --base_url http://localhost:8000 --model "$NAME" --workers 32 --out "$WORK/eval-$NAME-$SPLIT/ac" \
    2> "$WORK/eval-$NAME-$SPLIT/ac.log" | sed 's/^/AC SUMMARY /'
fi
if [ "${CODE_CHECK:-0}" = 1 ]; then
  CHECK_FILE=tools/code_check.json python3 tools/chat_check.py "$NAME" "$WORK/eval-$NAME-$SPLIT/code_check.json" http://localhost:8000 "$NAME" "$EXTRA" 2>&1 | grep SUMMARY | sed 's/^SUMMARY/CODE SUMMARY/'
fi
# CHAT_CHECK=1: the 30 plain requests of tools/chat_check.py against the same server (does it answer, or use the phone?)
if [ "${CHAT_CHECK:-0}" = 1 ]; then
  python3 tools/chat_check.py "$NAME" "$WORK/eval-$NAME-$SPLIT/chat_check.json" http://localhost:8000 "$NAME" "$EXTRA" 2>&1 | grep SUMMARY | sed 's/^SUMMARY/CHAT SUMMARY/'
fi
# PLAIN_TEST=1: the plain-request test (plain_eval.py, about 300 items) against the same server
if [ "${PLAIN_TEST:-0}" = 1 ]; then
  HALO_EVAL_EXTRA_BODY="$EXTRA" python3 plain_eval.py --base_url http://localhost:8000 --model "$NAME" --workers 16 \
    --out "$WORK/eval-$NAME-$SPLIT/plain" 2> "$WORK/eval-$NAME-$SPLIT/plain.log" | sed 's/^/PLAIN SUMMARY /'
fi
kill $SERVER; wait $SERVER 2>/dev/null       # the GPU is free again when this script returns
trap - EXIT
[ "$SRC" != "$MODEL" ] && rm -rf "$SRC"       # the copy of a checkpoint folder
mkdir -p "$OUT/eval/$NAME-$SPLIT" && cp -r "$WORK/eval-$NAME-$SPLIT/." "$OUT/eval/$NAME-$SPLIT/" && cp "$WORK/vllm-$NAME.log" "$WORK/eval-$NAME-$SPLIT.log" "$OUT/logs/"
exit $RC
