#!/bin/bash
# phone-mix-v2: phone-mix-v1's rows and the eight new families, in both tool key orders.
#
#   AC=OUT/v1_filled/train/episodes.jsonl bash train/build_v2_mix.sh GEN [DISTILLED]
#
# GEN        the folder that holds phone-mix-v1's inputs (sim-v1.3.0/episodes.jsonl) and v2/ (tools/build_v2.py
#            sims and prompts were run into GEN/v2)
# DISTILLED  the answers of train/run_distill.sh; without it every plain answer is the fallback's and the mixes
#            are written as phone-mix-v2-fallback and phone-mix-v2n-fallback (provisional)
# AC         phone-mix-v1's AndroidControl rows: OUT/v1_filled/train/episodes.jsonl of ac/README.md (required)
set -euo pipefail
USAGE="usage: AC=OUT/v1_filled/train/episodes.jsonl bash train/build_v2_mix.sh GEN [DISTILLED]"
[ $# -ge 1 ] && [ -n "${AC:-}" ] || { echo "$USAGE" >&2; exit 2; }
[ -f "$AC" ] || { echo "AC: no such file: $AC" >&2; echo "$USAGE" >&2; exit 2; }
GEN=$1; DIST=${2:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SUFFIX=""
if [ -z "$DIST" ]; then SUFFIX="-fallback"; fi
python3 "$HERE/tools/build_v2.py" rows --out "$GEN/v2" ${DIST:+--distilled "$DIST"}
for keys in sorted natural; do
  if [ $keys = natural ]; then name=phone-mix-v2n$SUFFIX; else name=phone-mix-v2$SUFFIX; fi
  python3 "$HERE/train/build_mix.py" --out "$GEN/$name" --tool_keys $keys --seed 0 \
    --source sim="$GEN/sim-v1.3.0/episodes.jsonl" --source androidcontrol="$AC" \
    --source F1="$GEN/v2/F1.jsonl" --source F2="$GEN/v2/F2.jsonl" --source F3="$GEN/v2/F3.jsonl" \
    --source F4="$GEN/v2/F4.jsonl" --source F5="$GEN/v2/F5.jsonl" --source F6="$GEN/v2/F6.jsonl" \
    --source F7="$GEN/v2/F7.jsonl" --source F8="$GEN/v2/F8.jsonl"
  cp "$GEN/v2/plain_rows.json" "$GEN/$name/plain_rows.json"
done
