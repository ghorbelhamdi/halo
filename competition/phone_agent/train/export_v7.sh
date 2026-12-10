# phone-mix-v7 inputs (simulator v1.7.0): the 12,000 phone rows again (device_status now prints the Device line),
# the five new suites (msg7 F16, info7 F17, shop7 F18, about7 F19, web7 F20; each also in background mode) and
# F15 (tools/build_f15.py: conversions answered by the untrained model, vague coding requests by open models).
# Then: build_mix.py --tool_keys sorted --seed 0 --source sim=export-base --source F15..F20, and
# merge_mix.py --base phone-mix-v6 --drop_prefix sim:train:1000000: --add that --seed 0
set -e
cd "$(dirname "$0")/.."
O=out/v7
python3 export.py --split train --seed 1000000 --n 12000 --out $O/export-base --no_steps
ex() {  # family suite n n_background seed
  python3 export.py --split train --suite $2 --seed $5 --n $3 --out $O/export-$1a --family $1
  python3 export.py --split train --suite $2 --variant background --seed $(($5 + 10000)) --n $4 --first_read 0.6 --out $O/export-$1b --family $1
  cat $O/export-$1a/episodes.jsonl $O/export-$1b/episodes.jsonl > $O/$1.jsonl
}
ex F16 msg7 1200 300 2100000
ex F17 info7 600 150 2200000
ex F18 shop7 600 150 2300000
ex F19 about7 500 150 2400000
ex F20 web7 700 200 2500000
wc -l $O/F1[5-9].jsonl $O/F20.jsonl
echo EXPORTS DONE
