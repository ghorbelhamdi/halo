# phone-mix-v6 inputs (simulator v1.6.0): the 12,000 phone rows again (calculator separators in train worlds) and
# F14 news. Then: build_mix.py --tool_keys sorted --seed 0 --source sim=export-base --source F14=F14.jsonl, and
# merge_mix.py --base phone-mix-v5 --drop_prefix sim:train:1000000: --add that --seed 0
set -e
cd "$(dirname "$0")/.."
O=out/v6
python3 export.py --split train --seed 1000000 --n 12000 --out $O/export-base --no_steps
python3 export.py --split train --suite news --seed 1900000 --n 800 --out $O/export-F14a --family F14
python3 export.py --split train --suite news --variant background --seed 1910000 --n 300 --first_read 0.6 --out $O/export-F14b --family F14
cat $O/export-F14a/episodes.jsonl $O/export-F14b/episodes.jsonl > $O/F14.jsonl
echo EXPORTS DONE
