# phone-mix-v4 inputs (simulator v1.5.0). Then: build_mix.py --tool_keys sorted --seed 0 --source sim=export-base --source F11=(F11a+F11b+F11c) --source F12=export-F12,
# and merge_mix.py --base phone-mix-v3 --drop_prefix sim:train:1000000: --add that --seed 0 (45,580 rows, train.jsonl sha256 461c943942dac74f...)
# export-base below was run once with the same line as the others: export.py --split train --seed 1000000 --n 12000 --out $O/export-base --no_steps
set -e
cd "$(dirname "$0")/.."
O=out/v4
python3 export.py --split train --suite clock --seed 1800000 --n 1500 --out $O/export-F11a --family F11
python3 export.py --split train --suite clock --variant background --seed 1810000 --n 1000 --first_read 0.6 --out $O/export-F11b --family F11
python3 export.py --split train --suite clock --variant start --seed 1820000 --n 300 --out $O/export-F11c --family F11
python3 export.py --split train --variant background --seed 1220000 --n 1000 --first_read 0.6 --out $O/export-F12 --family F12
echo EXPORTS DONE
