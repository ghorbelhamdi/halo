# phone-mix-v5 inputs: F11 again (clock suite, same seeds, the expert reads the date first) and F13 (tools/build_f13.py distill, HF job 6b124c079a452457e186bed4, 1,182 kept).
# Then: build_mix.py --tool_keys sorted --seed 0 --source F11 --source F13, and merge_mix.py --base phone-mix-v4 --drop_prefix F11: --add that --seed 0 (46,762 rows, sha256 5b45c4a795fdb0bd...)
set -e
cd "$(dirname "$0")/.."
O=out/v5
python3 export.py --split train --suite clock --seed 1800000 --n 1500 --out $O/export-F11a --family F11
python3 export.py --split train --suite clock --variant background --seed 1810000 --n 1000 --first_read 0.6 --out $O/export-F11b --family F11
python3 export.py --split train --suite clock --variant start --seed 1820000 --n 300 --out $O/export-F11c --family F11
cat $O/export-F11a/episodes.jsonl $O/export-F11b/episodes.jsonl $O/export-F11c/episodes.jsonl > $O/F11.jsonl
echo EXPORTS DONE
