#!/usr/bin/env bash
# Run after build.sh. The prompt matches the Italian phase A capture.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-"$HOME/muse-b1-smoke"}
python3 engram/generate.py --out "$out" --raw --alphas 0,0.5,1,1 \
    --temperature 0 --max-tokens 32 --workers 8 --save-raw \
    --prompt "La città di Roma è la capitale d'Italia. Il Colosseo è un antico anfiteatro romano situato nel centro della città. La Torre Eiffel si trova a Parigi. Albert Einstein formulò la teoria della relatività. La velocità della luce nel vuoto è di 299792458 metri al secondo. Microsoft è stata fondata da Bill Gates e Paul Allen nel 1975."
python3 - "$out/report.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf8") as f:
    runs=json.load(f)["runs"]
def check(ok, err):
    if not ok:
        raise SystemExit(err)
check([r["alpha"] for r in runs] == [0,.5,1,1], "Incomplete sweep")
for r in runs:
    pp,tg=r["prefill"],r["decode"]
    check(pp["processed"] == 80, "Different tokenizer or prompt")
    check(tg["processed"] >= 1, "No decode step, inspect report")
    if not r["alpha"]:
        check(pp["lookup_s"] == tg["lookup_s"] == 0, "Unexpected donor access")
        continue
    check([i for i,g in pp["gates"]] == [1,47], "Gate positions differ from phase A")
    check(all(80 <= i < 80+tg["processed"] for i,g in tg["gates"]), "Bad decode positions")
    check(tg["valid"] > 0, "No valid donor vectors during decode")
check(runs[2]["ids"] == runs[3]["ids"], "Greedy repeat diverged, inspect report")
print("PASS B1 smoke")
PY
