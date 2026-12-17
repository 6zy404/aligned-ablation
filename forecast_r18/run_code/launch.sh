#!/bin/bash
# R18 launcher on a server. Usage: bash launch.sh c1|c2   (run from the working folder R18_BASE)
# c1 = ETTm1, c2 = weather. Tool tests first (informative), then the gate checks; formal runs start only if check passes.
set -e
ROLE=$1
PY=${R18_PY:-python}
BASE=${R18_BASE:-$(pwd)}
case "$ROLE" in
  c1) DS=ETTm1 ;;
  c2) DS=weather ;;
  w2) DS=weather ;;
  *) echo "role must be c1, c2 or w2"; exit 1 ;;
esac
# w2: second machine, Weather seeds 8-15 only (seeds 0-7 run on the first machine)
EXTRA="--workers 8 --out $BASE/results"
[ "$ROLE" = w2 ] && EXTRA="--seeds 8-15 --workers 12 --out $BASE/results/wx2"
cd $BASE
( cd tool && $PY -m pytest -q tests > $BASE/tool_tests_$ROLE.log 2>&1; echo "tool tests exit $?" >> $BASE/tool_tests_$ROLE.log; \
  $PY examples/toy_ablation.py >> $BASE/tool_tests_$ROLE.log 2>&1 || echo "toy example failed" >> $BASE/tool_tests_$ROLE.log ) || true
cd $BASE/exp
CHK_OUT=$BASE/results; [ "$ROLE" = w2 ] && CHK_OUT=$BASE/results/wx2
nohup bash -c "$PY run_all.py check --data $BASE/data --datasets $DS --out $CHK_OUT && $PY run_all.py run --data $BASE/data --datasets $DS $EXTRA" > $BASE/r18_$ROLE.log 2>&1 &
echo "launched $ROLE ($DS), pid $!"
