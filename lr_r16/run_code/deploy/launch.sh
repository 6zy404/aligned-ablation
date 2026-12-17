#!/bin/bash
# R16 launcher on a server (plan v2). Usage: bash launch.sh m1|m2|m3|m4|vit   (run from the working folder R16_BASE)
# MASTER machines: bitwise check against the paper's original runs first; formal runs start only if it passes.
set -e
ROLE=$1
PY=${R16_PY:-python}
BASE=${R16_BASE:-$(pwd)}
case "$ROLE" in
  m1) ARGS="--lrs 1e-4 --seeds 0-7 --curve-seeds 1 --workers 9"; PROBE="--lr-probe" ;;
  m2) ARGS="--lrs 1e-4 --seeds 8-15 --curve-seeds 2 --workers 9"; PROBE="" ;;
  m3) ARGS="--lrs 1e-3 --seeds 0-7 --curve-seeds 3 --workers 9"; PROBE="" ;;
  m4) ARGS="--lrs 1e-3 --seeds 8-15 --workers 8"; PROBE="" ;;
  vit) ;;
  *) echo "role must be m1..m4 or vit"; exit 1 ;;
esac
if [ "$ROLE" = vit ]; then
  mkdir -p $BASE/cifar10
  [ -d $BASE/cifar10/cifar-10-batches-py ] || tar xzf $BASE/cifar-10-python.tar.gz -C $BASE/cifar10
  cd $BASE/vit
  nohup bash -c "$PY run_lr_vit.py check --data $BASE/cifar10/cifar-10-batches-py && $PY run_lr_vit.py run --data $BASE/cifar10/cifar-10-batches-py --workers 4" > $BASE/r16_vit.log 2>&1 &
else
  cd $BASE/master
  nohup bash -c "$PY run_lr.py --check $PROBE --python $PY && $PY run_lr.py $ARGS --python $PY" > $BASE/r16_$ROLE.log 2>&1 &
fi
echo "launched $ROLE, pid $!"
