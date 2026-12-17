#!/bin/bash
# 3 架构 x 2 学习率,固定 25 轮不早停,seed 0,221 维输入。三路并行(GPU 利用率只有三成)。
cd "$(dirname "$0")" || exit 1
run(){ PYTHONUNBUFFERED=1 PYTHONUTF8=1 python run_arch.py --arch $1 --d-feat 221 --seeds 0 --epochs 25 --lr $2 --no-early-stop --tag-suffix "_lr$2" 2>&1 | grep -viE "futurewarning|daily_count" | grep -E "^seed" | sed "s/^/[$1 lr=$2] /"; }
run gru 1e-5 & run lstm 1e-5 & run transformer 1e-5 & wait
run gru 1e-4 & run lstm 1e-4 & run transformer 1e-4 & wait
echo "=== 全部完成 ==="
