#!/bin/bash
# S 实验（换打乱种子重新训练）端到端预检：真实入口 main.py，各 1 轮，seed 0，两个股票池 × 打乱种子 1、2。核对：
#  1) 日志含 IndustryGraph ... shuffle=1 / shuffle=2，mode=gat；
#  2) 结果文件 universe、graph_mode=gat、shuffle_seed 列正确；
#  3) 第 0 轮训练损失：打乱种子 1 ≠ 2 ≠ 42（results_B*/graph_gat_rand_0.log）≠ 真实图（graph_gat_0.log）→ 新打乱种子生效。
# 预检用单独 tag（_pre），权重移到 preS/；通过后由人看过输出再手动启动 run_S.py。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
mkdir -p preS
echo "预检开始 $(date +%H:%M:%S)"
for U in csi300 csi800; do for K in 1 2; do
  $PY main.py --use-graph --graph-mode gat --shuffle-seed $K --tag-suffix _gat_rand${K}_pre --epochs 1 --no-early-stop --universe $U --out-dir preS --seeds 0 > preS/${U}_s${K}.log 2>&1 &
done; done
wait
echo "预检结束 $(date +%H:%M:%S)"
mv model/*_rand?_pre_0.pkl preS/ 2>/dev/null
echo "model/ 中 rand1/rand2 权重（正式运行前应为 0 个）：$(ls model | grep -c '_rand[12]_')"
for U in csi300 csi800; do
  RB=results_B; [ $U = csi800 ] && RB=results_B800
  echo "== $U 对照：真实图 / 打乱种子 42 第 0 轮"
  grep -m1 "Epoch 0" $RB/graph_gat_0.log | cut -c1-60; grep -m1 "Epoch 0" $RB/graph_gat_rand_0.log | cut -c1-60
  for K in 1 2; do echo "-- $U 打乱种子 $K"; grep -E "IndustryGraph.*shuffle|=== run|Epoch 0|Error|Traceback" preS/${U}_s${K}.log | cut -c1-160; done
done
echo "== 结果文件"; for f in preS/*.csv; do echo "-- $f"; cat "$f"; done
