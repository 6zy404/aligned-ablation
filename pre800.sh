#!/bin/bash
# B800 端到端预检（真实入口 main.py，各 1 轮，seed 0），核对：
#  1) 日志含 IndustryGraph ... shuffle=None（真实图）/ shuffle=42（随机图），mode=gat；
#  2) 结果文件 universe=csi800、graph_mode=gat、shuffle_seed 列正确；
#  3) 第 0 轮训练损失：真实图 ≠ 随机图，且都 ≠ 基线（results_csi800/base_0.log 第 0 轮）→ 图分支接入、打乱生效。
# 沿用 preR.sh 的做法：预检用单独的 tag（_pre），权重跑完移到 pre800/，不与正式运行同名。
# 预检通过后不自动开跑，由人看过输出再手动启动 run_B800.py。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12
mkdir -p pre800
echo "预检开始 $(date +%H:%M:%S)"
$PY main.py --use-graph --graph-mode gat --tag-suffix _gat_pre --epochs 1 --no-early-stop --universe csi800 --out-dir pre800 --seeds 0 > pre800/real.log 2>&1 &
$PY main.py --use-graph --graph-mode gat --shuffle-seed 42 --tag-suffix _gat_rand_pre --epochs 1 --no-early-stop --universe csi800 --out-dir pre800 --seeds 0 > pre800/rand.log 2>&1 &
wait
echo "预检结束 $(date +%H:%M:%S)"
mv model/csi800_opensource_graph_gat_pre_0.pkl model/csi800_opensource_graph_gat_rand_pre_0.pkl pre800/ 2>/dev/null
echo "model/ 中 CSI800 图模型权重（正式运行前应为 0 个）：$(ls model | grep -c 'csi800_opensource_graph')"
echo "== 真实图日志关键行"; grep -E "IndustryGraph|=== run|Epoch 0|Error|Traceback" pre800/real.log | cut -c1-160
echo "== 随机图日志关键行"; grep -E "IndustryGraph|=== run|Epoch 0|Error|Traceback" pre800/rand.log | cut -c1-160
echo "== 基线 CSI800 seed 0 第 0 轮（统一协议）"; grep -m1 "Epoch 0" results_csi800/base_0.log | cut -c1-160
echo "== 结果文件"; for f in pre800/*.csv; do echo "-- $f"; cat "$f"; done
