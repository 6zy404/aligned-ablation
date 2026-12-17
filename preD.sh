#!/bin/bash
# D 实验预检：真实入口 main.py，1 轮，seed 0，CSI300，行业内去均值。核对：
#  1) 日志含 industry_demean=True；2) 第 0 轮损失与原版不同（输入变了）但同一量级；3) 结果文件 universe/n_epoch 正确。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p preD
echo "预检开始 $(date +%H:%M:%S)"
$PY main.py --industry-demean --tag-suffix _dm_pre --epochs 1 --no-early-stop --universe csi300 --out-dir preD --seeds 0 > preD/dm.log 2>&1
echo "预检结束 $(date +%H:%M:%S)"
mv model/*_dm_pre_0.pkl preD/ 2>/dev/null
echo "model/ 中 _pre 权重（正式运行前应为 0 个）：$(ls model | grep -c '_pre')"
echo "== 对照：原版 MASTER seed 0 第 0 轮"; grep -m1 "Epoch 0" results_csi300/base_0.log | cut -c1-60
grep -E "=== run|IndustryGraph|Epoch 0|Error|Traceback" preD/dm.log | cut -c1-170
for f in preD/*.csv; do echo "   $f: $(tail -1 $f | cut -d, -f2-4,8,11)"; done
