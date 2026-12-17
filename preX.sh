#!/bin/bash
# X 实验预检：真实入口 main.py，各 1 轮，seed 0，CSI300，两组新对照（均对齐）。核对：
#  1) 日志含 industry_embed=True / shuffle_mode=fixed 与 shared_init 拷贝提示；
#  2) 对齐组的第 0 轮损失应贴近原版 MASTER（results_csi300/base_0.log）；
#  3) 结果文件 universe/n_epoch 正确；model/ 里不留预检权重。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p preX
echo "预检开始 $(date +%H:%M:%S)"
$PY main.py --industry-embed --shared-init --tag-suffix _ind_si_pre --epochs 1 --no-early-stop --universe csi300 --out-dir preX --seeds 0 > preX/ind.log 2>&1 &
$PY main.py --use-graph --graph-mode gat --shared-init --shuffle-seed 42 --shuffle-mode fixed --tag-suffix _gat_fixed_si_pre --epochs 1 --no-early-stop --universe csi300 --out-dir preX --seeds 0 > preX/fixed.log 2>&1 &
wait
echo "预检结束 $(date +%H:%M:%S)"
mv model/*_pre_0.pkl preX/ 2>/dev/null
echo "model/ 中 _pre 权重（正式运行前应为 0 个）：$(ls model | grep -c '_pre')"
echo "== 对照：原版 MASTER seed 0 第 0 轮"; grep -m1 "Epoch 0" results_csi300/base_0.log | cut -c1-60
for f in ind fixed; do echo "-- $f"; grep -E "=== run|IndustryGraph|shared_init:|Epoch 0|Error|Traceback" preX/$f.log | cut -c1-170; done
for f in preX/*.csv; do echo "   $f: $(tail -1 $f | cut -d, -f2-4,8,11)"; done
