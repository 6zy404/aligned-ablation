#!/bin/bash
# E 实验（纯容量模块）预检：真实入口 main.py，各 1 轮，seed 0，CSI300，对照/共享初始化两种。核对：
#  1) 日志含 extra_ffn=True 与 shared_init 状态、shared_init 的拷贝提示；
#  2) 共享初始化那组的第 0 轮损失应贴近原版 MASTER（results_csi800/base_0.log），不共享那组应明显不同；
#  3) 结果文件 universe/n_epoch 正确。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p preE800
echo "预检开始 $(date +%H:%M:%S)"
$PY main.py --extra-ffn --shared-init --tag-suffix _ffn_si_pre --epochs 1 --no-early-stop --universe csi800 --out-dir preE800 --seeds 0 > preE800/si.log 2>&1 &
$PY main.py --extra-ffn              --tag-suffix _ffn_pre    --epochs 1 --no-early-stop --universe csi800 --out-dir preE800 --seeds 0 > preE800/plain.log 2>&1 &
wait
echo "预检结束 $(date +%H:%M:%S)"
mv model/*_ffn*_pre_0.pkl preE800/ 2>/dev/null
echo "model/ 中 _ffn 权重（正式运行前应为 0 个）：$(ls model | grep -c '_ffn')"
echo "== 对照：原版 MASTER seed 0 第 0 轮"; grep -m1 "Epoch 0" results_csi800/base_0.log | cut -c1-60
for f in si plain; do echo "-- $f"; grep -E "=== run|shared_init:|Epoch 0|Error|Traceback" preE800/$f.log | cut -c1-150; done
for f in preE800/*.csv; do echo "   $f: $(tail -1 $f | cut -d, -f2-4,8,11)"; done
