#!/bin/bash
# SI 实验（共享初始化）端到端预检：真实入口 main.py，各 1 轮，seed 0，两个股票池 × {真实图, 随机图 42}，都加 --shared-init。核对：
#  1) 日志含 shared_init=True 与「shared_init: 从同种子原版 MASTER 拷入 30 个参数张量，图分支独有 4 个」；
#  2) 第 0 轮训练损失与原版 MASTER（results_csi*/base_0.log）接近但不相同，且与不共享的图模型（results_B*/graph_gat_0.log）不同；
#  3) 结果文件 universe、shuffle_seed 列正确。
# 预检用单独 tag（_pre），权重移到 preSI/；通过后由人看过输出再手动启动 run_SI.py。
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
mkdir -p preSI/csi300 preSI/csi800
echo "预检开始 $(date +%H:%M:%S)"
for U in csi300 csi800; do
  $PY main.py --use-graph --graph-mode gat --shared-init --tag-suffix _gat_si_pre --epochs 1 --no-early-stop --universe $U --out-dir preSI/$U --seeds 0 > preSI/${U}_real.log 2>&1 &
  $PY main.py --use-graph --graph-mode gat --shared-init --shuffle-seed 42 --tag-suffix _gat_rand_si_pre --epochs 1 --no-early-stop --universe $U --out-dir preSI/$U --seeds 0 > preSI/${U}_rand.log 2>&1 &
done
wait
echo "预检结束 $(date +%H:%M:%S)"
mv model/*_si_pre_0.pkl preSI/ 2>/dev/null
echo "model/ 中 _si 权重（正式运行前应为 0 个）：$(ls model | grep -c '_si_')"
for U in csi300 csi800; do
  RB=results_B; [ $U = csi800 ] && RB=results_B800
  echo "== $U 对照：原版 MASTER / 不共享真实图 / 不共享随机图 第 0 轮"
  grep -m1 "Epoch 0" results_$U/base_0.log | cut -c1-60; grep -m1 "Epoch 0" $RB/graph_gat_0.log | cut -c1-60; grep -m1 "Epoch 0" $RB/graph_gat_rand_0.log | cut -c1-60
  for K in real rand; do echo "-- $U 共享初始化 $K"; grep -E "IndustryGraph.*shared|shared_init:|=== run|Epoch 0|Error|Traceback" preSI/${U}_$K.log | cut -c1-170; done
  for f in preSI/$U/*.csv; do echo "   $f: $(tail -1 $f | cut -d, -f2-4,8,14,18)"; done
done
