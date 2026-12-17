cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TORCH_NUM_THREADS=3 PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"
mkdir -p results_Bpre
$PY main.py --use-graph --graph-mode gat --shuffle-seed 42 --tag-suffix _gat_rand_pre --epochs 1 --no-early-stop --universe csi300 --out-dir results_Bpre --seeds 0 > results_Bpre/gat_rand.log 2>&1
grep -E "IndustryGraph|run tag|^Epoch 0," results_Bpre/gat_rand.log | cut -c1-150
L_RAND=$(grep -m1 '^Epoch 0,' results_Bpre/gat_rand.log | sed 's/.*train_loss \([0-9.]*\).*/\1/')
L_REAL=$(grep -m1 '^Epoch 0,' results_Bpre/gat.log | sed 's/.*train_loss \([0-9.]*\).*/\1/')
echo "第 0 轮损失：随机图 $L_RAND | 真实图 $L_REAL"
mv model/*_gat_rand_pre_0.pkl results_Bpre/ 2>/dev/null; echo "model/ 剩 $(ls model | wc -l) 个"
if grep -q 'shuffle=42' results_Bpre/gat_rand.log && [ -n "$L_RAND" ] && [ "$L_RAND" != "$L_REAL" ]; then
  echo "=== 预检通过，启动随机图对照 ==="
  nohup $PY run_B.py --with-rand > b2.log 2>&1 < /dev/null &
  sleep 30; date +%H:%M:%S; cat b2.log
  $PY health.py 2>&1 | grep -E 'GPU 功耗|CPU|并行|通过|异常'
else
  echo "**预检未通过，不启动**"
fi
