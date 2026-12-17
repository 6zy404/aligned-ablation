cd "$(dirname "$0")/.." || exit 1
sed -i 's/\r$//' run_B.py; echo "服务器 $(md5sum run_B.py)"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 TORCH_NUM_THREADS=3 PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"; mkdir -p results_Bpre
C="--epochs 1 --no-early-stop --universe csi300 --out-dir results_Bpre --seeds 0"
$PY main.py --use-graph --graph-mode gat --tag-suffix _gat_pre $C > results_Bpre/gat.log 2>&1 &
$PY main.py --swa 10 --tag-suffix _swa_pre $C > results_Bpre/swa.log 2>&1 &
wait
for f in gat swa; do echo "--- $f"; grep -E "run tag|^Epoch 0,|SWA|lam|RIC" results_Bpre/$f.log | cut -c1-160; done
echo "--- 基线 seed 0 第 0 轮"; grep -m1 '^Epoch 0,' results_csi300/base_0.log
echo "--- 预检结果文件"; for f in results_Bpre/*.csv; do python3 -c "import csv,sys;r=next(csv.DictReader(open('$f')));print('$f', r['tag'], r['graph_mode'], r['swa_epochs'], r['lam'][:8], r['weight_file'])"; done
mv model/*_pre_0.pkl results_Bpre/ 2>/dev/null; echo "model/ 剩 $(ls model | wc -l) 个"
