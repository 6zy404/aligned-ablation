#!/bin/bash
# D：逐日 IC。14 个（股票池×配置）任务，7 路并行，每进程 3 线程（7×3=21 ≤ 25 核配额）
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 TORCH_NUM_THREADS=3 PYTHONUNBUFFERED=1
PY="${PYTHON:-python}"
mkdir -p daily_ic
echo "D 开始 $(date +%H:%M:%S)"
for U in csi300 csi800; do for T in gru158 gru221 lstm158 lstm221 transformer158 transformer221 base; do echo "$U $T"; done; done \
 | xargs -P 7 -n 2 sh -c "$PY daily_ic.py --universe \$0 --tag \$1 > daily_ic/\$0_\$1.log 2>&1; echo \"[完成] \$0 \$1 返回码 \$? \$(date +%H:%M:%S)\""
echo "D 全部结束 $(date +%H:%M:%S)"
