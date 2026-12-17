#!/bin/bash
# 2026-10-13 服务器上的补实验调度（复现检验已全部通过：results_SPLIT300/_check/PASS、results_BB300/_check/PASS.json、results_BB800/_check/PASS.json）
# 第 4 条：拆分对齐两步，graph_gat_init_si / graph_gat_stream_si，seeds 0-15，8 路
# 第 5 条：换主干，先两个股票池的 preflight（门控 0 的逐位检验），再 csi300、csi800 依次正式运行，8 路
cd "$(dirname "$0")" || exit 1
unset MASTER_TEST_START
PY="${PYTHON:-python}"
nohup setsid $PY run_split.py --workers 8 --seeds 0-15 > split.log 2>&1 < /dev/null &
nohup setsid bash -c "$PY run_backbone.py preflight --universe csi300 > bb_pre300.log 2>&1 && $PY run_backbone.py preflight --universe csi800 > bb_pre800.log 2>&1 && $PY run_backbone.py run --universe csi300 --workers 8 > bb300.log 2>&1 && $PY run_backbone.py run --universe csi800 --workers 8 > bb800.log 2>&1; echo \"bb chain exit \$?\" > bb_chain.done" > /dev/null 2>&1 < /dev/null &
sleep 3
ps aux | grep -c "[r]un_split.py\|[r]un_backbone.py"
