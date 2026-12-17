#!/bin/bash
# 2026-10-10：在 611 天镜像 w611/ 里原样运行不需要改代码的分析脚本（清单见对话中的脚本盘点）。
# 输出全部落在 w611/，不碰 MASTER/ 下 619 天的旧输出。先 python build_w611.py。
set -e
cd "$(dirname "$0")/w611"
P=python
export PYTHONIOENCODING=utf-8
rm -f analyze_S_output.txt analyze_SI_output.txt analyze_E_output.txt analyze_X_output.txt analyze_DM_output.txt
for U in csi300 csi800; do
  $P -W ignore ../analyze_universe.py backup_server/results_$U $U > analyze_universe_$U.txt
done
$P -W ignore ../analyze_B.py > analyze_B_output.txt
$P -W ignore ../analyze_B800.py > analyze_B800_output.txt
for U in csi300 csi800; do
  $P -W ignore ../analyze_S.py $U > /dev/null
  $P -W ignore ../analyze_SI.py $U > /dev/null
  $P -W ignore ../analyze_E.py $U > /dev/null
  $P -W ignore ../analyze_X.py $U > /dev/null
  $P -W ignore ../analyze_DM.py $U > /dev/null
done
$P -W ignore ../analyze_D.py > analyze_D_output.txt
$P -W ignore ../analyze_F.py > analyze_F_output.txt
$P -W ignore ../sd_ci.py > sd_ci_output.txt
echo run_w611 完成
