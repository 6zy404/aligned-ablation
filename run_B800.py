"""B800：CSI800 上的真实行业图 vs 随机图（GAT），统一协议（lr=1e-5，固定 25 轮，不早停），各 16 个种子（0–15）。
与 CSI300 的 run_B.py 完全相同，只换股票池（main.py 按股票池自动取 beta=2）；不跑 SWA。
与 results_csi800/base_* 按种子配对。结果 results_B800/{tag}_{seed}.csv；幂等（已有结果的跳过）。
同一种子的真实图与随机图相邻排队，中途停下也能得到完整的配对。"""
import os, subprocess, time
from collections import deque

import sys
PY = sys.executable
OUT, W = 'results_B800', 5
COMMON = ['--epochs', '25', '--no-early-stop', '--universe', 'csi800', '--out-dir', OUT]
CFGS = [('graph_gat', ['--use-graph', '--graph-mode', 'gat', '--tag-suffix', '_gat']),
        ('graph_gat_rand', ['--use-graph', '--graph-mode', 'gat', '--shuffle-seed', '42', '--tag-suffix', '_gat_rand'])]
os.makedirs(OUT, exist_ok=True)

todo = deque((tag, s, [PY, 'main.py'] + extra + COMMON + ['--seeds', str(s)])
             for s in range(16) for tag, extra in CFGS
             if not os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s))))
NT = str(max(1, 25 // W))   # 容器 CPU 配额 25 核，按并行度均分线程
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
total = len(todo)
print('B800：配置 %s，待跑 %d，并行 %d，每进程 %s 线程' % ([c[0] for c in CFGS], total, W, NT), flush=True)
running, t0, done = [], time.time(), 0
while todo or running:
    while todo and len(running) < W:
        tag, s, cmd = todo.popleft()
        log = open(os.path.join(OUT, '%s_%d.log' % (tag, s)), 'w')
        running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), tag, s, log, time.time()))
        print('[启动] %-15s seed %-2d（在跑 %d）' % (tag, s, len(running)), flush=True)
    time.sleep(5)
    for it in running[:]:
        p, tag, s, log, st = it
        if p.poll() is not None:
            running.remove(it); log.close(); done += 1
            ok = os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s)))
            el = time.time() - t0
            print('[%s] %-15s seed %-2d  %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', tag, s,
                  time.time() - st, done, total, el / done * (total - done) / 3600), flush=True)
print('B800 全部完成，用时 %.1f 小时' % ((time.time() - t0) / 3600), flush=True)
