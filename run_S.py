"""S：换打乱种子重新训练随机图对照（打乱种子 1、2），两个股票池，统一协议，各 16 个种子（0–15）。
与 run_B800.py 相同，只换打乱种子（原随机图对照用 42）。与 results_B / results_B800 的真实图按种子配对。
用法：python run_S.py csi300（或 csi800）。结果 results_S300/ 或 results_S800/{tag}_{seed}.csv；幂等。"""
import os, subprocess, time
from collections import deque

import sys
PY = sys.executable
import sys
U = sys.argv[1]; assert U in ('csi300', 'csi800')
OUT, W = 'results_S' + U[3:], (8 if U == 'csi300' else 5)   # 并行度沿用 run_B.py（8）与 run_B800.py（5）
COMMON = ['--epochs', '25', '--no-early-stop', '--universe', U, '--out-dir', OUT]
CFGS = [('graph_gat_rand%d' % k, ['--use-graph', '--graph-mode', 'gat', '--shuffle-seed', str(k), '--tag-suffix', '_gat_rand%d' % k]) for k in (1, 2)]
os.makedirs(OUT, exist_ok=True)

todo = deque((tag, s, [PY, 'main.py'] + extra + COMMON + ['--seeds', str(s)])
             for s in range(16) for tag, extra in CFGS
             if not os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s))))
NT = str(max(1, 25 // W))   # 容器 CPU 配额 25 核，按并行度均分线程
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
total = len(todo)
print(U + '：配置 %s，待跑 %d，并行 %d，每进程 %s 线程' % ([c[0] for c in CFGS], total, W, NT), flush=True)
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
print(U + ' 全部完成，用时 %.1f 小时' % ((time.time() - t0) / 3600), flush=True)
