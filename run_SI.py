"""SI：共享初始化（--shared-init）的真实图 GAT 与随机图 GAT（打乱种子 42），两个股票池，统一协议，各 16 个种子（0–15）。
与 results_csi300 / results_csi800 的原版 MASTER（base_*）按种子配对：主干初值、全局随机数流、数据顺序都相同（test_shared_init.py 已验证）。
两个股票池放进同一个队列，较慢的 CSI800 排在前面，避免收尾时 GPU 空转。结果 results_SI300/、results_SI800/{tag}_{seed}.csv；幂等。"""
import os, subprocess, time
from collections import deque

import sys
PY = sys.executable
W = 6
CFGS = [('graph_gat_si', ['--use-graph', '--graph-mode', 'gat', '--shared-init', '--tag-suffix', '_gat_si']),
        ('graph_gat_rand_si', ['--use-graph', '--graph-mode', 'gat', '--shared-init', '--shuffle-seed', '42', '--tag-suffix', '_gat_rand_si'])]
todo = deque()
for U in ('csi800', 'csi300'):
    out = 'results_SI' + U[3:]; os.makedirs(out, exist_ok=True)
    for s in range(16):
        for tag, extra in CFGS:
            if not os.path.exists(os.path.join(out, '%s_%d.csv' % (tag, s))):
                todo.append((U, out, tag, s, [PY, 'main.py'] + extra + ['--epochs', '25', '--no-early-stop', '--universe', U, '--out-dir', out, '--seeds', str(s)]))
NT = str(max(1, 25 // W))   # 容器 CPU 配额 25 核，按并行度均分线程
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
total = len(todo)
print('SI：配置 %s，待跑 %d，并行 %d，每进程 %s 线程' % ([c[0] for c in CFGS], total, W, NT), flush=True)
running, t0, done = [], time.time(), 0
while todo or running:
    while todo and len(running) < W:
        U, out, tag, s, cmd = todo.popleft()
        log = open(os.path.join(out, '%s_%d.log' % (tag, s)), 'w')
        running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), U, out, tag, s, log, time.time()))
        print('[启动] %s %-18s seed %-2d（在跑 %d）' % (U, tag, s, len(running)), flush=True)
    time.sleep(5)
    for it in running[:]:
        p, U, out, tag, s, log, st = it
        if p.poll() is not None:
            running.remove(it); log.close(); done += 1
            ok = os.path.exists(os.path.join(out, '%s_%d.csv' % (tag, s)))
            el = time.time() - t0
            print('[%s] %s %-18s seed %-2d  %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', U, tag, s,
                  time.time() - st, done, total, el / done * (total - done) / 3600), flush=True)
print('SI 全部完成，用时 %.1f 小时' % ((time.time() - t0) / 3600), flush=True)
