"""B：在统一协议（lr=1e-5，固定 25 轮，不早停）下重跑 GAT 与 SWA 两个假信号案例。
配置与旧案例一致，仅训练协议不同：
  graph_gat : MASTER + 申万一级行业图，graph_mode=gat（gate 初值 0.1），不做行归一、无自环，λ 可学
  base_swa  : MASTER + 最后 10 轮权重平均（同一次运行内先评最终权重、再评 SWA）
各 16 个种子（0–15），与 results_csi300/base_* 按种子配对。结果 results_B/{tag}_{seed}.csv；幂等。
随机图对照（graph_gat_rand）视 GAT 结果再决定是否补跑：python run_B.py --with-rand"""
import os, subprocess, sys, time
from collections import deque

PY = sys.executable
OUT, W = 'results_B', 8
COMMON = ['--epochs', '25', '--no-early-stop', '--universe', 'csi300', '--out-dir', OUT]
CFGS = [('graph_gat', ['--use-graph', '--graph-mode', 'gat', '--tag-suffix', '_gat']),
        ('base_swa', ['--swa', '10', '--tag-suffix', '_swa'])]
if '--with-rand' in sys.argv:
    CFGS.append(('graph_gat_rand', ['--use-graph', '--graph-mode', 'gat', '--shuffle-seed', '42', '--tag-suffix', '_gat_rand']))
os.makedirs(OUT, exist_ok=True)

todo = deque((tag, s, [PY, 'main.py'] + extra + COMMON + ['--seeds', str(s)])
             for tag, extra in CFGS for s in range(16)
             if not os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s))))
NT = str(max(1, 25 // W))   # 容器 CPU 配额 25 核，按并行度均分线程
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
total = len(todo)
print('B：配置 %s，待跑 %d，并行 %d，每进程 %s 线程' % ([c[0] for c in CFGS], total, W, NT), flush=True)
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
print('B 全部完成，用时 %.1f 小时' % ((time.time() - t0) / 3600), flush=True)
