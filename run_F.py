"""F：拆分「初始化」与「数据顺序」两种随机性。gru158 / CSI300 / 统一协议（lr=1e-5，固定 25 轮）。
组 I：顺序种子固定 0，初始化种子 0..7；组 O：初始化种子固定 0，顺序种子 0..7。
(0,0) 两组共用，共 15 次；它必须与 results_csi300/gru158_0 逐位相同（RankIC 0.06286746）。
结果文件 results_F/gru158_Fo{顺序}_{初始化}.csv；幂等，已存在的跳过。"""
import os, subprocess, time
from collections import deque

import sys
PY = sys.executable
OUT, W = 'results_F', 8
os.makedirs(OUT, exist_ok=True)


def cmd(init, order):
    return [PY, 'run_arch.py', '--arch', 'gru', '--d-feat', '158', '--lr', '1e-5', '--epochs', '25',
            '--no-early-stop', '--universe', 'csi300', '--out-dir', OUT,
            '--tag-suffix', '_Fo%d' % order, '--order-seed', str(order), '--seeds', str(init)]


jobs = [(i, 0) for i in range(8)] + [(0, o) for o in range(1, 8)]
todo = deque((i, o) for i, o in jobs if not os.path.exists('%s/gru158_Fo%d_%d.csv' % (OUT, o, i)))
NT = str(max(1, 25 // W))   # 容器 CPU 配额 25 核，按并行度均分线程，防止超订
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
print('F：共 %d 次，待跑 %d，并行 %d，每进程 %s 线程' % (len(jobs), len(todo), W, NT), flush=True)
running, t0, done, total = [], time.time(), 0, len(todo)
while todo or running:
    while todo and len(running) < W:
        i, o = todo.popleft()
        log = open('%s/gru158_Fo%d_%d.log' % (OUT, o, i), 'w')
        p = subprocess.Popen(cmd(i, o), stdout=log, stderr=subprocess.STDOUT, env=env)
        running.append((p, i, o, log, time.time()))
        print('[启动] init %d order %d（在跑 %d）' % (i, o, len(running)), flush=True)
    time.sleep(5)
    for it in running[:]:
        p, i, o, log, st = it
        if p.poll() is not None:
            running.remove(it); log.close(); done += 1
            ok = os.path.exists('%s/gru158_Fo%d_%d.csv' % (OUT, o, i))
            print('[%s] init %d order %d  %.0f 秒 | %d/%d' % ('完成' if ok else '失败', i, o, time.time() - st, done, total), flush=True)
print('F 全部完成，用时 %.1f 分钟' % ((time.time() - t0) / 60), flush=True)
