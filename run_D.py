"""D：行业内去均值输入（--industry-demean），审稿意见 3.6。架构与原版 MASTER 相同、随机数消耗相同，
同种子天然配对，不需要 --shared-init。统一协议，16 个种子，两个股票池。
用法：python run_D.py [csi300|csi800]（默认 csi300）。结果 results_D300|D800/base_dm_{seed}.csv；幂等。
与 results_csi300/base_*、results_SI300/graph_gat_si_*、results_X300/base_ind_si_* 按种子配对。"""
import os, subprocess, sys, time
from collections import deque
PY = sys.executable
U = sys.argv[1] if len(sys.argv) > 1 else 'csi300'
assert U in ('csi300', 'csi800')
OUT, W = 'results_D' + U[3:], (8 if U == 'csi300' else 6)
CFGS = [('base_dm', ['--industry-demean', '--tag-suffix', '_dm'])]
os.makedirs(OUT, exist_ok=True)
todo = deque((tag, s, [PY, 'main.py'] + extra + ['--epochs', '25', '--no-early-stop', '--universe', U, '--out-dir', OUT, '--seeds', str(s)])
             for s in range(16) for tag, extra in CFGS
             if not os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s))))
NT = str(max(1, 25 // W))
env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
total = len(todo)
print(U + ' D：配置 %s，待跑 %d，并行 %d，每进程 %s 线程' % ([c[0] for c in CFGS], total, W, NT), flush=True)
running, t0, done = [], time.time(), 0
while todo or running:
    while todo and len(running) < W:
        tag, s, cmd = todo.popleft()
        log = open(os.path.join(OUT, '%s_%d.log' % (tag, s)), 'w')
        running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), tag, s, log, time.time()))
        print('[启动] %-10s seed %-2d（在跑 %d）' % (tag, s, len(running)), flush=True)
    time.sleep(5)
    for it in running[:]:
        p, tag, s, log, st = it
        if p.poll() is not None:
            running.remove(it); log.close(); done += 1
            ok = os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s)))
            el = time.time() - t0
            print('[%s] %-10s seed %-2d  %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', tag, s,
                  time.time() - st, done, total, el / done * (total - done) / 3600), flush=True)
print(U + ' D 全部完成，用时 %.1f 小时' % ((time.time() - t0) / 3600), flush=True)
