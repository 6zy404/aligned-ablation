"""
方差谱并行调度器（服务器用）。

统一协议：lr=1e-5、固定 25 轮不早停。唯一变量是网络结构与输入维度。
每次训练写自己的结果文件到 results/，不竞争同一个 CSV；
幂等 —— 已有结果文件的任务自动跳过，断了重跑即可接上。

用法：
  python run_pool.py --universe csi300 --workers 6
  python run_pool.py --universe csi800 --workers 5 --dry-run
"""
import argparse, os, subprocess, sys, time, datetime
from collections import deque

ap = argparse.ArgumentParser()
ap.add_argument('--universe', default='csi300')
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--seeds', type=int, default=16)
ap.add_argument('--epochs', type=int, default=25)
ap.add_argument('--lr', default='1e-5')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()

PY = sys.executable
OUT = 'results_%s' % a.universe
os.makedirs(OUT, exist_ok=True)

# 7 个配置：3 架构 x 2 输入维 + MASTER
CFGS = []
for arch in ('gru', 'lstm', 'transformer'):
    for d in (158, 221):
        CFGS.append(('%s%d' % (arch, d),
                     [PY, 'run_arch.py', '--arch', arch, '--d-feat', str(d),
                      '--lr', a.lr, '--epochs', str(a.epochs), '--no-early-stop',
                      '--universe', a.universe, '--out-dir', OUT]))
# MASTER。必须显式传 --universe：否则 main.py 会用文件顶部写死的 csi300，
# 跑 csi800 时其余六个配置读 csi800 而 MASTER 读 csi300，两个数据集混进同一张表且不报错。
CFGS.append(('base', [PY, 'main.py', '--epochs', str(a.epochs), '--no-early-stop',
                      '--universe', a.universe, '--out-dir', OUT]))

todo = deque()
for tag, cmd in CFGS:
    for s in range(a.seeds):
        if not os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, s))):
            todo.append((tag, s, cmd + ['--seeds', str(s)]))

done_n = len(CFGS) * a.seeds - len(todo)
print('%s 方差谱：共 %d 次，已完成 %d，待跑 %d，并行 %d 路'
      % (a.universe, len(CFGS) * a.seeds, done_n, len(todo), a.workers), flush=True)
for tag, _ in CFGS:
    n = sum(1 for t, _, _ in todo if t == tag)
    print('  %-16s 缺 %2d / %d' % (tag, n, a.seeds))
if a.dry_run or not todo:
    sys.exit(0)

# 容器 nproc 报的是宿主机核数(208)，torch 会据此开上百个线程；
# 多进程并行时会造成严重的线程超订(实测 6 进程 1416 线程抢 25 核，每轮慢 70 倍)。
# 按配额均分：每进程线程数 = 容器核数 / 并行度。
def _quota():
    try:
        q, pd_ = open('/sys/fs/cgroup/cpu.max').read().split()
        return max(1, int(int(q) / int(pd_)))
    except Exception:
        return os.cpu_count() or 8
NT = max(1, _quota() // a.workers)
print('容器 CPU 配额 %d 核，每进程限 %d 线程' % (_quota(), NT), flush=True)
env = dict(os.environ, PYTHONUNBUFFERED='1',
           OMP_NUM_THREADS=str(NT), MKL_NUM_THREADS=str(NT),
           OPENBLAS_NUM_THREADS=str(NT), NUMEXPR_NUM_THREADS=str(NT),
           TORCH_NUM_THREADS=str(NT))
running, t0, total = [], time.time(), len(todo)
finished = 0
while todo or running:
    while todo and len(running) < a.workers:
        tag, seed, cmd = todo.popleft()
        log = open(os.path.join(OUT, '%s_%d.log' % (tag, seed)), 'w')
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        running.append((p, tag, seed, log, time.time()))
        print('[启动] %-16s seed %-2d  (在跑 %d)' % (tag, seed, len(running)), flush=True)
    time.sleep(5)
    for item in running[:]:
        p, tag, seed, log, st = item
        if p.poll() is not None:
            running.remove(item); log.close(); finished += 1
            ok = os.path.exists(os.path.join(OUT, '%s_%d.csv' % (tag, seed)))
            el = time.time() - t0
            eta = el / finished * (total - finished) if finished else 0
            print('[%s] %-16s seed %-2d  %.0f 秒 | 进度 %d/%d | 预计还需 %.1f 小时'
                  % ('完成' if ok else '失败', tag, seed, time.time() - st,
                     finished, total, eta / 3600), flush=True)
print('\n%s 全部完成，用时 %.1f 小时' % (a.universe, (time.time() - t0) / 3600))
