"""方差谱队列:3 架构 x 2 输入维 x 16 种子。幂等 —— 只跑缺的,断了重跑即可接上。"""
import csv, os, subprocess, sys, time, datetime

PY = sys.executable
CSV = 'experiments.csv'
ARCHS = ['gru', 'lstm', 'transformer']
DFEATS = [158, 221]
SEEDS = range(16)
LR = '1e-3'

done = set()
if os.path.exists(CSV):
    for r in csv.DictReader(open(CSV, encoding='utf-8')):
        if r.get('n_epoch') == '40':
            done.add((r['tag'], int(r['seed'])))

todo = [(a, d, s) for s in SEEDS for a in ARCHS for d in DFEATS
        if ('%s%d' % (a, d), s) not in done]
print('方差谱队列: %d 次训练待跑' % len(todo))
for a in ARCHS:
    for d in DFEATS:
        n = sum(1 for x in todo if x[0] == a and x[1] == d)
        print('  %-12s d_feat=%-4d 缺 %2d / 16' % (a, d, n))
print(flush=True)

env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1')
fails = 0
for i, (arch, dfeat, seed) in enumerate(todo, 1):
    print('\n' + '#' * 62)
    print('# [%d/%d] %s d_feat=%d seed=%d  (%s)'
          % (i, len(todo), arch, dfeat, seed, datetime.datetime.now().strftime('%H:%M:%S')))
    print('#' * 62, flush=True)
    rc = subprocess.call([PY, 'run_arch.py', '--arch', arch, '--d-feat', str(dfeat),
                          '--seeds', str(seed), '--lr', LR], env=env)
    if rc == 0:
        fails = 0
    else:
        fails += 1
        print('# [!] 返回码 %d,连续失败 %d 次' % (rc, fails), flush=True)
        if fails >= 3:
            print('# 连续失败 3 次,停止。已完成的都已落盘。'); sys.exit(1)
print('\n方差谱队列全部完成。')
