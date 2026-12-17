"""
夜间实验队列。幂等 —— 只跑缺的,断了重跑一次即可接上。

优先级顺序:
  1. 补齐 base / graph_gat 到 16 个种子   -> 让主结论达到 80% 检验功效
  2. 随机图 x GAT,种子 0-9                -> 排除"提升只是因为多了个 GAT 模块"

单次失败不中止(避免单个任务中断批处理),
但连续失败 3 次就停 —— 那通常意味着环境出了问题,继续跑没有意义。
"""
import csv, os, subprocess, sys, time, datetime

PY = sys.executable
CSV = 'experiments.csv'

PLAN = [
    ('base',          range(16), []),
    ('graph_gat',     range(16), ['--use-graph', '--graph-mode', 'gat', '--tag-suffix', '_gat']),
    ('graph_gat_rand', range(10), ['--use-graph', '--graph-mode', 'gat',
                                   '--shuffle-seed', '42', '--tag-suffix', '_gat_rand']),
]

def completed():
    d = set()
    if os.path.exists(CSV):
        for r in csv.DictReader(open(CSV, encoding='utf-8')):
            if r.get('n_epoch') == '40':
                d.add((r['tag'], int(r['seed'])))
    return d

done = completed()
# 按种子交替 base / graph_gat,而不是先跑完一整臂再跑另一臂 ——
# 中途断掉时留下的才是能直接用于配对比较的成对数据。
todo = []
_arms = {t: f for t, _, f in PLAN}
for s in range(16):
    for t in ('base', 'graph_gat'):
        if (t, s) not in done:
            todo.append((t, s, _arms[t]))
for s in range(10):
    if ('graph_gat_rand', s) not in done:
        todo.append(('graph_gat_rand', s, _arms['graph_gat_rand']))
print('夜间队列: 共 %d 次训练待跑,约 %.1f 小时' % (len(todo), len(todo) * 1106 / 3600))
for t, seeds, _ in PLAN:
    miss = sum(1 for s in seeds if (t, s) not in done)
    print('  %-15s 缺 %2d / %d' % (t, miss, len(list(seeds))))
print(flush=True)

env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1')
fails = 0
for i, (t, s, flags) in enumerate(todo, 1):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    print('\n' + '#' * 64)
    print('# [%d/%d] %s  seed %d   (%s)' % (i, len(todo), t, s, ts))
    print('#' * 64, flush=True)
    t0 = time.time()
    rc = subprocess.call([PY, 'main.py', '--seeds', str(s)] + flags, env=env)
    if rc == 0:
        fails = 0
        print('# 完成,用时 %.0f 秒' % (time.time() - t0), flush=True)
    else:
        fails += 1
        print('# [!] 返回码 %d,已连续失败 %d 次' % (rc, fails), flush=True)
        if fails >= 3:
            print('# 连续失败 3 次,停止。已完成的都已落盘。'); sys.exit(1)
print('\n夜间队列全部完成。')
