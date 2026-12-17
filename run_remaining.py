"""
续跑脚本:自己从 experiments.csv 算出还缺哪些实验,只跑缺的。

幂等 —— 跑几次都不会重复或漏掉,所以中断之后直接再运行一次即可。
按 seed 交替执行 base / GAT,中途断掉留下的也是成对数据。

用法:
  python run_remaining.py            跑完所有缺的
  python run_remaining.py --dry-run  只看还缺什么,不跑
  python run_remaining.py --max 4    只跑 4 次就停(适合只有一两小时的空档)
"""
import argparse, csv, os, subprocess, sys, time

SEEDS = range(16)
ARMS = [('base', []), ('graph_gat', ['--use-graph', '--graph-mode', 'gat', '--tag-suffix', '_gat'])]
CSV = 'experiments.csv'
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--max', type=int, default=None)
a = ap.parse_args()

done = set()
if os.path.exists(CSV):
    for r in csv.DictReader(open(CSV, encoding='utf-8')):
        if r.get('n_epoch') == '40':
            done.add((r['tag'], int(r['seed'])))

todo = [(t, s, flags) for s in SEEDS for t, flags in ARMS if (t, s) not in done]
pairs = sum(1 for s in SEEDS if ('base', s) in done and ('graph_gat', s) in done)

print('已完成 %d / %d 次训练,完整配对 %d / %d 对' % (len(SEEDS) * 2 - len(todo), len(SEEDS) * 2, pairs, len(SEEDS)))
if not todo:
    print('全部跑完,没有缺的。'); sys.exit(0)
print('还缺 %d 次,约 %.1f 小时:' % (len(todo), len(todo) * 1106 / 3600))
for t, s, _ in todo[:8]:
    print('  seed %-3d %s' % (s, '基线' if t == 'base' else 'GAT'))
if len(todo) > 8: print('  ... 还有 %d 次' % (len(todo) - 8))
if a.dry_run: sys.exit(0)

if a.max: todo = todo[:a.max]
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1')
for i, (t, s, flags) in enumerate(todo, 1):
    print('\n' + '#' * 60)
    print('# [%d/%d] seed %d  %s' % (i, len(todo), s, '基线' if t == 'base' else 'GAT'))
    print('#' * 60, flush=True)
    rc = subprocess.call([PY, 'main.py', '--seeds', str(s)] + flags, env=env)
    if rc != 0:
        print('\n[!] 这一次以返回码 %d 结束,停止后续。已完成的都已落盘,' % rc)
        print('    修好之后再运行一次本脚本即可从断点接上。')
        sys.exit(rc)
print('\n全部完成。')
