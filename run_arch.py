"""跑基线架构的方差谱。结果写进同一个 experiments.csv,便于统一分析。"""
import argparse, csv, os, pickle, time
import torch as _t
_nt = int(os.environ.get("TORCH_NUM_THREADS", "0") or 0)
if _nt: _t.set_num_threads(_nt)
import numpy as np
from baselines import BaselineModel

ap = argparse.ArgumentParser()
ap.add_argument('--arch', required=True, choices=['lstm', 'gru', 'transformer'])
ap.add_argument('--d-feat', type=int, default=158, choices=[158, 221])
ap.add_argument('--seeds', type=str, default='0')
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--universe', type=str, default='csi300')
ap.add_argument('--tag-suffix', type=str, default='')
ap.add_argument('--no-early-stop', action='store_true', help='禁用损失阈值停止,跑满 epochs')
ap.add_argument('--out-dir', type=str, default='', help='每次训练写独立结果文件,避免并行写同一 CSV')
ap.add_argument('--order-seed', type=int, default=None, help='单独控制训练日期打乱顺序的种子；不传则由 --seeds 同时控制（原行为）')
a = ap.parse_args()

SEEDS = [int(x) for x in a.seeds.split(',') if x.strip()]
TAG = '%s%d%s' % (a.arch, a.d_feat, a.tag_suffix)
CSV = 'experiments.csv'

d = os.path.join('data', 'opensource')
with open(os.path.join(d, '%s_dl_train.pkl' % a.universe), 'rb') as f: dl_train = pickle.load(f)
with open(os.path.join(d, '%s_dl_valid.pkl' % a.universe), 'rb') as f: dl_valid = pickle.load(f)
with open(os.path.join(d, '%s_dl_test.pkl' % a.universe), 'rb') as f: dl_test = pickle.load(f)
print('Data Loaded.', flush=True)
print('=== arch=%s d_feat=%d lr=%g seeds=%s epochs=%d %s ==='
      % (a.arch, a.d_feat, a.lr, SEEDS, a.epochs, a.universe), flush=True)

FIELDS = ['timestamp', 'tag', 'seed', 'universe', 'prefix', 'IC', 'ICIR', 'RankIC',
          'RankICIR', 'lam', 'n_epoch', 'stopped_at_epoch', 'graph_level', 'shuffle_seed',
          'row_normalize', 'self_loop', 'lam_trainable', 'graph_mode', 'swa_epochs',
          'swa_IC', 'swa_RankIC', 'time_sec', 'weight_file', 'arch', 'd_feat', 'lr']


def append_row(row):
    # 并行跑时每个进程写自己的文件,不竞争同一个 CSV
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        fp = os.path.join(a.out_dir, '%s_%d.csv' % (row['tag'], row['seed']))
        with open(fp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerow(row)
        return
    old_rows, old_fields = [], []
    if os.path.exists(CSV):
        with open(CSV, newline='', encoding='utf-8') as f:
            rd = csv.DictReader(f); old_fields = rd.fieldnames or []; old_rows = list(rd)
    if old_fields != FIELDS:
        with open(CSV, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
            for r in old_rows:
                w.writerow({k: r.get(k, '') for k in FIELDS})
        print('  [experiments.csv] 表头 %d -> %d 列,%d 行已补齐'
              % (len(old_fields), len(FIELDS), len(old_rows)), flush=True)
    with open(CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not old_fields and not old_rows: w.writeheader()
        w.writerow(row)


for seed in SEEDS:
    m = BaselineModel(a.arch, d_feat=a.d_feat, n_epochs=a.epochs, lr=a.lr, GPU=0,
                      seed=seed, train_stop_loss_thred=(-1.0 if a.no_early_stop else 0.95),
                      save_path='model', save_prefix='%s_%s' % (a.universe, TAG),
                      order_seed=a.order_seed)
    print('seed %d  order_seed %s（None = 日期顺序也由 seed 决定，原行为）' % (seed, m.order_seed), flush=True)
    t0 = time.time()
    m.fit(dl_train, dl_valid)
    _, metrics = m.predict(dl_test)
    dt = time.time() - t0
    print('seed %d  IC %.5f  RankIC %.5f  %.0f 秒' % (seed, metrics['IC'], metrics['RIC'], dt), flush=True)
    append_row({'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'tag': TAG, 'seed': seed,
                'universe': a.universe, 'prefix': 'opensource', 'IC': metrics['IC'],
                'ICIR': metrics['ICIR'], 'RankIC': metrics['RIC'], 'RankICIR': metrics['RICIR'],
                'lam': '', 'n_epoch': a.epochs, 'stopped_at_epoch': m.fitted, 'graph_level': '',
                'shuffle_seed': '', 'row_normalize': '', 'self_loop': '', 'lam_trainable': '',
                'graph_mode': '', 'swa_epochs': 0, 'swa_IC': '', 'swa_RankIC': '',
                'time_sec': round(dt, 2), 'weight_file': 'model/%s_%s_%d.pkl' % (a.universe, TAG, seed),
                'arch': a.arch, 'd_feat': a.d_feat, 'lr': a.lr})
