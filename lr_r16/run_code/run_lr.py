"""R16：学习率与对齐收益（2026-12-15，审阅意见 2.2 节；方案见 protocols/R16_预设方案.md）。
服务器（RTX 5090）用。不改 main.py / master.py / base_model.py：本脚本在 --job 模式下用 runpy 原样运行 main.py，只做三处包装：
  1) 学习率：在 SequenceModel.init_model 建 Adam 之前把 self.lr 从 main.py 写死的 1e-5 换成 --job 给的值（先断言原值为 1e-5）；
  2) 逐轮记录：在第 LOG_EPOCHS 轮 train_epoch 结束后，对测试集多做一次 predict，存逐股预测与逐日 RankIC。
     这次 predict 前后保存并恢复 PyTorch CPU / 全部 CUDA、NumPy、Python random 的状态，因此不改变训练轨迹（本机预检逐位验证）；
  3) 最终测试 predict：同 run_split.py，照常计算并顺手记下逐日 IC / RankIC。
三臂（CSI300，申万一级 GAT 图，统一协议 25 轮、不早停）：
  base_lr{η}          MASTER
  graph_gat_lr{η}     普通同种子构建的行业图模型
  graph_gat_si_lr{η}  完整对齐（--shared-init，即 align_mode=full）
用法（在服务器项目根目录，有 main.py、data/、industry_raw.csv）：
  python run_lr.py --check [--lr-probe]
      复现检验：η=1e-5 带逐轮记录重跑三臂种子 0，与论文原结果（权重、619 天指标、lam）逐位比对，通过才写 results_LR300/PASS。
      这三个运行同时是 η=1e-5 曲线用运行的种子 0。--lr-probe 另跑 base 种子 0 各 1 轮（η=1e-5 与 1e-3），确认学习率生效。
  python run_lr.py --lrs 1e-4 --seeds 0-7 [--curve-seeds 1]
      正式任务（方案 v2：4 台 5090 按学习率 × 种子前后各半分配；同一种子的三臂在同一台机器上）。
  --dry-run / --workers / --threads / --python；--epochs、--seeds、--lrs 只用于本机冒烟测试。
输出（OUT = results_LR300）：{tag}_{seed}.csv（main.py 原格式，619 天）、{tag}_{seed}_daily.csv（测试集逐日 619 行）、
  {tag}_{seed}.log、{tag}_{seed}_meta.json（实际学习率、记录轮、随机数恢复核对、代码 md5、GPU）、
  epochs/{tag}_{seed}.npz（各记录轮的逐股预测 float32 与逐日 RankIC；datetime / instrument 下标）。
"""
import argparse, csv, datetime, hashlib, json, os, random, subprocess, sys, time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
MAIN = os.path.join(HERE, 'main.py')
U = 'csi300'
OUT = 'results_LR300'
FIRST_DAY, WIN_START, N_ALL, N_WIN = '2020-06-17', '2020-07-01', 619, 611
ORIG_LR = 1e-5
LOG_EPOCHS = (1, 2, 3, 5, 8, 12, 16, 20, 25)          # 一基轮次；方案 R16 写定
GRAPH = ['--use-graph', '--graph-mode', 'gat']
ARMS = [('base', [], ''), ('graph_gat', GRAPH, '_gat'), ('graph_gat_si', GRAPH + ['--shared-init'], '_gat_si')]
REF = {'base': ('results_csi300/base_0.csv', 'model/csi300_opensource_base_0.pkl'),
       'graph_gat': ('results_B/graph_gat_0.csv', 'model/csi300_opensource_graph_gat_0.pkl'),
       'graph_gat_si': ('results_SI300/graph_gat_si_0.csv', 'model/csi300_opensource_graph_gat_si_0.pkl')}
METRICS = ('IC', 'ICIR', 'RankIC', 'RankICIR')
CODE = ('master.py', 'main.py', 'base_model.py', 'industry_graph.py', 'run_lr.py')


def lr_tag(lr):
    return ('%.0e' % lr).replace('e-0', 'e-')          # 1e-05 -> 1e-5


def code_md5():
    return {f: hashlib.md5(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in CODE}


# ============================================================ 单个任务（--job）
def run_job(out, tag, seed, lr, main_args):
    import runpy
    import numpy as np
    import pandas as pd
    import torch
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import base_model
    assert not os.environ.get('MASTER_TEST_START'), 'MASTER_TEST_START 必须不设（结果文件用 619 天口径）'
    SM = base_model.SequenceModel
    orig_init_model, orig_train_epoch, orig_predict, orig_calc = SM.init_model, SM.train_epoch, SM.predict, base_model.calc_ic
    state = dict(epoch=0, lr_set=None, logged={}, rng_ok=[], calls=[])

    def _init_model(self):
        assert self.lr == ORIG_LR, ('main.py 的学习率不是 1e-5，包装前提不成立', self.lr)
        self.lr = lr
        state['lr_set'] = lr
        return orig_init_model(self)

    def _record_predict(self, dl):
        rec = []

        def _calc(pred, label):
            r = orig_calc(pred, label)
            rec.append(r)
            return r
        base_model.calc_ic = _calc
        try:
            predictions, met = orig_predict(self, dl)
        finally:
            base_model.calc_ic = orig_calc
        dates = [str(d)[:10] for d in pd.unique(dl.get_index().get_level_values('datetime'))]
        assert len(dates) == len(rec), (len(dates), len(rec))
        return predictions, met, dates, rec

    def _find_dl_test():
        f = sys._getframe(1)
        while f is not None:
            if 'dl_test' in f.f_globals and 'MASTERModel' in f.f_globals:
                return f.f_globals['dl_test']
            f = f.f_back
        raise RuntimeError('找不到 main.py 的 dl_test')

    def _rng_snapshot():
        return (torch.get_rng_state().clone(), [s.clone() for s in torch.cuda.get_rng_state_all()],
                np.random.get_state(), random.getstate())

    def _rng_equal(a, b):
        return (torch.equal(a[0], b[0]) and len(a[1]) == len(b[1]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
                and a[2][0] == b[2][0] and np.array_equal(a[2][1], b[2][1]) and a[2][2:] == b[2][2:] and a[3] == b[3])

    def _train_epoch(self, loader):
        loss = orig_train_epoch(self, loader)
        state['epoch'] += 1
        ep = state['epoch']
        if ep in LOG_EPOCHS:
            dl_test = _find_dl_test()
            before = _rng_snapshot()
            was_training, fitted = self.model.training, self.fitted
            self.fitted = ep - 1                       # predict 要求已训练；fit 随后会写入同一个值
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                np_state, py_state = np.random.get_state(), random.getstate()
                try:
                    predictions, met, dates, rec = _record_predict(self, dl_test)
                finally:
                    np.random.set_state(np_state)
                    random.setstate(py_state)
            self.fitted = fitted
            self.model.train(was_training)
            after = _rng_snapshot()
            ok = _rng_equal(before, after)
            state['rng_ok'].append((ep, ok))
            assert ok, '第 %d 轮记录后随机数状态没有恢复' % ep
            state['logged'][ep] = (predictions, dates, [float(r[1]) for r in rec])
            print('[lr] 记录第 %d 轮：619 天 RankIC %.6f' % (ep, float(met['RIC'])), flush=True)
        return loss

    def _predict(self, dl):
        predictions, met, dates, rec = _record_predict(self, dl)
        state['calls'].append((dates, [float(r[0]) for r in rec], [float(r[1]) for r in rec], float(met['RIC']), predictions))
        return predictions, met

    SM.init_model, SM.train_epoch, SM.predict = _init_model, _train_epoch, _predict
    sys.argv = [MAIN] + list(main_args)
    try:
        runpy.run_path(MAIN, run_name='__main__')
    finally:
        SM.init_model, SM.train_epoch, SM.predict = orig_init_model, orig_train_epoch, orig_predict

    assert state['lr_set'] == lr, ('学习率没有生效', state['lr_set'], lr)
    test = [c for c in state['calls'] if WIN_START in c[0]]
    assert len(test) == 1 and state['calls'][-1] is test[0], '应恰有一次测试集 predict（最后一次），实际 %d 次' % len(test)
    dates, ic, ric, ret, final_pred = test[0]
    assert len(dates) == N_ALL and dates[0] == FIRST_DAY and dates[8] == WIN_START, (len(dates), dates[:9])
    with open(os.path.join(out, '%s_%d_daily.csv' % (tag, seed)), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['tag', 'seed', 'day', 'date', 'IC', 'RIC'])
        for i, (d, a_, b_) in enumerate(zip(dates, ic, ric)):
            w.writerow([tag, seed, i, d, repr(a_), repr(b_)])
    # 最后一个记录轮若就是最后一轮，其预测必须与正式预测逐位相同
    n_ep = state['epoch']
    last_same = None
    if n_ep in state['logged']:
        last_same = bool(np.array_equal(state['logged'][n_ep][0].values, final_pred.values)
                         and state['logged'][n_ep][0].index.equals(final_pred.index))
        assert last_same, '第 %d 轮记录的预测与正式预测不同' % n_ep
    eps = sorted(state['logged'])
    idx = final_pred.index
    os.makedirs(os.path.join(out, 'epochs'), exist_ok=True)
    np.savez_compressed(os.path.join(out, 'epochs', '%s_%d.npz' % (tag, seed)),
                        epochs=np.array(eps), dates=np.array(dates),
                        datetime=np.array([str(x)[:10] for x in idx.get_level_values('datetime')]),
                        instrument=np.array([str(x) for x in idx.get_level_values('instrument')]),
                        **{'pred_e%d' % e: state['logged'][e][0].values.astype(np.float32) for e in eps},
                        **{'ric_e%d' % e: np.array(state['logged'][e][2]) for e in eps})
    win = [b_ for d, b_ in zip(dates, ric) if d >= WIN_START]
    assert len(win) == N_WIN
    meta = dict(tag=tag, seed=seed, lr=lr, epochs_run=n_ep, log_epochs=eps, rng_restored=state['rng_ok'],
                last_logged_equals_final=last_same, ric619=float(np.mean(ric)), ric611=float(np.mean(win)),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                code=code_md5(), main_args=list(main_args), time=datetime.datetime.now().isoformat(timespec='seconds'))
    with open(os.path.join(out, '%s_%d_meta.json' % (tag, seed)), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print('[lr] %s seed %d lr %g：611 天 RankIC %.6f，记录轮 %s，随机数恢复全部通过，GPU %s'
          % (tag, seed, lr, meta['ric611'], eps, meta['gpu']), flush=True)


if len(sys.argv) > 1 and sys.argv[1] == '--job':
    _, _, _out, _tag, _seed, _lr, _sep, *_rest = sys.argv
    assert _sep == '--', sys.argv
    run_job(_out, _tag, int(_seed), float(_lr), _rest)
    sys.exit(0)


# ============================================================ 调度
ap = argparse.ArgumentParser(description='R16 学习率实验调度器；说明见文件开头')
ap.add_argument('--check', action='store_true')
ap.add_argument('--ref', type=str, default=None, help='参照目录（默认 backup_server 或当前目录）')
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--python', type=str, default=sys.executable)
ap.add_argument('--epochs', type=int, default=25, help='正式运行必须是 25')
ap.add_argument('--seeds', type=str, default='0-15')
ap.add_argument('--lrs', type=str, default='1e-4,1e-3')
ap.add_argument('--out', type=str, default=OUT)
ap.add_argument('--curve-seeds', type=str, default='', help='另跑 η=1e-5 曲线用种子，如 1')
ap.add_argument('--lr-probe', action='store_true', help='--check 时另跑 1 轮学习率生效探针')
a = ap.parse_args()
OUT = a.out


def parse_seeds(s):
    if '-' in s:
        lo, hi = s.split('-')
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in s.split(',') if x.strip()]


SEEDS = parse_seeds(a.seeds)
LRS = [float(x) for x in a.lrs.split(',') if x.strip()]
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(a.threads),
           MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), NUMEXPR_NUM_THREADS=str(a.threads))
env.pop('MASTER_TEST_START', None)
for need in ('data/opensource/%s_dl_train.pkl' % U, 'industry_raw.csv'):
    assert os.path.exists(need), '当前目录下没有 %s：请在项目根目录下运行' % need
os.makedirs('model', exist_ok=True)


def tag_of(arm, lr):
    return '%s_lr%s' % (arm, lr_tag(lr))


def job(arm, extra, suffix, lr, seed, epochs=None, out=None, tsuf=''):
    out = out or OUT
    t = tag_of(arm, lr) + tsuf
    cmd = ([a.python, THIS, '--job', out, t, str(seed), repr(lr), '--'] + extra
           + ['--tag-suffix', '%s_lr%s%s' % (suffix, lr_tag(lr), tsuf), '--epochs', str(epochs or a.epochs), '--no-early-stop',
              '--universe', U, '--out-dir', out, '--seeds', str(seed)])
    return (t, seed, cmd, out)


def done(t, s, out=None):
    return all(os.path.exists(os.path.join(out or OUT, '%s_%d%s' % (t, s, x))) for x in ('.csv', '_daily.csv', '_meta.json'))


def run_queue(todo):
    total, running, t0, n_done, failed = len(todo), [], time.time(), 0, []
    while todo or running:
        while todo and len(running) < a.workers:
            t, s, cmd, out = todo.popleft()
            os.makedirs(out, exist_ok=True)
            log = open(os.path.join(out, '%s_%d.log' % (t, s)), 'w', encoding='utf-8')
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), t, s, log, time.time(), out))
            print('[启动] %-24s seed %-2d（在跑 %d）' % (t, s, len(running)), flush=True)
        time.sleep(5)
        for it in running[:]:
            p, t, s, log, st, out = it
            if p.poll() is None:
                continue
            running.remove(it); log.close(); n_done += 1
            ok = p.returncode == 0 and done(t, s, out)
            if not ok:
                failed.append((t, s))
            el = time.time() - t0
            print('[%s] %-24s seed %-2d %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', t, s, time.time() - st,
                  n_done, total, el / n_done * (total - n_done) / 3600), flush=True)
    return failed


def read_row(fp):
    with open(fp, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, fp
    return rows[0]


def same_weights(fa, fb):
    import torch
    A, B = torch.load(fa, map_location='cpu'), torch.load(fb, map_location='cpu')
    if A.keys() != B.keys():
        return False, '键不同'
    bad = [k for k in A if not (A[k].dtype == B[k].dtype and A[k].shape == B[k].shape and torch.equal(A[k], B[k]))]
    return not bad, ('%d 个张量逐位相同' % len(A)) if not bad else ('%d/%d 个张量不同，如 %s' % (len(bad), len(A), bad[:3]))


os.makedirs(OUT, exist_ok=True)
if a.check:
    ref = a.ref if a.ref is not None else ('backup_server' if os.path.isdir('backup_server') else '.')
    miss = [os.path.join(ref, p) for v in REF.values() for p in v if not os.path.exists(os.path.join(ref, p))]
    if miss:
        sys.exit('复现检验缺参照文件：\n  ' + '\n  '.join(miss))
    jobs = [job(arm, extra, suffix, ORIG_LR, 0) for arm, extra, suffix in ARMS]
    PROBE = os.path.join(OUT, 'probe')
    probes = [job('base', [], '', lr, 0, epochs=1, out=PROBE, tsuf='_probe') for lr in (ORIG_LR, 1e-3)] if a.lr_probe else []
    todo = deque(j for j in jobs + probes if not done(j[0], j[1], j[3]))
    print('复现检验：η=1e-5 三臂种子 0，%d 个待跑，参照 %s，%d 轮' % (len(todo), ref, a.epochs), flush=True)
    if a.dry_run:
        for _, _, cmd, _ in todo:
            print('  ' + ' '.join(cmd))
        sys.exit(0)
    failed = run_queue(todo)
    if failed:
        sys.exit('复现检验任务失败：%s' % failed)
    ok_all, lines = True, []
    if probes:
        (ta, _, _, _), (tb, _, _, _) = probes
        ma, mb = (json.load(open(os.path.join(PROBE, '%s_0_meta.json' % t), encoding='utf-8')) for t in (ta, tb))
        wsame, _ = same_weights(os.path.join('model', '%s_opensource_%s_0.pkl' % (U, ta)), os.path.join('model', '%s_opensource_%s_0.pkl' % (U, tb)))
        pok = ma['lr'] == ORIG_LR and mb['lr'] == 1e-3 and not wsame and ma['ric619'] != mb['ric619'] and all(m['last_logged_equals_final'] for m in (ma, mb))
        ok_all &= pok
        lines.append('%s 学习率探针（1 轮）：1e-5 RankIC619 %.6f / 1e-3 %.6f；权重%s' % ('通过' if pok else '**不通过**', ma['ric619'], mb['ric619'], '相同（学习率未生效）' if wsame else '不同'))
    for (arm, _, _), (t, s, _, _) in zip(ARMS, jobs):
        rc, rw = REF[arm]
        new, old = read_row(os.path.join(OUT, '%s_0.csv' % t)), read_row(os.path.join(ref, rc))
        wok, wmsg = same_weights(os.path.join('model', '%s_opensource_%s_0.pkl' % (U, t)), os.path.join(ref, rw))
        mok = all(float(new[k]) == float(old[k]) for k in METRICS)
        lok = new['lam'] == old['lam'] or (new['lam'] != '' and old['lam'] != '' and float(new['lam']) == float(old['lam']))
        ok = bool(wok and mok and lok)
        ok_all &= ok
        lines.append('%s %-22s 权重：%s；RankIC 新 %r / 原 %r；lam 新 %r / 原 %r' % (
            '通过' if ok else '**不通过**', t, wmsg, float(new['RankIC']), float(old['RankIC']), new['lam'], old['lam']))
    for s in lines:
        print(s, flush=True)
    import torch
    info = dict(time=datetime.datetime.now().isoformat(timespec='seconds'), epochs=a.epochs, ref=os.path.abspath(ref),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                code=code_md5(), passed=bool(ok_all), lines=lines)
    with open(os.path.join(OUT, 'CHECK.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    if not ok_all:
        sys.exit('复现检验不通过：先查明原因，再跑正式任务。')
    with open(os.path.join(OUT, 'PASS'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print('复现检验全部通过，已写 %s/PASS' % OUT, flush=True)
    sys.exit(0)

jobs = [job(arm, extra, suffix, lr, s) for lr in LRS for s in SEEDS for arm, extra, suffix in ARMS]
if a.curve_seeds:                                       # η=1e-5 曲线用运行（种子 0 已由 --check 跑过）
    jobs += [job(arm, extra, suffix, ORIG_LR, s) for s in parse_seeds(a.curve_seeds) for arm, extra, suffix in ARMS]
todo = deque(j for j in jobs if not done(j[0], j[1]))
print('R16：%d 个任务，待跑 %d，并行 %d，%d 轮，学习率 %s' % (len(jobs), len(todo), a.workers, a.epochs, LRS), flush=True)
if a.dry_run:
    for _, _, cmd, _ in todo:
        print('  ' + ' '.join(cmd))
    sys.exit(0)
if a.epochs == 25:
    pf = os.path.join(OUT, 'PASS')
    assert os.path.exists(pf), '复现检验还没通过：先运行 python run_lr.py --check'
    info = json.load(open(pf, encoding='utf-8'))
    import torch
    cur = dict(code=code_md5(), torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    chg = [k for k in cur if info.get(k) != cur[k]]
    assert not chg, '复现检验之后 %s 变了：重跑 --check' % chg
t0 = time.time()
failed = run_queue(todo)
print('R16 %s，用时 %.1f 小时' % ('全部完成' if not failed else '有失败任务 %s' % failed, (time.time() - t0) / 3600), flush=True)
sys.exit(1 if failed else 0)
