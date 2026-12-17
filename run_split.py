"""SPLIT：拆分对齐（2026-10-12，实验 4：对齐的两部分各起多大作用）。服务器（RTX 5090）用。
完整对齐（graph_gat_si，results_SI300）同时做了两件事：拷入基线初值并恢复 CPU 生成器（初值对齐），以及让分支的 dropout
用私有生成器（随机数流对齐）。这里各只做一件，各跑一臂：
  graph_gat_init_si   main.py --align-mode init   ：只对齐初值；分支 dropout 照常从全局 CUDA 流取数，主干掩码与基线错开
  graph_gat_stream_si main.py --align-mode stream ：只对齐随机数流；常规建模（初值与不对齐的 graph_gat 逐位相同），
                                                    分支 dropout 用私有生成器，主干掩码沿用基线的 CUDA 流
其余配置与 graph_gat_si 完全相同：CSI300，申万一级行业图，graph_mode=gat（门控初值 0.1），不行归一、无自环，λ 可学；
统一协议（lr 1e-5，固定 25 轮，不早停）；种子 0–7，与 results_csi300/base_* 按种子配对。本机检验见 test_align_split.py。

两个阶段，都在服务器项目根目录（有 main.py、data/、industry_raw.csv、model/ 的目录）下运行；幂等，已完成的任务跳过：
  1) python run_split.py --check
     逐位复现检验，必须先跑。用与正式任务相同的任务包装（--job，见下）原样重跑两个已有运行：
       base 种子 0（参照 results_csi300/base_0.csv，原命令 main.py --epochs 25 --no-early-stop --universe csi300）
       graph_gat_si 种子 0（参照 results_SI300/graph_gat_si_0.csv，原命令带 --shared-init，即 align_mode=full）
       graph_gat 种子 0（参照 results_B/graph_gat_0.csv，不对齐；2026-10-12 审查补充，三个任务可并行：--workers 3）
     tag 加 _repro（只改结果文件名与权重文件名，不影响训练），结果写 results_SPLIT300/_check/，权重写 model/*_repro_0.pkl，
     不覆盖任何已有文件。比对：权重全部张量逐位相同（torch.equal）；测试集 IC / ICIR / RankIC / RankICIR（619 天，
     与原记录同口径）浮点相等；门控读数 lam 相等。全部通过时写 results_SPLIT300/_check/PASS（JSON），否则退出码 1。
     参照文件位置由 --ref 给（默认：有 backup_server/ 时用它，否则用当前目录），需要：
       {ref}/model/csi300_opensource_base_0.pkl          {ref}/results_csi300/base_0.csv
       {ref}/model/csi300_opensource_graph_gat_si_0.pkl  {ref}/results_SI300/graph_gat_si_0.csv
       {ref}/model/csi300_opensource_graph_gat_0.pkl     {ref}/results_B/graph_gat_0.csv
  2) python run_split.py
     两臂 × 种子 0–7 共 16 个任务，要求 _check/PASS 已存在且轮数相同（--skip-check 可跳过，不建议）。
     （2026-10-12 审查补充）PASS 里记有 master.py / main.py / base_model.py / industry_graph.py 的 md5、torch 版本与
     GPU 型号，第 2 阶段开跑前逐项核对；_check/ 与 results_SPLIT300/ 各有一个 CODE.json，记下其中任务所用代码的 md5，
     代码变了就拒绝沿用已完成的任务（把目录挪走后重跑）。
  另有 --dry-run（只列任务与命令）、--workers（并行数，默认 8）、--threads（每进程 CPU 线程，默认 3）、
  --python（默认当前解释器）、--epochs / --seeds（只用于本机冒烟测试，正式运行用默认 25 / 0-7）。

单个任务由本脚本的 --job 模式执行：python run_split.py --job OUT TAG SEED -- <main.py 参数>。
它在同一进程内原样运行 main.py（runpy），只在 SequenceModel.predict 调用期间把 base_model.calc_ic 换成「照常计算并返回、
顺手记一笔」的包装（做法同 r3_dualwin.py）：不新增数据迭代、不消耗任何随机数，训练轨迹、权重与预测与直接运行 main.py
逐位相同（第 1 阶段在服务器上验证这一点）。环境变量 MASTER_TEST_START 必须不设，所以 main.py 写出的指标是全部 619 个
打分日上的值，与 results_SI300 等已有结果目录同口径；另把测试集逐日 IC / RankIC 写成 {tag}_{seed}_daily.csv，
611 天（2020-07-01 起）的数字由 analyze_split.py 从逐日文件重算（双窗口：一次运行同时给出 619 与 611）。
输出（OUT = results_SPLIT300）：
  OUT/{tag}_{seed}.csv        main.py 原格式（每任务一行；IC/ICIR/RankIC/RankICIR 为 619 天）
  OUT/{tag}_{seed}_daily.csv  测试集逐日指标，619 行，列 tag,seed,day,date,IC,RIC（同 preds/*_daily.csv）
  OUT/{tag}_{seed}.log        main.py 的完整输出（含 align_mode 行与 [split] 汇总行）
  model/csi300_opensource_{tag}_{seed}.pkl  训练结束时的权重
拷回本机：服务器的 results_SPLIT300/ 整个放到 MASTER/results_SPLIT300/（与 results_seedchk/ 同级），19 个权重（16 个正式 + 3 个复现检验）
model/csi300_opensource_graph_gat_{init,stream}_si_*.pkl 与 *_repro_0.pkl 放到 MASTER/results_SPLIT300/model/；然后
python analyze_split.py。不要放进 backup_server/：build_w611.py 与 r3_seed_registry.py 遍历
backup_server/results_*，会把 *_daily.csv 当结果文件读、并断言每个 tag 恰有种子 0–15（这里只有 0–7）而报错；
backup_server/model/ 的文件数也会被 r3_seed_registry.py 计入。"""
import argparse, csv, datetime, json, os, subprocess, sys, time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
THIS = os.path.abspath(__file__)
MAIN = os.path.join(HERE, 'main.py')
U = 'csi300'
OUT = 'results_SPLIT300'
CHK = os.path.join(OUT, '_check')
FIRST_DAY, WIN_START, N_ALL, N_WIN = '2020-06-17', '2020-07-01', 619, 611   # CSI300 测试集：619 个打分日，611 天窗口
ARMS = [('graph_gat_init_si', ['--use-graph', '--graph-mode', 'gat', '--align-mode', 'init', '--tag-suffix', '_gat_init_si']),
        ('graph_gat_stream_si', ['--use-graph', '--graph-mode', 'gat', '--align-mode', 'stream', '--tag-suffix', '_gat_stream_si'])]
# 复现检验：(新 tag, main.py 参数, 参照结果文件, 参照权重文件)；参数与原运行相同，只多了 _repro 的 tag 后缀
REPRO = [('base_repro', ['--tag-suffix', '_repro'], 'results_csi300/base_0.csv', 'model/csi300_opensource_base_0.pkl'),
         ('graph_gat_si_repro', ['--use-graph', '--graph-mode', 'gat', '--shared-init', '--tag-suffix', '_gat_si_repro'],
          'results_SI300/graph_gat_si_0.csv', 'model/csi300_opensource_graph_gat_si_0.pkl'),
         # 2026-10-12 审查补充：不对齐的 graph_gat（results_B）。init 臂的分支 dropout 走全局 CUDA 流，正是这条路径；
         # 「init 与 plain 共享掩码流、stream 与 plain 共享初值」也要求当前代码在服务器上逐位复现 plain 臂。
         ('graph_gat_repro', ['--use-graph', '--graph-mode', 'gat', '--tag-suffix', '_gat_repro'],
          'results_B/graph_gat_0.csv', 'model/csi300_opensource_graph_gat_0.pkl')]
METRICS = ('IC', 'ICIR', 'RankIC', 'RankICIR')
# 2026-10-12 审查补充：PASS 只对检验时的代码与环境有效。检验时记下这几份训练代码的 md5、torch 版本与 GPU 型号，
# 第 2 阶段开跑前逐项核对，免得检验之后换了 master.py 等文件（或换了机器）仍沿用旧的 PASS。
CODE = ('master.py', 'main.py', 'base_model.py', 'industry_graph.py')


def code_md5():
    import hashlib
    return {f: hashlib.md5(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in CODE}


def stamp_code(d):
    """目录 d 里已完成（因而会被跳过）的任务必须出自当前代码：首次运行时写 d/CODE.json，之后每次运行核对（2026-10-12 审查补充）。"""
    fp, cur = os.path.join(d, 'CODE.json'), code_md5()
    if os.path.exists(fp):
        with open(fp, encoding='utf-8') as f:
            old = json.load(f)
        if old != cur:
            sys.exit('%s 里已有的任务出自另一版代码（%s 变了）：先把 %s 整个挪走再跑' % (d, [k for k in cur if old.get(k) != cur[k]], d))
    else:
        os.makedirs(d, exist_ok=True)
        with open(fp, 'w', encoding='utf-8') as f:
            json.dump(cur, f, indent=1)


# ============================================================ 单个任务（--job）
def run_job(out, tag, seed, main_args):
    """在本进程内原样运行 main.py，记录测试集逐日 IC / RankIC 并写 {out}/{tag}_{seed}_daily.csv。"""
    import runpy
    import numpy as np
    import pandas as pd
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import base_model
    assert not os.environ.get('MASTER_TEST_START'), 'MASTER_TEST_START 必须不设：结果文件要与已有 results_* 同口径（619 天）'
    orig_predict, orig_calc = base_model.SequenceModel.predict, base_model.calc_ic
    calls = []

    def _predict(self, dl):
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
        # 未设 MASTER_TEST_START 时 predict 返回全部打分日上的均值，必须与逐日记录按同样方式重算的值逐位相同
        assert float(met['IC']) == float(np.mean([r[0] for r in rec])) and float(met['RIC']) == float(np.mean([r[1] for r in rec])), met
        calls.append((dates, [float(r[0]) for r in rec], [float(r[1]) for r in rec], float(met['RIC'])))
        return predictions, met

    base_model.SequenceModel.predict = _predict
    sys.argv = [MAIN] + list(main_args)
    runpy.run_path(MAIN, run_name='__main__')
    base_model.SequenceModel.predict = orig_predict

    test = [c for c in calls if WIN_START in c[0]]
    assert len(test) == 1 and calls[-1] is test[0], '应恰有一次测试集 predict（最后一次），实际 %d 次' % len(test)
    dates, ic, ric, ret = test[0]
    assert len(dates) == N_ALL and dates[0] == FIRST_DAY and dates[8] == WIN_START, (len(dates), dates[:9])
    fp = os.path.join(out, '%s_%d_daily.csv' % (tag, seed))
    with open(fp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['tag', 'seed', 'day', 'date', 'IC', 'RIC'])
        for i, (d, a, b) in enumerate(zip(dates, ic, ric)):
            w.writerow([tag, seed, i, d, repr(a), repr(b)])
    win = [b for d, b in zip(dates, ric) if d >= WIN_START]
    assert len(win) == N_WIN
    import torch
    print('[split] %s seed %d：619 天 RankIC %.6f（predict 返回 %.6f）| 611 天（自 %s）RankIC %.6f | torch %s，GPU %s，逐日写入 %s'
          % (tag, seed, float(np.mean(ric)), ret, WIN_START, float(np.mean(win)), torch.__version__,
             torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', fp), flush=True)


if len(sys.argv) > 1 and sys.argv[1] == '--job':
    _, _, _out, _tag, _seed, _sep, *_rest = sys.argv
    assert _sep == '--', sys.argv
    run_job(_out, _tag, int(_seed), _rest)
    sys.exit(0)


# ============================================================ 调度
ap = argparse.ArgumentParser(description='拆分对齐（init / stream）调度器；说明见文件开头')
ap.add_argument('--check', action='store_true', help='第 1 阶段：逐位复现检验')
ap.add_argument('--ref', type=str, default=None, help='复现检验的参照目录（默认 backup_server 或当前目录）')
ap.add_argument('--skip-check', action='store_true', help='不要求复现检验已通过（不建议）')
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--threads', type=int, default=3)
ap.add_argument('--python', type=str, default=sys.executable)
ap.add_argument('--epochs', type=int, default=25, help='正式运行必须是 25；只在本机冒烟测试时改')
ap.add_argument('--seeds', type=str, default='0-7', help='如 0-7 或 0,1')
a = ap.parse_args()

if '-' in a.seeds:
    lo, hi = a.seeds.split('-'); SEEDS = list(range(int(lo), int(hi) + 1))
else:
    SEEDS = [int(x) for x in a.seeds.split(',') if x.strip()]
COMMON = ['--epochs', str(a.epochs), '--no-early-stop', '--universe', U]
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=str(a.threads),
           MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), NUMEXPR_NUM_THREADS=str(a.threads),
           TORCH_NUM_THREADS=str(a.threads))
env.pop('MASTER_TEST_START', None)   # 结果文件保持 619 天口径；611 天由逐日文件重算
for need in ('data/opensource/%s_dl_train.pkl' % U, 'industry_raw.csv'):
    assert os.path.exists(need), '当前目录下没有 %s：请在服务器项目根目录下运行' % need
if not a.dry_run:
    os.makedirs('model', exist_ok=True)   # main.py 把权重存到 model/


def job_cmd(out, tag, seed, args):
    return [a.python, THIS, '--job', out, tag, str(seed), '--'] + args + COMMON + ['--out-dir', out, '--seeds', str(seed)]


def done(out, tag, seed):
    return all(os.path.exists(os.path.join(out, '%s_%d%s' % (tag, seed, s))) for s in ('.csv', '_daily.csv'))


def run_queue(todo):
    """并行跑 todo 里的任务（每项 (out, tag, seed, cmd)），返回失败列表。"""
    total, running, t0, n_done, failed = len(todo), [], time.time(), 0, []
    while todo or running:
        while todo and len(running) < a.workers:
            out, tag, s, cmd = todo.popleft()
            log = open(os.path.join(out, '%s_%d.log' % (tag, s)), 'w', encoding='utf-8')
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), out, tag, s, log, time.time()))
            print('[启动] %-22s seed %-2d（在跑 %d）' % (tag, s, len(running)), flush=True)
        time.sleep(5)
        for it in running[:]:
            p, out, tag, s, log, st = it
            if p.poll() is None:
                continue
            running.remove(it); log.close(); n_done += 1
            ok = p.returncode == 0 and done(out, tag, s)
            if not ok:
                failed.append((tag, s))
            el = time.time() - t0
            print('[%s] %-22s seed %-2d  %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', tag, s, time.time() - st,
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
    return not bad, ('%d 个张量全部逐位相同' % len(A)) if not bad else ('%d/%d 个张量不同，如 %s' % (len(bad), len(A), bad[:3]))


if a.check:
    ref = a.ref if a.ref is not None else ('backup_server' if os.path.isdir('backup_server') else '.')
    miss = [os.path.join(ref, p) for _, _, rc, rw in REPRO for p in (rc, rw) if not os.path.exists(os.path.join(ref, p))]
    if miss:
        sys.exit('复现检验缺参照文件（请从本机 backup_server/ 上传）：\n  ' + '\n  '.join(miss))
    todo = deque((CHK, tag, 0, job_cmd(CHK, tag, 0, args)) for tag, args, _, _ in REPRO if not done(CHK, tag, 0))
    print('复现检验：%d 个任务（%d 个待跑），参照目录 %s，%d 轮' % (len(REPRO), len(todo), ref, a.epochs), flush=True)
    for _, _, _, cmd in todo:
        print('  ' + ' '.join(cmd), flush=True)
    if a.dry_run:
        sys.exit(0)
    os.makedirs(CHK, exist_ok=True)
    stamp_code(CHK)
    failed = run_queue(todo)
    if failed:
        sys.exit('复现检验任务失败：%s（看 %s/*.log）' % (failed, CHK))
    ok_all, lines = True, []
    for tag, args, rc, rw in REPRO:
        new, old = read_row(os.path.join(CHK, '%s_0.csv' % tag)), read_row(os.path.join(ref, rc))
        wok, wmsg = same_weights(os.path.join('model', '%s_%s_%s_0.pkl' % (U, 'opensource', tag)), os.path.join(ref, rw))
        mok = all(float(new[k]) == float(old[k]) for k in METRICS)
        lok = new['lam'] == old['lam'] or (new['lam'] != '' and old['lam'] != '' and float(new['lam']) == float(old['lam']))
        eok = new['n_epoch'] == old['n_epoch'] and new['stopped_at_epoch'] == old['stopped_at_epoch']
        ok = bool(wok and mok and lok and eok)
        ok_all &= ok
        lines.append('%s %-20s 权重：%s；RankIC 新 %r / 原 %r；IC 新 %r / 原 %r；lam 新 %r / 原 %r；轮数 %s/%s'
                     % ('通过' if ok else '**不通过**', tag, wmsg, float(new['RankIC']), float(old['RankIC']),
                        float(new['IC']), float(old['IC']), new['lam'], old['lam'], new['n_epoch'], new['stopped_at_epoch']))
    for s in lines:
        print(s, flush=True)
    import torch
    info = dict(time=datetime.datetime.now().isoformat(timespec='seconds'), epochs=a.epochs, ref=os.path.abspath(ref),
                torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                code=code_md5(), passed=bool(ok_all), lines=lines)
    with open(os.path.join(CHK, 'RESULT.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    if not ok_all:
        if os.path.exists(os.path.join(CHK, 'PASS')):
            os.replace(os.path.join(CHK, 'PASS'), os.path.join(CHK, 'PASS.stale'))
        sys.exit('复现检验不通过：先查明原因（GPU 型号、驱动、torch 版本、代码），再跑正式任务。')
    with open(os.path.join(CHK, 'PASS'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print('复现检验全部通过（%s，%s），已写 %s' % (info['gpu'], info['torch'], os.path.join(CHK, 'PASS')), flush=True)
    sys.exit(0)

# ------------------------------------------------------------ 第 2 阶段：正式任务
todo = deque((OUT, tag, s, job_cmd(OUT, tag, s, args)) for s in SEEDS for tag, args in ARMS if not done(OUT, tag, s))
total = len(ARMS) * len(SEEDS)
print('SPLIT：两臂 %s × 种子 %s，共 %d 个任务，已完成 %d，待跑 %d，并行 %d，每进程 %d 线程，%d 轮'
      % ([t for t, _ in ARMS], SEEDS, total, total - len(todo), len(todo), a.workers, a.threads, a.epochs), flush=True)
if a.dry_run:
    for _, _, _, cmd in todo:
        print('  ' + ' '.join(cmd))
    sys.exit(0)
if not a.skip_check:
    pf = os.path.join(CHK, 'PASS')
    assert os.path.exists(pf), '复现检验还没通过：先运行 python run_split.py --check（或 --skip-check 跳过，不建议）'
    info = json.load(open(pf, encoding='utf-8'))
    assert info['epochs'] == a.epochs, '复现检验是 %d 轮，正式任务是 %d 轮，不匹配' % (info['epochs'], a.epochs)
    import torch   # 2026-10-12 审查补充：代码、torch 版本、GPU 型号须与检验时相同
    cur = dict(code=code_md5(), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    chg = [k for k in cur if info.get(k) != cur[k]]
    assert not chg, '复现检验之后 %s 变了（检验时 %s，现在 %s）：把 %s 整个挪走，重跑 python run_split.py --check' % (
        chg, {k: info.get(k) for k in chg}, {k: cur[k] for k in chg}, CHK)
    print('复现检验已通过：%s（%s，%s；代码 md5 相同）' % (info['time'], info['gpu'], info['torch']), flush=True)
os.makedirs(OUT, exist_ok=True)
stamp_code(OUT)
t0 = time.time()
failed = run_queue(todo)
print('SPLIT %s，用时 %.1f 小时' % ('全部完成' if not failed else '有失败任务 %s' % failed, (time.time() - t0) / 3600), flush=True)
sys.exit(1 if failed else 0)
