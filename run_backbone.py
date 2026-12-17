"""run_backbone：换主干检验对齐构造（2026-10-12，意见第 5 项）。服务器用（RTX 5090，与已有基线同型号）。

为什么选这两个主干
  gru221 与 transformer221：输入与 MASTER 相同（158 个个股特征 + 63 个市场特征），与 MASTER 案例相比只换了主干；
  两者各代表一类主干（循环 / 注意力），已有 16 个种子的统一协议基线（results_csi300|csi800、model/），可直接配对。
  两者的 dropout 不同，正好把「不对齐」丢失耦合的两条途径分开（item 4 的拆分在另一主干上的自然对照）：
    GRU 的 dropout 为 0（baselines.py GRUNet 默认，run_pool.py 未传 net_kwargs）：主干里没有任何从 CUDA 流取数的层，
      不对齐的扩展只能通过初值失去耦合 —— 分支先于输出层建，多取的 CPU 随机数只改变输出层 head.fc 的初值
      （test_backbone_ffn.py T1 已核对：不对齐时与基线不同的主干张量恰为 head.fc.*）；分支自己的 dropout 虽占用全局
      CUDA 流，但主干没有 dropout，不受影响（T4 已核对：对齐初值、分支 dropout 用全局流、门控 0 时 GRU 与基线逐位相同，
      Transformer 不同）。
    Transformer 的 dropout 为 0.1：不对齐时除输出层初值外，分支 dropout 占用全局 CUDA 流，使主干之后每个 batch 的
      dropout 掩码都与基线不同 —— 初值与 dropout 两条途径都在，与 MASTER（dropout 0.5）同类。
  gru158（选项）：方差谱里研究最多的基线（种子来源拆分 F、随机大数种子都是 GRU-158），可作输入维度的复核。
  LSTM 不选：与 GRU 同属循环、dropout 同为 0，作用与 GRU 重复。

臂（每个主干、每个股票池、种子 0–15）
  {bb}_ffn      不对齐：BaselineModel(extra_ffn=True)，与 MASTER 的 base_ffn 同法
  {bb}_ffn_si   对齐：BaselineModel(extra_ffn=True, shared_init=True)，与 MASTER 的 base_ffn_si 同法（构造见 baselines.py）
  分支：master.py 的 ExtraFFN（x + g·W2 ReLU(W1 LN(x))，门控初值 0.1，dropout 0.5），放在输出层之前；+33,281 个参数。
  与已有基线 results_{U}/{bb}_{seed}.csv 按种子配对（analyze_backbone.py）。

统一协议（与已有基线逐项相同；见其结果文件的 n_epoch=25、stopped_at_epoch=24、lr=1e-05、d_feat 列，及 run_pool.py / run_arch.py）
  lr=1e-5、固定 25 轮不早停（train_stop_loss_thred=-1）、每个 batch 是一个交易日的全部股票（DailyBatchSamplerRandom，
  训练打乱日期、drop_extreme 去掉两端 2.5% 标签）、Adam、梯度按值裁剪 3.0、GPU 0、order_seed 不传（数据顺序也由种子决定）、
  net_kwargs 默认（d_hidden / d_model 128，2 层；GRU dropout 0.0，Transformer 0.1，4 头）、
  数据 data/opensource/{U}_dl_{train,valid,test}.pkl；每进程线程数 = 容器 CPU 配额 / 并行数（同 run_pool.py）。
  结果文件的 IC / ICIR / RankIC / RankICIR 列与已有基线同口径（predict() 默认 619 天）；同一次预测上另算 611 天
  （2020-07-01 起，论文窗口）写入 *_611 列，并存逐日 IC（daily/）与逐股预测（preds/）。

步骤（服务器 项目根目录 下，先 CSI300 后 CSI800）
  1) python run_backbone.py check --universe csi300
     用本脚本的同一条训练路径（arm=base）重训已有基线 gru221、transformer221 的 seed 0（25 轮，并行），
     断言 IC / ICIR / RankIC / RankICIR 与服务器记录逐位相等（常量见 REF，若能找到原结果文件再与文件核对）；
     若找到原权重（model/ 或 backup_server/model/），再核对权重逐位相同。任何一项不符即退出码 1，不得继续。
  2) python run_backbone.py preflight --universe csi300
     真实入口、1 轮、seed 0：基线、对齐 / 不对齐（门控固定 0）、对齐 / 不对齐（门控 0.1）。断言：对齐且门控为 0 时
     主干权重、逐股预测、RankIC、第 0 轮训练损失与基线逐位相同；不对齐（门控 0）与基线不同；两个正式臂与基线不同、
     门控离开 0.1、日志里只有对齐臂有 shared_init 提示、字段正确。不过即退出码 1。
  3) python run_backbone.py run --universe csi300 [--workers 8] [--dry-run]
     要求 1)、2) 的 PASS 标记存在且代码 md5 未变；幂等（已有结果文件的任务跳过）。
  4) 对 csi800 重复 1)–3)。  python run_backbone.py status 查看进度。
  加 gru158：各步加 --backbones gru221,transformer221,gru158。

输出（results_BB300 / results_BB800）
  {tag}_{seed}.csv（run_arch.py 的 26 列 + 扩展列，其中 RankIC_611 等）、{tag}_{seed}.log、daily/{tag}_{seed}.csv（619 行，
  tag,seed,day,date,IC,RIC）、preds/{tag}_{seed}.npz（逐股预测 float32、日切点、日期）与 preds/_labels.npz；
  权重 model/{U}_{tag}_{seed}.pkl；_check/ 与 _pre/ 存检验运行及 PASS.json / FAIL.json。
"""
import argparse, csv, hashlib, json, os, subprocess, sys, time
_nt = int(os.environ.get('TORCH_NUM_THREADS', '0') or 0)
import torch
if _nt:
    torch.set_num_threads(_nt)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACKBONES = {'gru221': ('gru', 221), 'transformer221': ('transformer', 221), 'gru158': ('gru', 158)}
DEFAULT_BB = 'gru221,transformer221'
ARMS = {'base': dict(extra_ffn=False, shared_init=False, suffix=''),
        'ffn': dict(extra_ffn=True, shared_init=False, suffix='_ffn'),
        'ffn_si': dict(extra_ffn=True, shared_init=True, suffix='_ffn_si')}
RUN_ARMS = ('ffn', 'ffn_si')
OUT = {'csi300': 'results_BB300', 'csi800': 'results_BB800'}
EPOCHS, LR, GATE, SEEDS = 25, 1e-5, 0.1, tuple(range(16))
START611, N611, FIRST_DAY611 = '2020-07-01', 611, 8
FIRST_ROW611 = {'csi300': 2400, 'csi800': 6400}
BRANCH_PARAMS = 33281
# 已有基线 seed 0 的服务器记录（619 天）：backup_server/results_{U}/{bb}_0.csv 第 2 行。csv 里的十进制串是 Python repr，
# float() 读回即原来的 64 位数，所以下面的比较是逐位比较。
REF = {
    ('csi300', 'gru221'): dict(IC=0.05303364995098499, ICIR=0.3667227758209484, RankIC=0.058652973261094234, RankICIR=0.40460850944353943),
    ('csi300', 'transformer221'): dict(IC=0.05924850979505069, ICIR=0.4205304793393991, RankIC=0.0726138065842986, RankICIR=0.5128522107494154),
    ('csi300', 'gru158'): dict(IC=0.0541328744058199, ICIR=0.4004954050445855, RankIC=0.0628674566745244, RankICIR=0.4721392122621045),
    ('csi800', 'gru221'): dict(IC=0.03980015605642358, ICIR=0.3613520992469735, RankIC=0.055347195472107, RankICIR=0.4797184944311141),
    ('csi800', 'transformer221'): dict(IC=0.038875812031771304, ICIR=0.3467357946000663, RankIC=0.05964535205992326, RankICIR=0.5157721269388865),
    ('csi800', 'gru158'): dict(IC=0.04122459367530829, ICIR=0.3931238499780072, RankIC=0.05756506384913551, RankICIR=0.5534059312583599),
}
# 已有基线 16 个种子的平均 time_sec（服务器 8 路并行时测得，backup_server/results_*），只用于估时
SEC = {('csi300', 'gru221'): 1083, ('csi300', 'transformer221'): 1500, ('csi300', 'gru158'): 934,
       ('csi800', 'gru221'): 1265, ('csi800', 'transformer221'): 1917, ('csi800', 'gru158'): 1244}
CODE = ('baselines.py', 'base_model.py', 'master.py', 'run_backbone.py')
FIELDS = ['timestamp', 'tag', 'seed', 'universe', 'prefix', 'IC', 'ICIR', 'RankIC',
          'RankICIR', 'lam', 'n_epoch', 'stopped_at_epoch', 'graph_level', 'shuffle_seed',
          'row_normalize', 'self_loop', 'lam_trainable', 'graph_mode', 'swa_epochs',
          'swa_IC', 'swa_RankIC', 'time_sec', 'weight_file', 'arch', 'd_feat', 'lr',      # 以上与 run_arch.py 相同
          'backbone', 'arm', 'extra_ffn', 'shared_init', 'gate_init', 'gate_final', 'frozen_gate', 'ffn_dropout',
          'branch_gen_seed', 'n_params', 'n_shared', 'train_loss_ep0', 'train_loss_last',
          'IC_611', 'ICIR_611', 'RankIC_611', 'RankICIR_611', 'n_days', 'n_days_611', 'first_day_611', 'train_days',
          'code_md5', 'torch', 'cuda', 'cudnn', 'gpu']


def code_md5():
    h = hashlib.md5()
    for f in CODE:
        h.update(open(os.path.join(HERE, f), 'rb').read())
    return h.hexdigest()


def env_info():
    return dict(torch=torch.__version__, cuda=str(torch.version.cuda), cudnn=str(torch.backends.cudnn.version()),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')


def tag_of(bb, arm, freeze=False):
    return bb + ARMS[arm]['suffix'] + ('_g0' if freeze else '')


def fail(msg):
    print('\n' + '!' * 70 + '\n[停止] ' + msg + '\n' + '!' * 70, flush=True)
    sys.exit(1)


def read_row(fp):
    with open(fp, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1, (fp, len(rows))
    return rows[0]


def write_atomic_csv(fp, fields, rows):
    tmp = fp + '.tmp%d' % os.getpid()
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, fp)


def preflight_env():
    if 'MASTER_TEST_START' in os.environ:
        fail('环境变量 MASTER_TEST_START 已设置（%s）：结果文件的 RankIC 列必须是 predict() 默认的 619 天口径，'
             '与已有基线及 REF 可比；611 天另写在 *_611 列。请 unset 后重跑。' % os.environ['MASTER_TEST_START'])
    if not os.path.isdir(os.path.join('data', 'opensource')):
        fail('当前目录下没有 data/opensource（请在项目根目录运行）')


# ====================================================================== one：单次训练
class DaySubset:
    """本机短测用：TSDataSampler 的前 n_days 天（行按日期连续排列，DailyBatchSamplerRandom 已断言），即前 R 行。"""

    def __init__(self, ds, n_days):
        idx = ds.get_index()
        dates = np.asarray(idx.get_level_values('datetime'))
        u = np.unique(dates)
        R = int(np.searchsorted(dates, u[n_days], side='left')) if n_days < len(u) else len(dates)
        assert (np.unique(dates[:R]) == u[:n_days]).all() and (dates[R:] > u[n_days - 1]).all()
        self.ds, self.R, self._index = ds, R, idx[:R]

    def get_index(self):
        return self._index

    def __len__(self):
        return self.R

    def __getitem__(self, i):
        assert np.max(i) < self.R
        return self.ds[i]


def cmd_one(a):
    preflight_env()
    from baselines import BaselineModel, BRANCH_GEN_OFFSET
    from base_model import calc_ic, DailyBatchSamplerRandom
    import pickle
    U, bb, arm = a.universe, a.backbone, a.arm
    arch, d_feat = BACKBONES[bb]
    spec = ARMS[arm]
    tag = tag_of(bb, arm, a.freeze_gate)
    if a.freeze_gate and not (spec['extra_ffn'] and a.gate_init == 0.0):
        fail('--freeze-gate 只用于带分支的臂且 --gate-init 0')
    official = os.path.basename(os.path.normpath(a.out_dir)).startswith('results_BB')
    if official and not (arm in RUN_ARMS and a.epochs == EPOCHS and a.gate_init == GATE and not a.freeze_gate
                         and a.save_dir == 'model' and a.seed in SEEDS and a.out_dir == OUT[U] and a.train_days == 0):
        fail('写进 %s 的只能是统一协议的正式臂（25 轮、门控 0.1、不冻结、种子 0–15、全部训练日、权重存 model/）' % a.out_dir)
    os.makedirs(a.out_dir, exist_ok=True); os.makedirs(a.save_dir, exist_ok=True)
    res_fp = os.path.join(a.out_dir, '%s_%d.csv' % (tag, a.seed))

    d = os.path.join('data', 'opensource')
    with open(os.path.join(d, '%s_dl_train.pkl' % U), 'rb') as f: dl_train = pickle.load(f)
    with open(os.path.join(d, '%s_dl_valid.pkl' % U), 'rb') as f: dl_valid = pickle.load(f)
    with open(os.path.join(d, '%s_dl_test.pkl' % U), 'rb') as f: dl_test = pickle.load(f)
    if a.train_days:
        dl_train = DaySubset(dl_train, a.train_days)    # 只供本机短测；正式目录与 PASS 标记都拒绝
        print('[本机短测] 训练集只取前 %d 天（%d 行）' % (a.train_days, len(dl_train)), flush=True)
    print('Data Loaded.', flush=True)
    print('=== backbone=%s arm=%s tag=%s universe=%s seed=%d epochs=%d lr=%g gate_init=%g freeze_gate=%s ===' % (
        bb, arm, tag, U, a.seed, a.epochs, LR, a.gate_init, a.freeze_gate), flush=True)

    # 与 run_arch.py 第 66–69 行相同的构造；基线臂不传任何新参数（与原调用逐字相同）
    kw = dict(d_feat=d_feat, n_epochs=a.epochs, lr=LR, GPU=0, seed=a.seed, train_stop_loss_thred=-1.0,
              save_path=a.save_dir, save_prefix='%s_%s' % (U, tag), order_seed=None)
    if spec['extra_ffn']:
        kw.update(extra_ffn=True, shared_init=spec['shared_init'], gate_init=a.gate_init)
    m = BaselineModel(arch, **kw)
    if a.freeze_gate:
        m.model.head.ffn.gate.requires_grad_(False)
    n_par = sum(p.numel() for p in m.model.parameters())
    ffn = m.model.head.ffn
    gen_seed = '' if ffn is None or ffn.gen_seed is None else int(ffn.gen_seed)
    if spec['shared_init']:
        assert gen_seed == a.seed + BRANCH_GEN_OFFSET, gen_seed
    elif spec['extra_ffn']:
        assert gen_seed == '', gen_seed
    print('参数 %s 个；分支 %s；私有生成器种子 %s' % ('{:,}'.format(n_par), '无' if ffn is None else '有', gen_seed or '-'), flush=True)

    losses = []
    _te = m.train_epoch

    def _rec(loader):                      # 只记录每轮训练损失，不改训练
        v = _te(loader); losses.append(v); return v
    m.train_epoch = _rec

    t0 = time.time()
    m.fit(dl_train, dl_valid)
    pred, metrics = m.predict(dl_test)
    dt = time.time() - t0
    gate_final = m.get_gate()

    # 逐日指标：按 predict() 的同一切分与同一 calc_ic 在同一份预测上重算；619 天均值必须与 metrics 逐位相等
    sp = DailyBatchSamplerRandom(dl_test, shuffle=False)
    P = np.asarray(pred.values)
    assert P.dtype == np.float32 and len(P) == len(dl_test.get_index())
    days, labs = [], []
    for k, (s, c) in enumerate(zip(sp.daily_index, sp.daily_count)):
        lab = np.asarray(dl_test[np.arange(s, s + c)])[:, -1, -1]
        ic, ric = calc_ic(P[s:s + c], lab)
        days.append((k, str(sp.day_dates[k])[:10], float(ic), float(ric), int(s), int(c)))
        labs.append(lab)
    assert np.mean([x[2] for x in days]) == metrics['IC'] and np.mean([x[3] for x in days]) == metrics['RIC'], \
        '逐日重算与 predict() 不一致'
    keep = [x for x in days if x[1] >= START611]
    assert len(keep) == N611 and keep[0][1] == START611 and keep[0][0] == FIRST_DAY611 \
        and keep[0][4] == FIRST_ROW611[U], (len(keep), keep[0][:2], keep[0][4])
    ic6, ric6 = [x[2] for x in keep], [x[3] for x in keep]
    m611 = dict(IC=np.mean(ic6), ICIR=np.mean(ic6) / np.std(ic6), RIC=np.mean(ric6), RICIR=np.mean(ric6) / np.std(ric6))

    os.makedirs(os.path.join(a.out_dir, 'daily'), exist_ok=True)
    write_atomic_csv(os.path.join(a.out_dir, 'daily', '%s_%d.csv' % (tag, a.seed)), ['tag', 'seed', 'day', 'date', 'IC', 'RIC'],
                     [dict(tag=tag, seed=a.seed, day=x[0], date=x[1], IC=repr(x[2]), RIC=repr(x[3])) for x in days])
    if not a.no_preds:
        pd_dir = os.path.join(a.out_dir, 'preds'); os.makedirs(pd_dir, exist_ok=True)
        cut = np.array([x[4] for x in days] + [days[-1][4] + days[-1][5]], dtype=np.int64)
        dates = np.array([x[1] for x in days])
        tmp = os.path.join(pd_dir, '%s_%d.tmp%d.npz' % (tag, a.seed, os.getpid()))
        np.savez_compressed(tmp, preds=P, cut=cut, dates=dates)
        os.replace(tmp, os.path.join(pd_dir, '%s_%d.npz' % (tag, a.seed)))
        lab_fp = os.path.join(pd_dir, '_labels.npz')
        labels = np.concatenate(labs).astype(np.float32)
        idx = dl_test.get_index()
        lvl = 'instrument' if 'instrument' in idx.names else [n for n in idx.names if n != 'datetime'][0]
        inst = np.asarray(idx.get_level_values(lvl)).astype(str)
        if os.path.exists(lab_fp):
            z = np.load(lab_fp)
            assert np.array_equal(z['labels'], labels, equal_nan=True) and np.array_equal(z['cut'], cut), '标签文件与本次不一致'
        else:
            tmp = os.path.join(pd_dir, '_labels.tmp%d.npz' % os.getpid())
            np.savez_compressed(tmp, labels=labels, cut=cut, dates=dates, inst=inst)
            os.replace(tmp, lab_fp)

    row = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'tag': tag, 'seed': a.seed,
           'universe': U, 'prefix': 'opensource', 'IC': metrics['IC'],
           'ICIR': metrics['ICIR'], 'RankIC': metrics['RIC'], 'RankICIR': metrics['RICIR'],
           'lam': '', 'n_epoch': a.epochs, 'stopped_at_epoch': m.fitted, 'graph_level': '',
           'shuffle_seed': '', 'row_normalize': '', 'self_loop': '', 'lam_trainable': '',
           'graph_mode': '', 'swa_epochs': 0, 'swa_IC': '', 'swa_RankIC': '',
           'time_sec': round(dt, 2), 'weight_file': '%s/%s_%s_%d.pkl' % (a.save_dir, U, tag, a.seed),
           'arch': arch, 'd_feat': d_feat, 'lr': LR,
           'backbone': bb, 'arm': arm, 'extra_ffn': spec['extra_ffn'], 'shared_init': spec['shared_init'],
           'gate_init': a.gate_init if spec['extra_ffn'] else '', 'gate_final': '' if gate_final is None else gate_final,
           'frozen_gate': a.freeze_gate, 'ffn_dropout': m.ffn_dropout if spec['extra_ffn'] else '',
           'branch_gen_seed': gen_seed, 'n_params': n_par, 'n_shared': '' if m.n_shared is None else m.n_shared,
           'train_loss_ep0': losses[0], 'train_loss_last': losses[-1],
           'IC_611': m611['IC'], 'ICIR_611': m611['ICIR'], 'RankIC_611': m611['RIC'], 'RankICIR_611': m611['RICIR'],
           'n_days': len(days), 'n_days_611': len(keep), 'first_day_611': keep[0][1], 'train_days': a.train_days,
           'code_md5': code_md5(), **env_info()}
    write_atomic_csv(res_fp, FIELDS, [row])        # 最后写结果文件：它存在 = 本次运行完整
    print('seed %d  IC %.5f  RankIC %.5f（619 天）| RankIC_611 %.5f | 门控 %s | %.0f 秒' % (
        a.seed, metrics['IC'], metrics['RIC'], m611['RIC'], gate_final, dt), flush=True)


# ====================================================================== 调度
def _quota():
    try:
        q, p = open('/sys/fs/cgroup/cpu.max').read().split()
        return max(1, int(int(q) / int(p)))
    except Exception:
        return os.cpu_count() or 8


def run_jobs(jobs, workers, label, nt_div=None):
    """jobs: [(名字, 命令, 日志路径, 完成标志文件)]。并行跑，返回失败的名字。
    每进程线程数 = 容器配额 // nt_div（默认 = 并行数，同 run_pool.py；复现检验固定按 8 路算，与原基线运行相同）。"""
    NT = str(max(1, _quota() // max(1, nt_div or workers)))
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
               OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
    print('%s：%d 个任务，并行 %d，每进程 %s 线程（容器配额 %d 核）' % (label, len(jobs), workers, NT, _quota()), flush=True)
    todo, running, bad, t0, done = list(jobs), [], [], time.time(), 0
    while todo or running:
        while todo and len(running) < workers:
            name, cmd, logp, flag = todo.pop(0)
            os.makedirs(os.path.dirname(logp) or '.', exist_ok=True)
            log = open(logp, 'w')
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), name, log, flag, time.time()))
            print('[启动] %-34s（在跑 %d）' % (name, len(running)), flush=True)
        time.sleep(5)
        for it in running[:]:
            p, name, log, flag, st = it
            if p.poll() is not None:
                running.remove(it); log.close(); done += 1
                ok = p.returncode == 0 and os.path.exists(flag)
                if not ok:
                    bad.append(name)
                el = time.time() - t0
                print('[%s] %-34s %.0f 秒 | %d/%d | 预计还需 %.1f 小时' % ('完成' if ok else '失败', name, time.time() - st,
                      done, len(jobs), el / done * (len(jobs) - done) / 3600), flush=True)
    return bad


def one_cmd(bb, U, seed, arm, out_dir, save_dir, epochs=EPOCHS, gate=GATE, freeze=False, train_days=0):
    c = [sys.executable, os.path.abspath(__file__), 'one', '--backbone', bb, '--universe', U, '--seed', str(seed),
         '--arm', arm, '--out-dir', out_dir, '--save-dir', save_dir, '--epochs', str(epochs), '--gate-init', repr(gate)]
    return c + (['--freeze-gate'] if freeze else []) + (['--train-days', str(train_days)] if train_days else [])


def load_sd(fp):
    return torch.load(fp, map_location='cpu')


def write_marker(dirp, ok, info):
    os.makedirs(dirp, exist_ok=True)
    for f in ('PASS.json', 'FAIL.json'):
        if os.path.exists(os.path.join(dirp, f)):
            os.replace(os.path.join(dirp, f), os.path.join(dirp, f + '.old%d' % int(time.time())))
    info = dict(info, passed=ok, time=time.strftime('%Y-%m-%d %H:%M:%S'), code_md5=code_md5(), **env_info())
    with open(os.path.join(dirp, 'PASS.json' if ok else 'FAIL.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1, default=str)


# ---------------------------------------------------------------------- check：重训已有基线 seed 0，逐位核对
def cmd_check(a):
    preflight_env()
    U, bbs = a.universe, a.backbones
    out = os.path.join(OUT[U], '_check'); save = os.path.join(out, 'model')
    details, ok_all = {}, True
    for bb in bbs:     # 内嵌参照值与原结果文件（若在）逐位一致
        for cand in ('results_%s/%s_0.csv' % (U, bb), 'backup_server/results_%s/%s_0.csv' % (U, bb)):
            if os.path.exists(cand):
                r = read_row(cand)
                if not all(float(r[k]) == v for k, v in REF[(U, bb)].items()):
                    fail('内嵌参照值与 %s 不一致：%s vs %s' % (cand, {k: r[k] for k in REF[(U, bb)]}, REF[(U, bb)]))
                print('参照值与 %s 逐位一致' % cand, flush=True)
    jobs = [('check %s %s seed 0' % (U, bb), one_cmd(bb, U, 0, 'base', out, save, train_days=a.train_days),
             os.path.join(out, '%s_0.log' % bb), os.path.join(out, '%s_0.csv' % bb))
            for bb in bbs if a.redo or not os.path.exists(os.path.join(out, '%s_0.csv' % bb))]
    bad = run_jobs(jobs, len(jobs), '复现检验 %s' % U, nt_div=8) if jobs else []
    if bad:
        fail('复现检验运行失败：%s（见 %s/*.log）' % (bad, out))
    for bb in bbs:
        r, ref = read_row(os.path.join(out, '%s_0.csv' % bb)), REF[(U, bb)]
        got = {k: float(r[k]) for k in ref}
        eq = {k: got[k] == ref[k] for k in ref}
        same_code = r['code_md5'] == code_md5()
        dd = dict(ref=ref, got=got, equal=eq, diff={k: got[k] - ref[k] for k in ref}, time_sec=r['time_sec'],
                  n_epoch=r['n_epoch'], stopped_at_epoch=r['stopped_at_epoch'], code_md5_same=same_code)
        wcmp = None
        for cand in ('model/%s_%s_0.pkl' % (U, bb), 'backup_server/model/%s_%s_0.pkl' % (U, bb)):
            if os.path.exists(cand):
                A, B = load_sd(os.path.join(save, '%s_%s_0.pkl' % (U, bb))), load_sd(cand)
                wcmp = dict(file=cand, keys_same=list(A) == list(B),
                            n_diff=sum(1 for k in A if k not in B or not torch.equal(A[k], B[k])), n=len(A))
                break
        dd['weights'] = wcmp if wcmp else '未找到原权重（可选核对，未做）'
        ok = all(eq.values()) and same_code and int(r['n_epoch']) == EPOCHS and int(r['stopped_at_epoch']) == EPOCHS - 1 \
            and r['train_days'] == '0' and (wcmp is None or (wcmp['keys_same'] and wcmp['n_diff'] == 0))
        ok_all &= ok
        details[bb] = dd
        print('%s %-15s RankIC 重算 %r / 记录 %r  %s；IC/ICIR/RankICIR %s；权重 %s' % (
            U, bb, got['RankIC'], ref['RankIC'], '逐位相等' if eq['RankIC'] else '**不等**（差 %.3e）' % (got['RankIC'] - ref['RankIC']),
            '全等' if all(eq.values()) else '**有不等** %s' % eq,
            '无原文件' if wcmp is None else ('逐位相同（%d 个张量）' % wcmp['n'] if wcmp['n_diff'] == 0 and wcmp['keys_same'] else '**不同** %s' % wcmp)),
            flush=True)
    write_marker(out, ok_all, dict(universe=U, backbones=bbs, details=details, train_days=a.train_days))
    if not ok_all:
        fail('复现检验不通过（%s/FAIL.json）。这台服务器 / 环境不能逐位复现已有基线，正式运行不得开始。' % out)
    print('\n复现检验通过：%s 上 %s 的 seed 0 与服务器记录逐位相等。标记 %s/PASS.json' % (U, ','.join(bbs), out), flush=True)


# ---------------------------------------------------------------------- preflight：真实入口 1 轮
PRE_VARIANTS = (('base', GATE, False), ('ffn_si', 0.0, True), ('ffn', 0.0, True), ('ffn_si', GATE, False), ('ffn', GATE, False))


def cmd_preflight(a):
    preflight_env()
    U, bbs = a.universe, a.backbones
    out = os.path.join(OUT[U], '_pre'); save = os.path.join(out, 'model')
    jobs = []
    for bb in bbs:
        for arm, g, fr in PRE_VARIANTS:
            t = tag_of(bb, arm, fr)
            if a.redo or not os.path.exists(os.path.join(out, '%s_0.csv' % t)):
                jobs.append(('pre %s %s' % (U, t), one_cmd(bb, U, 0, arm, out, save, epochs=1, gate=g, freeze=fr,
                                                           train_days=a.train_days),
                             os.path.join(out, '%s_0.log' % t), os.path.join(out, '%s_0.csv' % t)))
    bad = run_jobs(jobs, min(max(1, len(jobs)), a.workers), '预检 %s' % U) if jobs else []
    if bad:
        fail('预检运行失败：%s（见 %s/*.log）' % (bad, out))
    FAILS, details = [], {}

    def chk(name, ok, det=''):
        print('  %s %s %s' % ('通过' if ok else '**不通过**', name, det), flush=True)
        if not ok:
            FAILS.append(name)

    for bb in bbs:
        print('--- %s %s（1 轮，seed 0）---' % (U, bb), flush=True)
        T = {v: tag_of(bb, v[0], v[2]) for v in PRE_VARIANTS}
        R = {v: read_row(os.path.join(out, '%s_0.csv' % T[v])) for v in PRE_VARIANTS}
        W = {v: load_sd(os.path.join(save, '%s_%s_0.pkl' % (U, T[v]))) for v in PRE_VARIANTS}
        P = {v: np.load(os.path.join(out, 'preds', '%s_0.npz' % T[v]))['preds'] for v in PRE_VARIANTS}
        L = {v: open(os.path.join(out, '%s_0.log' % T[v]), encoding='utf-8', errors='replace').read() for v in PRE_VARIANTS}
        b, a0, u0, a1, u1 = PRE_VARIANTS
        keys = list(W[b])
        for v in PRE_VARIANTS:
            print('  %-24s 第 0 轮训练损失 %r  RankIC %.6f  门控 %s' % (T[v], float(R[v]['train_loss_ep0']), float(R[v]['RankIC']),
                  R[v]['gate_final'] or '-'), flush=True)
        nd = lambda v: sum(1 for k in keys if not torch.equal(W[v][k], W[b][k]))
        chk('对齐、门控 0：主干权重与基线逐位相同', nd(a0) == 0 and set(W[a0]) - set(W[b]) == {k for k in W[a0] if k.startswith('head.ffn.')},
            '（%d 个张量不同 / %d）' % (nd(a0), len(keys)))
        chk('对齐、门控 0：逐股预测、IC、RankIC、第 0 轮损失与基线逐位相同',
            np.array_equal(P[a0], P[b], equal_nan=True) and all(R[a0][k] == R[b][k] for k in ('IC', 'RankIC', 'train_loss_ep0', 'RankIC_611')))
        chk('不对齐、门控 0：与基线不同', nd(u0) > 0 and not np.array_equal(P[u0], P[b], equal_nan=True), '（%d 个张量不同）' % nd(u0))
        # 2026-10-12 审查修正：门控是 float32，初值 0.1 读回是 0.10000000149011612，与 GATE（Python 0.1）永远不等，
        # 原来的 `!= GATE` 恒为真；改为与 float32 的 0.1 比较，门控真的动过才算通过。
        g32 = float(np.float32(GATE))
        chk('正式两臂与基线不同、门控离开 0.1', nd(a1) > 0 and nd(u1) > 0 and float(R[a1]['gate_final']) != g32
            and float(R[u1]['gate_final']) != g32, '（门控 %s / %s，初值 float32 %r）' % (R[a1]['gate_final'], R[u1]['gate_final'], g32))
        chk('只有对齐臂的日志有 shared_init 提示', all(('shared_init:' in L[v]) == (v[0] == 'ffn_si') for v in PRE_VARIANTS))
        chk('字段：arm / shared_init / 私有种子 / 参数增量 / 1 轮 / 611 天',
            all(R[v]['arm'] == v[0] and R[v]['n_epoch'] == '1' and R[v]['stopped_at_epoch'] == '0' and R[v]['n_days_611'] == str(N611)
                and R[v]['first_day_611'] == START611 for v in PRE_VARIANTS)
            and R[a1]['shared_init'] == 'True' and R[u1]['shared_init'] == 'False'
            and R[a1]['branch_gen_seed'] == str(7919) and R[u1]['branch_gen_seed'] == ''
            and int(R[a1]['n_params']) - int(R[b]['n_params']) == BRANCH_PARAMS == int(R[u1]['n_params']) - int(R[b]['n_params']))
        details[bb] = {T[v]: dict(train_loss_ep0=R[v]['train_loss_ep0'], RankIC=R[v]['RankIC'], gate=R[v]['gate_final'])
                       for v in PRE_VARIANTS}
    ok = not FAILS
    write_marker(out, ok, dict(universe=U, backbones=bbs, fails=FAILS, details=details, train_days=a.train_days))
    if not ok:
        fail('预检不通过：%s（%s/FAIL.json）' % (FAILS, out))
    print('\n预检通过。标记 %s/PASS.json' % out, flush=True)


# ---------------------------------------------------------------------- run：正式运行
def need_marker(dirp, bbs, what):
    fp = os.path.join(dirp, 'PASS.json')
    if not os.path.exists(fp):
        fail('缺少 %s（先跑 %s）' % (fp, what))
    z = json.load(open(fp, encoding='utf-8'))
    if z.get('code_md5') != code_md5():
        fail('%s 之后代码改过（md5 %s → %s），请重跑 %s' % (fp, z.get('code_md5'), code_md5(), what))
    miss = [b for b in bbs if b not in z.get('backbones', [])]
    if miss:
        fail('%s 没覆盖 %s，请带同样的 --backbones 重跑 %s' % (fp, miss, what))
    if z.get('gpu') != env_info()['gpu'] or z.get('torch') != torch.__version__:
        fail('%s 是在另一环境（%s / %s）下通过的' % (fp, z.get('gpu'), z.get('torch')))
    if z.get('train_days', 0) != 0:
        fail('%s 是本机短测（--train-days %s）的标记，不能放行正式运行' % (fp, z.get('train_days')))


def cmd_run(a):
    preflight_env()
    U, bbs, out = a.universe, a.backbones, OUT[a.universe]
    seeds = [int(s) for s in a.seeds.split(',')] if a.seeds else list(SEEDS)
    assert all(s in SEEDS for s in seeds), seeds
    todo = [(bb, arm, s) for s in seeds for bb in bbs for arm in RUN_ARMS
            if not os.path.exists(os.path.join(out, '%s_%d.csv' % (tag_of(bb, arm), s)))]
    tot = len(seeds) * len(bbs) * len(RUN_ARMS)
    proc_h = sum(SEC[(U, bb)] for bb, _, _ in todo) / 3600
    print('%s 换主干：%s × %s × %d 个种子 = %d 次，已完成 %d，待跑 %d；按已有基线耗时估计 %.1f 进程小时，%d 路并行约 %.1f 小时' % (
        U, bbs, list(RUN_ARMS), len(seeds), tot, tot - len(todo), len(todo), proc_h, a.workers, proc_h / a.workers), flush=True)
    if a.dry_run or not todo:
        return
    need_marker(os.path.join(out, '_check'), bbs, 'check --universe %s' % U)
    need_marker(os.path.join(out, '_pre'), bbs, 'preflight --universe %s' % U)
    jobs = [('%s %s seed %d' % (U, tag_of(bb, arm), s), one_cmd(bb, U, s, arm, out, 'model'),
             os.path.join(out, '%s_%d.log' % (tag_of(bb, arm), s)), os.path.join(out, '%s_%d.csv' % (tag_of(bb, arm), s)))
            for bb, arm, s in todo]
    bad = run_jobs(jobs, a.workers, '%s 正式运行' % U)
    print('\n%s 结束：失败 %d 个 %s' % (U, len(bad), bad), flush=True)
    if bad:
        sys.exit(1)


def cmd_status(a):
    for U, out in OUT.items():
        print('== %s（%s）' % (U, out))
        for sub in ('_check', '_pre'):
            st = 'PASS' if os.path.exists(os.path.join(out, sub, 'PASS.json')) else ('FAIL' if os.path.exists(os.path.join(out, sub, 'FAIL.json')) else '-')
            print('   %-7s %s' % (sub, st))
        for bb in BACKBONES:
            for arm in RUN_ARMS:
                t = tag_of(bb, arm)
                n = sum(os.path.exists(os.path.join(out, '%s_%d.csv' % (t, s))) for s in SEEDS)
                if n:
                    print('   %-22s %2d / 16' % (t, n))


def main():
    ap = argparse.ArgumentParser(description='换主干检验对齐构造（见文件开头说明）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    o = sub.add_parser('one', help='单次训练（调度器内部调用；也可手动跑）')
    o.add_argument('--backbone', required=True, choices=list(BACKBONES))
    o.add_argument('--universe', required=True, choices=list(OUT))
    o.add_argument('--seed', type=int, required=True)
    o.add_argument('--arm', required=True, choices=list(ARMS))
    o.add_argument('--out-dir', required=True)
    o.add_argument('--save-dir', default='model')
    o.add_argument('--epochs', type=int, default=EPOCHS)
    o.add_argument('--gate-init', type=float, default=GATE)
    o.add_argument('--freeze-gate', action='store_true', help='检验用：门控固定（须配 --gate-init 0）')
    o.add_argument('--no-preds', action='store_true', help='不存逐股预测')
    o.add_argument('--train-days', type=int, default=0, help='本机短测用：只取训练集前 N 天（0 = 全部，正式运行只能是 0）')
    for name in ('check', 'preflight', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--universe', required=True, choices=list(OUT))
        p.add_argument('--backbones', default=DEFAULT_BB)
        p.add_argument('--workers', type=int, default=8)
        if name in ('check', 'preflight'):
            p.add_argument('--redo', action='store_true', help='忽略已有检验结果重跑')
            p.add_argument('--train-days', type=int, default=0, help='本机短测用（标记会记下，正式运行拒绝）')
        if name == 'run':
            p.add_argument('--seeds', default='')
            p.add_argument('--dry-run', action='store_true')
    sub.add_parser('status')
    a = ap.parse_args()
    if a.cmd != 'one' and a.cmd != 'status':
        a.backbones = [b.strip() for b in a.backbones.split(',') if b.strip()]
        assert a.backbones and all(b in BACKBONES for b in a.backbones), a.backbones
    dict(one=cmd_one, check=cmd_check, preflight=cmd_preflight, run=cmd_run, status=cmd_status)[a.cmd](a)


if __name__ == '__main__':
    main()
