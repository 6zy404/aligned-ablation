"""
MASTER 实验驱动脚本(行业图对照实验版)

与原版 main.py 的差别:
  1. USE_GRAPH 开关 —— False 跑 baseline,True 跑行业图版本
  2. 权重防覆盖   —— 按 tag 分开存,不会盖掉仓库自带的预训练权重
  3. experiments.csv —— 每个种子跑完【立即】追加一行,中途崩了不丢已完成的种子
  4. 消融开关     —— A 随机图 / B λ 冻结 / D 行归一化 / E 自环

全部开关都在下面 CONFIG 区。默认值等价于原始图版本实验。
用法与判定标准见 config.md。
"""

import os
import csv
import argparse
import time
import pickle
import numpy as np

from master import MASTERModel

# ============================ CONFIG ============================
USE_GRAPH = False          # False = baseline, True = 行业图版本
SEEDS = [0, 1, 2, 3, 4]    # 正式实验用 [0, 1, 2, 3, 4]
n_epoch = 40               # 短跑验证时临时改成 2,验证完改回 40

universe = 'csi300'        # ['csi300', 'csi800'] —— 消融 F
prefix = 'opensource'      # ['original', 'opensource']

# ---- 行业图 ----
GRAPH_LEVEL = 1            # 申万一级。消融 C 改成 2
GRAPH_CSV = 'industry_raw.csv'

# ---- 消融开关(默认值 = 原始图版本,改动任一项都要同时改 TAG_SUFFIX) ----
GRAPH_SHUFFLE_SEED = None  # 消融 A:填一个整数 -> 随机图对照(密度与真图完全相同)
GRAPH_ROW_NORMALIZE = False  # 消融 D:每行和归一 -> 偏置按"份额"而非"个数"
GRAPH_SELF_LOOP = False      # 消融 E:股票与自己相连
SWA_EPOCHS = 0             # >0 时对最后 N 轮权重做平均(SWA),同一次运行内额外评测一次
GATE_INIT = 0.1            # gat 模式并联分支的门控初值(0=初始等价原版,但 GAT 首步无梯度)
GRAPH_MODE = 'scalar'      # 'scalar' = 单个全局标量偏置; 'gat' = 并联多头图注意力分支
LAM_INIT = 0.0             # 消融 B:λ 初值(仅 scalar 模式)
LAM_TRAINABLE = True       # 消融 B:False = 冻住 λ,检验"可学性"本身有没有价值
EXTRA_FFN = False          # 纯容量对照:并联一个前馈分支(不带外部信息),用于检验对齐做法的通用性(2026-09-22)
SHARED_INIT = False        # 共享初始化:gat 图模型与同种子原版 MASTER 共享主干初值与随机数流(2026-09-18)
INDUSTRY_EMBED = False     # 行业指示变量分支:最便宜的行业信息注入方式,不用图(2026-09-24)
INDUSTRY_DEMEAN = False    # 行业内去均值输入:158 个个股特征每天在同行业内减均值,架构与原版相同(2026-09-29)
GRAPH_SHUFFLE_MODE = 'daily'   # 随机图对照的置换方式:'daily' 每天重抽 / 'fixed' 固定随机分组(2026-09-24)
ALIGN_MODE = None          # 拆分对齐(2026-10-12):None = 由 SHARED_INIT 决定(原行为);'full' = SHARED_INIT;
                           # 'init' 只对齐初值;'stream' 只对齐随机数流。见 master.py MASTERModel.__init__ 的说明

TAG_SUFFIX = ''            # 消融时填,例如 '_rand' / '_lamfix' / '_L2'
                           # 空串时 tag 就是 base / graph,配对比较脚本认这两个值

EXPERIMENTS_CSV = 'experiments.csv'
# ================================================================

# ---- 命令行覆盖(不传就用上面的默认值) ----
# 六组消融要反复改配置,手工编辑 CONFIG 区最容易改错一个开关而不自知,
# 跑出来的结果是错的却不会报错。用命令行把每组写成一条自解释的命令。
#
#   python main.py --use-graph --seeds 0,1,2,3,4
#   python main.py --use-graph --shuffle-seed 42 --tag-suffix _rand   # 消融 A
#   python main.py --use-graph --no-lam-train --lam-init 0.05 --tag-suffix _lamfix  # 消融 B
#   python main.py --use-graph --level 2 --seeds 0,1,2 --tag-suffix _L2            # 消融 C
#   python main.py --use-graph --row-normalize --seeds 0,1,2 --tag-suffix _rownorm # 消融 D
#   python main.py --use-graph --self-loop --seeds 0,1,2 --tag-suffix _selfloop    # 消融 E
#   python main.py --use-graph --universe csi800 --tag-suffix _csi800              # 消融 F
#   python main.py --use-graph --graph-mode gat --align-mode init --tag-suffix _gat_init_si      # 拆分对齐:只对齐初值(2026-10-12)
#   python main.py --use-graph --graph-mode gat --align-mode stream --tag-suffix _gat_stream_si  # 拆分对齐:只对齐随机数流
_ap = argparse.ArgumentParser(add_help=True)
_ap.add_argument('--use-graph', action='store_true', default=None)
_ap.add_argument('--no-graph', dest='use_graph', action='store_false')
_ap.add_argument('--seeds', type=str, default=None, help='逗号分隔,如 1,2,3,4')
_ap.add_argument('--epochs', type=int, default=None)
_ap.add_argument('--universe', type=str, default=None)
_ap.add_argument('--level', type=int, default=None)
_ap.add_argument('--shuffle-seed', type=int, default=None)
_ap.add_argument('--row-normalize', action='store_true', default=None)
_ap.add_argument('--self-loop', action='store_true', default=None)
_ap.add_argument('--lam-init', type=float, default=None)
_ap.add_argument('--no-lam-train', dest='lam_trainable', action='store_false', default=None)
_ap.add_argument('--graph-mode', type=str, default=None, choices=['scalar','gat'])
_ap.add_argument('--gate-init', type=float, default=None)
_ap.add_argument('--swa', type=int, default=None, help='对最后 N 轮权重做平均')
_ap.add_argument('--no-early-stop', action='store_true')
_ap.add_argument('--out-dir', type=str, default='')
_ap.add_argument('--tag-suffix', type=str, default=None)
_ap.add_argument('--shared-init', action='store_true', default=None)
_ap.add_argument('--extra-ffn', action='store_true', default=None)
_ap.add_argument('--industry-embed', action='store_true', default=None)
_ap.add_argument('--industry-demean', action='store_true', default=None)
_ap.add_argument('--shuffle-mode', type=str, default=None, choices=['daily', 'fixed'])
_ap.add_argument('--align-mode', type=str, default=None, choices=['full', 'init', 'stream'])   # 2026-10-12 拆分对齐
_a = _ap.parse_args()

if _a.use_graph is not None:      USE_GRAPH = _a.use_graph
if _a.seeds is not None:          SEEDS = [int(x) for x in _a.seeds.split(',') if x.strip()]
if _a.epochs is not None:         n_epoch = _a.epochs
if _a.universe is not None:       universe = _a.universe
if _a.level is not None:          GRAPH_LEVEL = _a.level
if _a.shuffle_seed is not None:   GRAPH_SHUFFLE_SEED = _a.shuffle_seed
if _a.row_normalize is not None:  GRAPH_ROW_NORMALIZE = _a.row_normalize
if _a.self_loop is not None:      GRAPH_SELF_LOOP = _a.self_loop
if _a.lam_init is not None:       LAM_INIT = _a.lam_init
if _a.lam_trainable is not None:  LAM_TRAINABLE = _a.lam_trainable
if _a.graph_mode is not None:     GRAPH_MODE = _a.graph_mode
if _a.gate_init is not None:      GATE_INIT = _a.gate_init
if _a.swa is not None:            SWA_EPOCHS = _a.swa
if _a.tag_suffix is not None:     TAG_SUFFIX = _a.tag_suffix
if _a.shared_init is not None:    SHARED_INIT = _a.shared_init
if _a.extra_ffn is not None:      EXTRA_FFN = _a.extra_ffn
if _a.industry_embed is not None: INDUSTRY_EMBED = _a.industry_embed
if _a.industry_demean is not None: INDUSTRY_DEMEAN = _a.industry_demean
if _a.shuffle_mode is not None:   GRAPH_SHUFFLE_MODE = _a.shuffle_mode
if _a.align_mode is not None:     ALIGN_MODE = _a.align_mode

# 护栏:改了消融开关却没改 tag,会让不同实验混进同一个 tag,
# 配对比较就会拿错误的两组相减 —— 而且不会报错。
_ablated = (GRAPH_SHUFFLE_SEED is not None or GRAPH_ROW_NORMALIZE or GRAPH_SELF_LOOP
            or not LAM_TRAINABLE or LAM_INIT != 0.0 or GRAPH_LEVEL != 1
            or GRAPH_MODE != 'scalar' or universe != 'csi300' or SHARED_INIT or EXTRA_FFN
            or GRAPH_SHUFFLE_MODE != 'daily' or ALIGN_MODE is not None)
if USE_GRAPH and _ablated and not TAG_SUFFIX:
    raise SystemExit('改了消融开关但 TAG_SUFFIX 为空。请加 --tag-suffix,'
                     '否则消融结果会和主实验混在同一个 tag 下。')
if (INDUSTRY_EMBED or INDUSTRY_DEMEAN) and not TAG_SUFFIX:
    raise SystemExit('--industry-embed / --industry-demean 必须配 --tag-suffix，否则会和 base 混在同一个 tag 下。')
if GRAPH_SHUFFLE_MODE != 'daily' and GRAPH_SHUFFLE_SEED is None:
    raise SystemExit('--shuffle-mode fixed 需要同时给 --shuffle-seed。')
# 2026-10-12 拆分对齐:--shared-init 即 --align-mode full,不能与 init / stream 同时给;
# init / stream 的 tag 必须带模式名,免得与完整对齐(_si)的结果混在一起。
if SHARED_INIT and ALIGN_MODE not in (None, 'full'):
    raise SystemExit('--shared-init 即 --align-mode full,不能与 --align-mode %s 同时给。' % ALIGN_MODE)
if ALIGN_MODE in ('init', 'stream') and ALIGN_MODE not in TAG_SUFFIX:
    raise SystemExit('--align-mode %s 的 --tag-suffix 必须含 %r。' % (ALIGN_MODE, ALIGN_MODE))
# 2026-10-12 审查补充：上面 _ablated 的护栏只在 --use-graph 时生效；--extra-ffn --align-mode full 不带后缀时 TAG 会是 base，
# 权重会写到 model/{universe}_opensource_base_{seed}.pkl。给了 --align-mode 就一律要求后缀。
# 2026-10-12 同理补上 --extra-ffn / --shared-init 不带 --use-graph 的情形（旧缺口；run_E.py 都带后缀，不受影响）。
if (ALIGN_MODE is not None or EXTRA_FFN or SHARED_INIT) and not TAG_SUFFIX:
    raise SystemExit('--align-mode / --extra-ffn / --shared-init 必须配 --tag-suffix，否则会和 base / graph 混在同一个 tag 下。')

TAG = ('graph' if USE_GRAPH else 'base') + TAG_SUFFIX

# 防覆盖:仓库自带的预训练权重叫 {universe}_{prefix}_{seed}.pkl。
# 训练产物一律带上 TAG,base / graph / 各消融组也因此各存各的,互不覆盖。
SAVE_PREFIX = f'{universe}_{prefix}_{TAG}'
assert TAG in SAVE_PREFIX, '权重名必须带 tag,否则会盖掉预训练权重'

if universe == 'csi300':
    beta = 5
elif universe == 'csi800':
    beta = 2

# ---------------------------------------------------------------- 数据
train_data_dir = os.path.join('data', prefix)
predict_data_dir = os.path.join('data', 'opensource')

with open(os.path.join(train_data_dir, f'{universe}_dl_train.pkl'), 'rb') as f:
    dl_train = pickle.load(f)
with open(os.path.join(predict_data_dir, f'{universe}_dl_valid.pkl'), 'rb') as f:
    dl_valid = pickle.load(f)
with open(os.path.join(predict_data_dir, f'{universe}_dl_test.pkl'), 'rb') as f:
    dl_test = pickle.load(f)

print('Data Loaded.')

# ---------------------------------------------------------------- 超参
d_feat = 158
d_model = 256
t_nhead = 4
s_nhead = 2
dropout = 0.5
gate_input_start_index = 158
gate_input_end_index = 221

lr = 1e-5
GPU = 0
train_stop_loss_thred = 0.95
if _a.no_early_stop: train_stop_loss_thred = -1.0   # 跑满 n_epoch,方差谱用统一协议

# ---------------------------------------------------------------- 行业图
industry_graph = None
graph_kwargs = {}
if USE_GRAPH or INDUSTRY_EMBED or INDUSTRY_DEMEAN:
    from industry_graph import IndustryGraph
    industry_graph = IndustryGraph(GRAPH_CSV, level=GRAPH_LEVEL,
                                   shuffle_seed=GRAPH_SHUFFLE_SEED if USE_GRAPH else None,
                                   shuffle_mode=GRAPH_SHUFFLE_MODE)
    graph_kwargs = dict(row_normalize=GRAPH_ROW_NORMALIZE,
                        self_loop=GRAPH_SELF_LOOP) if USE_GRAPH else {}
    print(f'IndustryGraph level={GRAPH_LEVEL} shuffle={GRAPH_SHUFFLE_SEED} shuffle_mode={GRAPH_SHUFFLE_MODE} '
          f'row_norm={GRAPH_ROW_NORMALIZE} self_loop={GRAPH_SELF_LOOP} '
          f'mode={GRAPH_MODE} lam_init={LAM_INIT} lam_trainable={LAM_TRAINABLE} shared_init={SHARED_INIT} '
          f'industry_embed={INDUSTRY_EMBED} industry_demean={INDUSTRY_DEMEAN} n_industries={industry_graph.n_industries}')

print(f'=== run tag={TAG}  seeds={SEEDS}  n_epoch={n_epoch}  extra_ffn={EXTRA_FFN}  shared_init={SHARED_INIT}  industry_embed={INDUSTRY_EMBED}  industry_demean={INDUSTRY_DEMEAN}  shuffle_mode={GRAPH_SHUFFLE_MODE} ===', flush=True)
if ALIGN_MODE is not None:   # 2026-10-12：只在给了 --align-mode 时多打一行，原有日志不变
    print(f'=== align_mode={ALIGN_MODE} ===', flush=True)

FIELDS = ['timestamp', 'tag', 'seed', 'universe', 'prefix',
          'IC', 'ICIR', 'RankIC', 'RankICIR', 'lam',
          'n_epoch', 'stopped_at_epoch', 'graph_level', 'shuffle_seed',
          'row_normalize', 'self_loop', 'lam_trainable', 'graph_mode',
          'swa_epochs', 'swa_IC', 'swa_RankIC',
          'time_sec', 'weight_file']


def append_row(row):
    if _a.out_dir:
        os.makedirs(_a.out_dir, exist_ok=True)
        fp = os.path.join(_a.out_dir, '%s_%s.csv' % (row['tag'], row['seed']))
        with open(fp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerow(row)
        return
    """
    每个种子跑完立刻落盘 —— 长跑中途崩了不会丢掉已完成的种子。

    如果已有文件的表头比 FIELDS 少(早期版本写的 15 列),先原地升级:
    补齐缺列为空值再追加。否则 DictWriter 会按新列数写,导致整个文件串列。
    """
    if os.path.exists(EXPERIMENTS_CSV):
        with open(EXPERIMENTS_CSV, newline='', encoding='utf-8') as f:
            rd = csv.DictReader(f)
            old_fields = rd.fieldnames or []
            old_rows = list(rd)
        if old_fields != FIELDS:
            with open(EXPERIMENTS_CSV, 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                for r in old_rows:
                    w.writerow({k: r.get(k, '') for k in FIELDS})
            print(f'  [experiments.csv] 表头 {len(old_fields)} 列 -> {len(FIELDS)} 列,'
                  f'{len(old_rows)} 行已补齐')
    write_header = not os.path.exists(EXPERIMENTS_CSV)
    with open(EXPERIMENTS_CSV, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- 训练
ic, icir, ric, ricir = [], [], [], []

for seed in SEEDS:
    model = MASTERModel(
        d_feat=d_feat, d_model=d_model, t_nhead=t_nhead, s_nhead=s_nhead,
        T_dropout_rate=dropout, S_dropout_rate=dropout,
        beta=beta,
        gate_input_end_index=gate_input_end_index,
        gate_input_start_index=gate_input_start_index,
        n_epochs=n_epoch, lr=lr, GPU=GPU, seed=seed,
        train_stop_loss_thred=train_stop_loss_thred,
        save_path='model', save_prefix=SAVE_PREFIX,
        use_graph=USE_GRAPH,
        lam_init=LAM_INIT, lam_trainable=LAM_TRAINABLE, graph_mode=GRAPH_MODE, gate_init=GATE_INIT,
        shared_init=SHARED_INIT, extra_ffn=EXTRA_FFN, industry_embed=INDUSTRY_EMBED, industry_demean=INDUSTRY_DEMEAN,
        align_mode=ALIGN_MODE,
        industry_graph=industry_graph,
        graph_kwargs=graph_kwargs,
        swa_epochs=SWA_EPOCHS,
    )

    start = time.time()
    model.fit(dl_train, dl_valid)
    print('Model Trained.', flush=True)

    predictions, metrics = model.predict(dl_test)
    running_time = time.time() - start

    lam = model.get_lam() if hasattr(model, 'get_lam') else None

    # SWA:在同一次运行内再评一次平均权重 —— 与最终权重严格配对,不含种子噪声
    swa_ic = swa_ric = ''
    if SWA_EPOCHS > 0 and getattr(model, 'swa_state', None) is not None:
        orig = model.use_swa()
        _, sm = model.predict(dl_test)
        swa_ic, swa_ric = sm['IC'], sm['RIC']
        print('SWA(%d 轮平均): IC %.5f  RankIC %.5f   (最终权重 %.5f / %.5f)'
              % (SWA_EPOCHS, swa_ic, swa_ric, metrics['IC'], metrics['RIC']), flush=True)
        model.model.load_state_dict(orig)

    print('Seed: {:d} time cost : {:.2f} sec'.format(seed, running_time))
    print(metrics, 'lam:', lam, flush=True)

    ic.append(metrics['IC'])
    icir.append(metrics['ICIR'])
    ric.append(metrics['RIC'])
    ricir.append(metrics['RICIR'])

    append_row({
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tag': TAG,
        'seed': seed,
        'universe': universe,
        'prefix': prefix,
        'IC': metrics['IC'],
        'ICIR': metrics['ICIR'],
        'RankIC': metrics['RIC'],
        'RankICIR': metrics['RICIR'],
        'lam': '' if lam is None else lam,
        'n_epoch': n_epoch,
        'stopped_at_epoch': model.fitted,
        'graph_level': GRAPH_LEVEL if USE_GRAPH else '',
        'shuffle_seed': '' if not USE_GRAPH else ('' if GRAPH_SHUFFLE_SEED is None else GRAPH_SHUFFLE_SEED),
        'row_normalize': GRAPH_ROW_NORMALIZE if USE_GRAPH else '',
        'self_loop': GRAPH_SELF_LOOP if USE_GRAPH else '',
        'lam_trainable': LAM_TRAINABLE if USE_GRAPH else '',
        'graph_mode': GRAPH_MODE if USE_GRAPH else '',
        'swa_epochs': SWA_EPOCHS,
        'swa_IC': swa_ic,
        'swa_RankIC': swa_ric,
        'time_sec': round(running_time, 2),
        'weight_file': f'model/{SAVE_PREFIX}_{seed}.pkl',
    })
    print(f'-> appended to {EXPERIMENTS_CSV}', flush=True)

# ---------------------------------------------------------------- 汇总
print('IC: {:.4f} pm {:.4f}'.format(np.mean(ic), np.std(ic)))
print('ICIR: {:.4f} pm {:.4f}'.format(np.mean(icir), np.std(icir)))
print('RIC: {:.4f} pm {:.4f}'.format(np.mean(ric), np.std(ric)))
print('RICIR: {:.4f} pm {:.4f}'.format(np.mean(ricir), np.std(ricir)))
