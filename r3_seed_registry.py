"""种子用途登记表（2026-10-12 新增；复核回复第 12 条「种子用途登记表」，支撑第 6 条「设计阶段种子重叠」的披露）。只用 CPU，只读输入。
目的：把项目里每一批训练（交接前 CPU、旧协议设计阶段、统一协议正式实验、本机补充与检验、1 轮预检、假数据自测）登记成一行：
  用途、协议（轮数 / 早停 / 学习率）、股票池、种子、时间、硬件、权重与结果位置、决策当时所用的数据窗口、
  性质（设计 / 正式 / 检查 / 预检 / 作废）与它影响的决策，并逐批算出与设计阶段种子的重叠。
  文字栏（用途、决策、出处）在下方 BATCHES 中手写，依据 config.md 第八至十八节、数字台账、审计清单与各脚本文档串；
  能从文件读出的栏（记录条数、种子、时间、n_epoch、stopped_at_epoch、lr、权重是否存在）一律由本脚本读出，
  并与手写的「声明种子」核对，不一致即报错退出。
另做 17 项核对（见输出 C1–C17；C17 为 2026-10-13 新增）：统一协议 25 轮跑满、同机同种子逐位复现、学习率试跑与正式 seed 0 的关系、
  探针第 24 轮与本机 25 轮 seed 0 的关系、旧协议权重缺失与同名文件、种子 16–31 是否用过等。
输入：experiments.csv；backup_server/results_*/*.csv（含 results_F_invalid_*、results_Bpre、results_Fpre、pre800/）；
  results_seedchk/*.csv；seedchk_seeds.txt；backup_server/logs/*（只读文本）；probe_stopping.json；
  test_bitwise_25_output.txt、test_hw_output.txt、leak_test_output.txt、test_shared_init_output.txt；
  model/*.pkl、backup_server/model/*.pkl、preSI/*.pkl（只看是否存在与修改时间，不加载）。
窗口：本脚本不算任何测试指标，只比较结果文件里记录的数值（训练时写下的 619 天值）。登记表「决策所用数据窗口」一栏
  写的是当时的计分口径：2026-10-10 之前一律为全部打分日（测试 619 天 2020-06-17..2022-12-30，验证 67 天）。
输出：seed_registry.csv（MASTER/ 下，utf-8-sig，每批一行）；r3_out/seed_registry_output.txt（核对记录，每次运行重写）。
用法（在 MASTER/ 下）：PYTHONIOENCODING=utf-8 python r3_seed_registry.py
2026-10-13 补登服务器补实验（回复意见第 4、5 条；补实验分析计划.md）：新增 5 批 V02、V03（逐位复现门）、P09（换主干 1 轮预检）、
  U12（实验 4 拆分对齐 init / stream，种子 0–15）、U13（实验 5 换主干 64 + 64 次），排在原 50 批之后；新增核对 C17。
  新输入（只读）：results_SPLIT300/（含 _check/、CODE.json、model/）、results_BB/results_BB{300,800}/（含 _check/、_pre/、daily/、preds/）、
  results_BB/model/、results_BB/*.log；这些目录不在 backup_server/ 下，C1、C12、C15 的扫描范围不变（C1 仍只管 backup_server/），
  新目录由 C17 单独核对（每个 tag 的种子恰为 0–15 或 0、轮数、权重、日志、GPU、私有生成器种子 s + 7919）。
  res_rows 跳过 *_daily.csv（results_SPLIT300/ 里逐日文件与结果文件同目录；backup_server/results_* 中没有这类文件，原 50 批不受影响）。
  新批次的「时间来源与说明」另记首个任务开始时间（timestamp − time_sec 推算）与进程小时（tstart=True 的批次才有）。
"""
import os, re, glob, csv, datetime
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
os.makedirs('r3_out', exist_ok=True)
OUT = open(os.path.join('r3_out', 'seed_registry_output.txt'), 'w', encoding='utf-8')


def say(s=''):
    print(s, flush=True)
    OUT.write(s + '\n'); OUT.flush()


def mtime(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime('%Y-%m-%d %H:%M')


def rng_str(seeds):
    """把种子列表压成「0–4,7,90」的形式。"""
    s = sorted(set(int(x) for x in seeds))
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if j == i else ('%d,%d' % (s[i], s[j]) if j == i + 1 else '%d–%d' % (s[i], s[j])))
        i = j + 1
    return ','.join(out)


# ------------------------------------------------------------------ 读记录
EXP = pd.read_csv('experiments.csv', float_precision='round_trip')
assert len(EXP) == 180 and len(EXP.columns) == 23, (len(EXP), len(EXP.columns))


def exp_rows(tags, n_epoch=None, universe='csi300'):
    e = EXP[EXP.tag.isin(tags) & (EXP.universe == universe)]
    if n_epoch is not None:
        e = e[e.n_epoch.isin(n_epoch if isinstance(n_epoch, list) else [n_epoch])]
    return e


def res_rows(folder, tags=None):
    # 2026-10-13：跳过逐日文件 *_daily.csv（results_SPLIT300/ 中与结果文件同目录）；backup_server/results_* 与 results_seedchk/ 中没有这类文件
    fs = sorted(f for f in glob.glob(os.path.join(folder, '*.csv')) if not f.endswith('_daily.csv'))
    assert fs, folder
    d = pd.concat([pd.read_csv(f, float_precision='round_trip').assign(_file=os.path.basename(f)) for f in fs], ignore_index=True)
    if tags is not None:
        d = d[d.tag.isin(tags)]
    return d


SEEDCHK = [int(s) for s in open('seedchk_seeds.txt').read().split()]
assert SEEDCHK == [int(s) for s in np.random.default_rng(20260910).integers(1000, 2**31 - 1, 8)], 'seedchk_seeds.txt 与生成器不符'
S16 = list(range(16))

# 设计阶段之前 / 之后的分界：第一条统一协议记录（results_csi300 最早时间戳）
U_START = res_rows('backup_server/results_csi300').timestamp.min()

M = 'MASTER/model/'            # 旧协议与本机权重目录（相对 MASTER/ 即 model/）
B = 'backup_server/model/'     # 服务器权重目录
HW_LOCAL = '本机 RTX 5060 Ti 8GB（config.md 第七节）'
HW_SRV1 = '服务器第一台（GPU 容器；日志未记 GPU 型号，型号依据租用记录为 RTX 5090，台账 #31）'
HW_SRV = ('服务器（GPU 容器；各批日志未记 GPU 型号。logs/setup2.log 记第二台为 RTX 5090；'
          '服务器上门控为 0 的第 0 轮损失 1.038282 与第一台 results_csi300/base_0.log 逐位相同，本机为 1.038406）')
W619 = '测试集全部打分日 619 天（2020-06-17..2022-12-30），当时未区分声明测试段'
W619F = '训练时记录 619 天；设计判断（如有）用 619 天；论文数字 611 天由预测库重算（台账文首）'
OLD = '旧协议：训练损失 ≤0.95 即停（阈值早停），上限 40 轮'
# 2026-10-13：服务器补实验（V02、V03、P09、U12、U13）。GPU 与 torch 由 C17 从 PASS 文件、结果文件 gpu 列与任务日志读出并断言
HW_SRV13 = ('服务器（GPU 容器，2026-10-13；_check/PASS、PASS.json、结果文件 gpu 列与各任务日志记 NVIDIA GeForce RTX 5090、'
            'torch 2.9.1+cu128，见 C17）')
W619N = ('训练时记录 619 天（结果文件 IC / RankIC 列）与 611 天（逐日文件；换主干另有 RankIC_611 列）；'
         '分析按 补实验分析计划.md 用 611 天')
GEN_OFFSET = 7919   # 分支 dropout 私有生成器种子 = s + 7919（master.py _private_branch_dropout；baselines.py BRANCH_GEN_OFFSET）

# 每批：id, stage, purpose, proto, univ, cfg, seeds(声明), src, hw, wt, out, win, kind, dec, refs, note
#   src = ('exp', tags, n_epoch[, universe]) | ('res', folder, tags) | ('files', [路径]) | ('none', 说明)
BATCHES = [
    dict(id='H00', stage='交接前', purpose='交接前在 CPU 机器上训练原版 MASTER，作为换到 GPU 后的对表基准',
         proto='作者原协议（训练损失 ≤0.95 停，停在第 25 轮索引），lr 1e-5', univ='csi300', cfg='MASTER',
         seeds=[0], src=('none', '2026-09-03 之前（交接前）；只见 config.md 4.1–4.2 的转述，无结果文件'),
         hw='CPU 机器（交接前，31,265 秒/种子）', wt='无（未随交接保存）', out='无；数字见 config.md 4.1–4.2',
         win='测试集（作者 performance.xlsx 对表）', kind='检查',
         dec='无设计决策；只作为 GPU 环境对表的参照（O01）', refs='config.md 4.1、4.2',
         note='种子 0 是从 config.md 4.2「seed 0 对表」「停止轮次 epoch 25，与 CPU 机器一致」推断的'),
    dict(id='S01', stage='代码自测', purpose='假数据自测：图开关关闭时与原版逐位相同、GAT 分支、order_seed 拆分、基线网络形状',
         proto='假数据，1–3 轮，CPU（GPU=None）', univ='无（随机造数）',
         cfg='test_regression / test_graph / test_gat / test_order_seed / test_baselines', seeds=[0],
         src=('files', ['test_regression.py', 'test_graph.py', 'test_gat.py', 'test_order_seed.py', 'test_baselines.py']),
         hw='CPU', wt='无', out='标准输出（未存文件）', win='无（不碰真实数据）', kind='检查',
         dec='门控初值 0.1：test_gat.py 发现门控取 0 时 GAT 参数第一步梯度恒为 0（config.md 第十三节「实现」、台账 #66）；'
             'test_gat.py 修改时间 2026-09-06 12:19，早于第一次真实数据 GAT 运行（O06，12:25）',
         refs='config.md 3.1、第十三节；台账 #66', note='模型种子 0；造数种子 7、8、1 等，torch/numpy 种子 42、3 等，均只作用于假数据'),
    dict(id='O01', stage='旧协议设计阶段', purpose='GPU 环境对表：原版 MASTER seed 0 对作者 performance.xlsx（IC +1.1%）',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='base', seeds=[0], src=('exp', ['base'], 40, 'csi300', [0]),
         hw=HW_LOCAL, wt=M + 'csi300_opensource_base_0.pkl', out='experiments.csv 第 2 行', win=W619 + '；作者 performance.xlsx',
         kind='设计', dec='环境可比，开始正式比较；它也是 O03/O07 中 base 的 seed 0', refs='config.md 4.2、第八节',
         note='同一种子、同一 lr 的统一协议 MASTER seed 0 在本机重训见 L05'),
    dict(id='O02', stage='旧协议设计阶段', purpose='标量 λ 图版本短跑：确认梯度通到 λ（λ 0 → 0.0018）',
         proto='2 轮短跑，lr 1e-5', univ='csi300', cfg='graph（标量 λ）', seeds=[0], src=('exp', ['graph'], 2),
         hw=HW_LOCAL, wt='已被 O03 的 graph_0 覆盖', out='experiments.csv', win=W619, kind='检查',
         dec='放行 O03', refs='config.md 第五节、第八节', note=''),
    dict(id='O03', stage='旧协议设计阶段', purpose='标量 λ 行业先验主实验：base seeds 1–4 补齐 + graph seeds 0–4',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='base（1–4）、graph（0–4）', seeds=list(range(5)),
         src=('exp', ['base', 'graph'], 40, 'csi300', {'base': [1, 2, 3, 4], 'graph': list(range(5))}),
         hw=HW_LOCAL, wt=M + 'csi300_opensource_{base,graph}_{s}.pkl', out='experiments.csv', win=W619, kind='设计',
         dec='标量注入无可检出增益（+0.00008，3/5）→ 做随机图对照（O04）；随后文献检索（LSR-IGRU）提出「容量不足」假设 H2 → 改用 GAT 分支。'
             '图分支的架构在此（及 O04）之后、任何 GAT 运行之前定下',
         refs='台账 #5；config.md 第九、十二、十三节；论文 sec_limitations.tex:33–37', note='base seed 0 来自 O01'),
    dict(id='O04', stage='旧协议设计阶段', purpose='标量 λ 随机图对照（行业标签打乱，打乱种子 42）',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='graph_rand（shuffle 42）', seeds=list(range(5)),
         src=('exp', ['graph_rand'], 40), hw=HW_LOCAL, wt=M + 'csi300_opensource_graph_rand_{s}.pkl',
         out='experiments.csv', win=W619, kind='设计',
         dec='λ 只对真实行业结构收敛到负值（机制）；与 O03 一起引出 H1/H2 与 GAT', refs='config.md 第十节', note=''),
    dict(id='O05', stage='旧协议设计阶段', purpose='停止准则探针：MASTER seed 0 训练 40 轮，每轮在验证集和测试集上各评一次',
         proto='40 轮（阈值不起作用，逐轮记录），lr 1e-5；不存权重', univ='csi300', cfg='base（PROBE）', seeds=[0],
         src=('files', ['probe_stopping.py', 'probe_stopping.json']), hw=HW_LOCAL, wt='无（不存权重）',
         out='probe_stopping.json（40 轮逐轮 train_loss、valid/test IC 与 RankIC）', win=W619 + '；验证集 67 天',
         kind='设计', dec='验证集早停会变差、测试集无过拟合 → 不用验证集选轮，沿用作者训练损失准则；统一协议固定 25 轮'
             '（作者准则在 seed 0 上于第 26 轮触发，论文 sec_setup.tex:107–110「one epoch shorter」）。'
             '论文局限已披露「协议定下前看过一个 MASTER 种子的逐轮测试曲线」',
         refs='config.md 第十一节；台账 #12（不进论文）、#47(c)；论文 sec_limitations.tex:49–51、sec_setup.tex:53、:107–110',
         note='第 24 轮测试 RankIC 与本机统一协议 25 轮 seed 0（L05）逐位一致到 6 位（见核对 C8）；611 天数字来自 L11 重跑'),
    dict(id='O06', stage='旧协议设计阶段', purpose='GAT 短跑（seed 0，2 轮）与标量 / GAT 测速（seed 99，各 2 轮）',
         proto='2 轮短跑，lr 1e-5', univ='csi300', cfg='graph_gat、graph_timing', seeds=[0, 99],
         src=('exp', ['graph_gat', 'graph_timing'], 2), hw=HW_LOCAL + '；12:25 那次后台在跑游戏，测速作废', wt='无（被覆盖或未保存）',
         out='experiments.csv', win=W619, kind='检查', dec='放行 O07；「GAT 慢 3.3 倍」的测速作废，受控重测只慢 5%',
         refs='config.md 第十三节「一处被推翻的测量」', note=''),
    dict(id='O07', stage='旧协议设计阶段', purpose='GAT 分支 seeds 0–4（门控初值 0.1，与原注意力并联）',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='graph_gat', seeds=list(range(5)), src=('exp', ['graph_gat'], 40, 'csi300', list(range(5))),
         hw=HW_LOCAL, wt=M + 'csi300_opensource_graph_gat_{s}.pkl', out='experiments.csv', win=W619, kind='设计',
         dec='+0.00522（3/5，配对 t p=0.158）；按功效计算（n=5 功效 18%，n=16 为 80%）定下种子数 16，补跑 seeds 5–15（O08）。'
             '此后 GAT 架构与种子数不再改动',
         refs='config.md 第十三节；台账 #6、#73；论文 sec_limitations.tex:33–39', note=''),
    dict(id='O08', stage='旧协议设计阶段', purpose='base 与 GAT 按种子交替补跑 seeds 5–15',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='base、graph_gat', seeds=list(range(5, 16)),
         src=('exp', ['base', 'graph_gat'], 40, 'csi300', list(range(5, 16))),
         hw=HW_LOCAL, wt=M + 'csi300_opensource_{base,graph_gat}_{s}.pkl', out='experiments.csv', win=W619, kind='设计',
         dec='GAT n=16：+0.00233（8/16，p=0.147）→ 当时判为「n=5 的假信号」，GAT 作为小样本假信号案例（#9），'
             '之后在统一协议下重跑（U04，审计清单 #24）。没有用于选架构（架构在 O07 之前已定）',
         refs='config.md 第十四节；台账 #6、#9、#73；论文 sec_limitations.tex:38–39、:59–60',
         note='这 11 个种子的旧协议结果在正式实验之前已在同一测试窗口上看过'),
    dict(id='O09', stage='旧协议设计阶段', purpose='GAT 随机图对照 seeds 0–9（打乱种子 42）',
         proto=OLD + '，lr 1e-5', univ='csi300', cfg='graph_gat_rand（shuffle 42）', seeds=list(range(10)),
         src=('exp', ['graph_gat_rand'], 40), hw=HW_LOCAL, wt=M + 'csi300_opensource_graph_gat_rand_{s}.pkl',
         out='experiments.csv', win=W619, kind='设计（结论已作废）',
         dec='当时结论「真图与随机图相同、H1 成立」——比较的是不同种子集合，2026-09-11 作废；统一协议重跑见 U05',
         refs='config.md 第十四节（含 09-11 更正）；台账 #7（❌）、#26', note=''),
    dict(id='O10', stage='旧协议设计阶段', purpose='SWA（最后 10 轮权重平均）seeds 0–15，同一次运行内先评最终权重、再评 SWA 权重',
         proto=OLD + '，lr 1e-5，swa_epochs 10', univ='csi300', cfg='base_swa', seeds=S16, src=('exp', ['base_swa'], 40),
         hw=HW_LOCAL, wt=M + 'csi300_opensource_base_swa_{s}.pkl（保存的是哪组权重未记录）', out='experiments.csv',
         win=W619, kind='设计', dec='SWA +0.00099（p=0.105）→ 小样本假信号案例（#9）；统一协议重跑见 U04',
         refs='config.md 第十五、十七节；台账 #8、#9', note=''),
    dict(id='O11', stage='旧协议设计阶段', purpose='基线编码器脚本冒烟（gru158，3 轮，两次）',
         proto='3 轮，lr 未记（run_arch.py 默认 1e-3）', univ='csi300', cfg='gru158_lrtest', seeds=[90],
         src=('exp', ['gru158_lrtest'], 3), hw=HW_LOCAL, wt='无（文件不存在）', out='experiments.csv', win=W619,
         kind='检查', dec='放行 O12', refs='—', note=''),
    dict(id='O12', stage='旧协议设计阶段', purpose='旧协议基线方差谱：GRU / LSTM / Transformer × 158 / 221 维',
         proto='阈值早停（≤0.95），上限 40 轮，lr 1e-3（run_spectrum.py 第 10 行）', univ='csi300',
         cfg='gru158、gru221、lstm158、lstm221、transformer158、transformer221', seeds=S16,
         src=('exp', ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221'], 40),
         hw=HW_LOCAL, wt=M + 'csi300_{gru,lstm}{158,221}_{s}.pkl（transformer 的 32 个文件不存在）', out='experiments.csv',
         win=W619, kind='设计（结论已作废）',
         dec='GRU/LSTM 只训到第 2–4 轮索引、Transformer 跑满 40 轮 → 「输入维度三架构全显著」与旧方差谱作废，改用统一协议（同 lr、固定轮数、不早停）',
         refs='台账「已作废」表；审计清单 #20', note=''),
    dict(id='O13', stage='旧协议设计阶段', purpose='GRU（221 维）在 lr 1e-3（推定）下训练 10 / 20 / 40 轮的比较',
         proto='不早停，10 / 20 / 40 轮；lr 未记，按 run_arch.py 默认推定 1e-3', univ='csi300', cfg='gru221_ep10 / ep20 / ep40',
         seeds=[0], src=('exp', ['gru221_ep10', 'gru221_ep20', 'gru221_ep40'], [10, 20, 40]), hw=HW_LOCAL, wt='无（文件不存在）',
         out='experiments.csv 第 172–174 行', win=W619, kind='设计', dec='轮数与学习率的选择（与 O14 一起）',
         refs='台账 #66；论文 sec_setup.tex:111–113', note='lr=1e-3 为推定，非直接记录（台账 #66）'),
    dict(id='O14', stage='旧协议设计阶段', purpose='学习率比较 lr_test.sh：GRU / LSTM / Transformer（221 维）× lr 1e-5 / 1e-4',
         proto='固定 25 轮不早停', univ='csi300', cfg='{gru,lstm,transformer}221_lr1e-5 / _lr1e-4', seeds=[0],
         src=('exp', ['gru221_lr1e-5', 'lstm221_lr1e-5', 'transformer221_lr1e-5', 'gru221_lr1e-4', 'lstm221_lr1e-4',
                      'transformer221_lr1e-4'], 25), hw=HW_LOCAL, wt='无（文件不存在）', out='experiments.csv 第 175–180 行',
         win=W619, kind='设计', dec='三种基线 lr 定为 1e-5、统一协议 25 轮；lr=1e-5 的三次试跑与正式 seed 0 同设置（见核对 C7）',
         refs='台账 #66；审计清单 #55 #56；论文 sec_setup.tex:111–113、sec_limitations.tex:48–49', note=''),
    dict(id='O15', stage='旧协议设计阶段', purpose='MASTER 在 CSI800 上能否跑通（1 轮冒烟）',
         proto='1 轮', univ='csi800', cfg='base', seeds=[999], src=('exp', ['base'], 1, 'csi800'), hw=HW_LOCAL,
         wt='无（已删）', out='experiments.csv 末行；2026-09-10 另一次 1 轮试跑（RankIC 0.0397，62 秒）只见审计清单「新」行，种子与结果文件未保存',
         win=W619, kind='检查', dec='放行 CSI800 正式批次（U02）', refs='审计清单「新」行', note=''),
    dict(id='V01', stage='统一协议检查', purpose='种子是否真的控制随机性：gru221 seed 5 跑两次、seed 6 跑一次',
         proto='2 轮，lr 1e-5，不早停（v01_seed.py）', univ='csi300', cfg='gru221', seeds=[5, 6],
         src=('text', '2026-09-10', '2026-09-10', ['v01_seed.py']), hw='服务器（2026-09-10）', wt='无（脚本结束时删除）',
         out='无文件（脚本删除输出目录；数字只见台账 #14、审计清单 #1）', win=W619, kind='检查（进论文）',
         dec='同机同种子逐位可复现 → 同种子配对成立', refs='台账 #14；审计清单 #1；论文 sec_setup.tex:119–120',
         note='同机逐位复现另有落盘证据：U04 的 base_swa 16 个种子最终权重成绩与 U01 base 逐位相同（核对 C3）'),
    dict(id='U01', stage='统一协议正式', purpose='CSI300 方差谱与基线：MASTER + 3 种编码器 × 2 种输入维，7 配置 × 16 种子',
         proto='固定 25 轮（0–24），不早停，lr 1e-5', univ='csi300',
         cfg='base、gru158、gru221、lstm158、lstm221、transformer158、transformer221', seeds=S16,
         src=('res', 'backup_server/results_csi300', None), hw=HW_SRV1, wt=B + 'csi300_opensource_base_{s}.pkl、csi300_{arch}{d}_{s}.pkl',
         out='backup_server/results_csi300/{tag}_{s}.csv|.log；w611/ 中 611 天版', win=W619F, kind='正式',
         dec='base 是此后所有 MASTER 比较的基线臂；无设计决策（种子与协议在此前已定）',
         refs='台账 #1 #2 #3 #4 #10 #11 #17 #19–#22 #31 等', note='gru158 全部 16 个与 gru221 seeds 0–11 是重跑后的文件，见 U01x'),
    dict(id='U01x', stage='统一协议（作废）', purpose='CSI300 方差谱中被删除重跑的结果',
         proto='同 U01', univ='csi300', cfg='gru158（首批 16）、gru221 seeds 0–11（两批）', seeds=S16,
         src=('text', '2026-09-09', '2026-09-10',
              ['backup_server/logs/pool300.log', 'backup_server/logs/pool300b.log', 'backup_server/logs/pool300c.log']),
         hw='服务器第一台；pool300b 中 gru221 0–11 每次 1,815–1,955 秒，约为同批 gru158 的两倍（台账称其为 CPU 结果）',
         wt='已删除', out='只剩调度日志 pool300.log / pool300b.log / pool300c.log', win=W619, kind='作废',
         dec='误判「gru221 seeds 0–11 比 12–15 低 0.00575 是硬件造成的」→ 删除重跑；GPU 重跑后与原值逐种子差 ≤3.6e-5，'
             '0.00575 实为种子分组差（台账「更正（2026-09-10）」）',
         refs='台账「更正（2026-09-10）」；审计清单 #19', note='首批 gru158 为何删除重跑未见记录'),
    dict(id='U02', stage='统一协议正式', purpose='CSI800 方差谱与基线：7 配置 × 16 种子', proto='同 U01', univ='csi800',
         cfg='同 U01', seeds=S16, src=('res', 'backup_server/results_csi800', None), hw=HW_SRV,
         wt=B + 'csi800_opensource_base_{s}.pkl、csi800_{arch}{d}_{s}.pkl', out='backup_server/results_csi800/', win=W619F,
         kind='正式', dec='无设计决策', refs='台账 #13 #2b #3 #4 #31', note='首批 pool800 结果被删除，见 U02x'),
    dict(id='U02x', stage='统一协议（作废）', purpose='CSI800 首批（pool800）被删除重跑的结果', proto='同 U01', univ='csi800',
         cfg='7 配置（约 72 次完成）', seeds=S16, src=('text', '2026-09-09', '2026-09-10', ['backup_server/logs/pool800.log']),
         hw='服务器（每次 4,345–4,370 秒，台账称其为 CPU 结果）', wt='已删除', out='只剩 pool800.log', win=W619, kind='作废',
         dec='同 U01x 的误判，一并删除重跑（台账「更正」：「很可能是有效的」）', refs='台账「更正（2026-09-10）」', note=''),
    dict(id='L01', stage='本机补充', purpose='种子 0–15 是否异常：gru158 用 8 个随机大数种子（rng 20260910 生成）+ seed 0 对照',
         proto='同 U01（25 轮、lr 1e-5）', univ='csi300', cfg='gru158_seedchk', seeds=[0] + SEEDCHK,
         src=('res', 'results_seedchk', None), hw=HW_LOCAL, wt=M + 'csi300_gru158_seedchk_{s}.pkl', out='results_seedchk/、seedchk.log（GBK）',
         win=W619F, kind='检查（进论文）', dec='未见种子 0–15 异常 → 保留 0–15', refs='台账 #18 #65；审计清单 #18；论文 sec_setup.tex:131–134',
         note='8 个大数种子只训练过 gru158'),
    dict(id='U03', stage='统一协议正式', purpose='种子方差来源拆分（F）：初始化种子 0–7 × 顺序种子 0，与初始化 0 × 顺序 1–7',
         proto='同 U01；run_arch.py --order-seed', univ='csi300', cfg='gru158_Fo{顺序}_{初始化}', seeds=list(range(8)),
         src=('res', 'backup_server/results_F', None), hw=HW_SRV, wt=B + 'csi300_gru158_Fo{o}_{i}.pkl',
         out='backup_server/results_F/', win=W619F, kind='正式', dec='无设计决策', refs='台账 #23；审计清单 #19 #23',
         note='种子栏为初始化种子；顺序种子 0–7。(0,0) 与 U01 gru158_0 逐位相同（核对 C4）'),
    dict(id='U03x', stage='统一协议（作废）', purpose='F 第一次运行（--order-seed 未传进模型）', proto='同 U03', univ='csi300',
         cfg='gru158_Fo*', seeds=list(range(8)), src=('res', 'backup_server/results_F_invalid_未传order_seed', None), hw=HW_SRV,
         wt='已覆盖（同名权重被 U03 重跑覆盖）', out='backup_server/results_F_invalid_未传order_seed/（保留未删）', win=W619F,
         kind='作废', dec='发现 bug → 修复后重跑（U03）；教训：新参数必须端到端预检', refs='审计清单 #23', note=''),
    dict(id='L02', stage='本机补充', purpose='标签泄漏检验：gru221 正常标签与训练标签日内打乱（torch.Generator 种子 123）各训一次',
         proto='固定 10 轮不早停，lr 1e-5', univ='csi300', cfg='gru221（LEAKTEST）× 2', seeds=[0],
         src=('files', ['leak_test.py', 'leak_test_output.txt']), hw=HW_LOCAL, wt='无（脚本结束时删除）',
         out='leak_test_output.txt（09-11 重跑，与 09-10 首次逐位一致）', win=W619, kind='检查（进论文）',
         dec='无泄漏迹象', refs='台账 #15；论文 sec_setup.tex:230', note='2026-09-10 首次、09-11 17:04–17:12 重跑；611 天数字来自 L10'),
    dict(id='P01', stage='预检', purpose='F 端到端预检（真实入口、1 轮）', proto='1 轮', univ='csi300', cfg='gru158_pre0 / pre3',
         seeds=[0, 5], src=('res', 'backup_server/results_Fpre', None), hw=HW_SRV, wt='backup_server/results_Fpre/*.pkl',
         out='backup_server/results_Fpre/', win='第 0 轮训练损失（不看测试）', kind='预检', dec='放行 U03', refs='审计清单 #23', note=''),
    dict(id='U04', stage='统一协议正式', purpose='统一协议重跑 GAT（普通设计）与 SWA',
         proto='同 U01；SWA 为最后 10 轮平均（同一次运行内先评最终权重）', univ='csi300', cfg='graph_gat、base_swa', seeds=S16,
         src=('res', 'backup_server/results_B', ['graph_gat', 'base_swa']), hw=HW_SRV,
         wt=B + 'csi300_opensource_{graph_gat,base_swa}_{s}.pkl（base_swa 存的是最终权重，SWA 平均权重未保存）',
         out='backup_server/results_B/', win=W619F, kind='正式+设计',
         dec='普通设计不显著、同种子相关为负 → 当天加跑匹配随机图对照（U05）；之后（09-18）据「两臂耦合松」开发对齐构造（U08）',
         refs='台账 #24（619）、#25；审计清单 #24；论文 sec_limitations.tex:44–47',
         note='base_swa 的最终权重成绩与 U01 base 16/16 逐位相同（核对 C3）'),
    dict(id='P02', stage='预检', purpose='B 端到端预检（GAT、SWA、随机图 GAT 各 1 轮）', proto='1 轮', univ='csi300',
         cfg='graph_gat_pre、base_swa_pre、graph_gat_rand_pre', seeds=[0], src=('res', 'backup_server/results_Bpre', None), hw=HW_SRV,
         wt='backup_server/results_Bpre/*.pkl', out='backup_server/results_Bpre/', win='第 0 轮训练损失', kind='预检',
         dec='放行 U04、U05', refs='审计清单 #24', note=''),
    dict(id='U05', stage='统一协议正式', purpose='统一协议匹配随机图对照（打乱种子 42）', proto='同 U01', univ='csi300',
         cfg='graph_gat_rand（shuffle 42）', seeds=S16, src=('res', 'backup_server/results_B', ['graph_gat_rand']), hw=HW_SRV,
         wt=B + 'csi300_opensource_graph_gat_rand_{s}.pkl', out='backup_server/results_B/', win=W619F, kind='正式+设计',
         dec='真实图 − 随机图 16/16 → 旧随机图结论作废（#7）、行业图案例保留，随后做 CSI800 复现（U06）与对齐构造（U08）',
         refs='台账 #26；审计清单 #25', note=''),
    dict(id='P03', stage='预检', purpose='B800 端到端预检', proto='1 轮', univ='csi800', cfg='graph_gat_pre、graph_gat_rand_pre',
         seeds=[0], src=('res', 'backup_server/pre800', None), hw=HW_SRV, wt='backup_server/pre800/*.pkl',
         out='backup_server/pre800/', win='第 0 轮训练损失', kind='预检', dec='放行 U06', refs='—', note=''),
    dict(id='U06', stage='统一协议正式', purpose='CSI800 复现普通 GAT 与匹配随机图', proto='同 U01', univ='csi800',
         cfg='graph_gat、graph_gat_rand', seeds=S16, src=('res', 'backup_server/results_B800', None), hw=HW_SRV,
         wt=B + 'csi800_opensource_{graph_gat,graph_gat_rand}_{s}.pkl', out='backup_server/results_B800/', win=W619F, kind='正式',
         dec='无设计决策', refs='台账 #34 #35', note=''),
    dict(id='P04', stage='预检', purpose='S 端到端预检（打乱种子 1、2，两池各 1 轮）', proto='1 轮', univ='csi300、csi800',
         cfg='graph_gat_rand{1,2}_pre', seeds=[0], src=('text', '2026-09-18', '2026-09-18', ['preS.sh']), hw=HW_SRV, wt='服务器 preS/（未备份）',
         out='未备份到本机（只有 preS.sh）', win='第 0 轮训练损失', kind='预检', dec='放行 U07', refs='—', note=''),
    dict(id='U07', stage='统一协议正式', purpose='换打乱种子（1、2）重新训练随机图对照（S）', proto='同 U01', univ='csi300、csi800',
         cfg='graph_gat_rand1、graph_gat_rand2', seeds=S16, src=('res', ['backup_server/results_S300', 'backup_server/results_S800'], None),
         hw=HW_SRV, wt=B + '{U}_opensource_graph_gat_rand{1,2}_{s}.pkl', out='backup_server/results_S300|S800/', win=W619F,
         kind='正式', dec='无设计决策', refs='台账 #39', note=''),
    dict(id='L03', stage='本机补充', purpose='共享初始化（--shared-init）逐位检验（T0–T3，含门控为 0 训练 1 轮）',
         proto='1 轮', univ='csi300', cfg='base、graph_gat（shared_init）', seeds=[0],
         src=('files', ['test_shared_init.py', 'test_shared_init_output.txt', 'preSI/t_0.pkl'], ['backup_server/logs/test_server.out']),
         hw=HW_LOCAL + '；同一检验在服务器上另跑一次（logs/test_server.out）', wt='preSI/t_0.pkl', out='test_shared_init_output.txt；backup_server/logs/test_server.out',
         win='无（只比权重与随机数状态）', kind='检查（进论文）', dec='放行对齐设计（U08）', refs='审计清单 #38；台账 #48（一轮逐位检验）；论文附录 A', note=''),
    dict(id='P05', stage='预检', purpose='SI 端到端预检（两池 × 真实图 / 随机图 42，--shared-init，各 1 轮）', proto='1 轮',
         univ='csi300、csi800', cfg='graph_gat_si_pre、graph_gat_rand_si_pre', seeds=[0], src=('text', '2026-09-19 18:35', '2026-09-19 18:37', ['backup_server/logs/preSI.out', 'preSI.sh']),
         hw=HW_SRV, wt='服务器 preSI/（未备份）', out='backup_server/logs/preSI.out', win='第 0 轮训练损失', kind='预检',
         dec='放行 U08', refs='—', note=''),
    dict(id='U08', stage='统一协议正式', purpose='对齐设计：共享初始化的真实图与随机图（SI）', proto='同 U01；--shared-init',
         univ='csi300、csi800', cfg='graph_gat_si、graph_gat_rand_si', seeds=S16,
         src=('res', ['backup_server/results_SI300', 'backup_server/results_SI800'], None), hw=HW_SRV,
         wt=B + '{U}_opensource_graph_gat_{si,rand_si}_{s}.pkl', out='backup_server/results_SI300|SI800/', win=W619F, kind='正式',
         dec='无设计决策（对齐构造、种子、协议在此前已定）', refs='台账 #40 #41 #43 #53 #55 #73', note=''),
    dict(id='L04', stage='本机补充', purpose='纯容量分支（--extra-ffn）逐位检验（T0–T3）', proto='1 轮', univ='csi300',
         cfg='base、base_ffn（shared_init）', seeds=[0],
         src=('files', ['test_extra_ffn.py', 'test_extra_ffn_output.txt', 'preSI/t2_0.pkl'], ['backup_server/logs/preE_test.out']),
         hw=HW_LOCAL + '；服务器另跑一次（logs/preE_test.out）', wt='preSI/t2_0.pkl', out='test_extra_ffn_output.txt；backup_server/logs/preE_test.out',
         win='无', kind='检查（进论文）', dec='放行 U09', refs='台账 #48；论文附录 A', note=''),
    dict(id='P06', stage='预检', purpose='E 端到端预检（纯容量对齐 / 不对齐，各 1 轮）', proto='1 轮', univ='csi300、csi800',
         cfg='base_ffn_si_pre、base_ffn_pre', seeds=[0], src=('text', '2026-09-22 17:48', '2026-09-22 17:49', ['backup_server/logs/preE.out', 'preE.sh', 'preE800.sh']),
         hw=HW_SRV, wt='服务器（未备份）', out='backup_server/logs/preE.out', win='第 0 轮训练损失', kind='预检', dec='放行 U09',
         refs='—', note=''),
    dict(id='U09', stage='统一协议正式', purpose='纯容量分支：不对齐与对齐（E）', proto='同 U01；--extra-ffn [--shared-init]',
         univ='csi300、csi800', cfg='base_ffn、base_ffn_si', seeds=S16,
         src=('res', ['backup_server/results_E300', 'backup_server/results_E800'], None), hw=HW_SRV,
         wt=B + '{U}_opensource_base_ffn{,_si}_{s}.pkl', out='backup_server/results_E300|E800/', win=W619F, kind='正式',
         dec='无设计决策', refs='台账 #44 #45 #47(a)', note=''),
    dict(id='L05', stage='本机补充', purpose='对齐构造 25 轮逐位检验：原版 MASTER、门控为 0 的图分支_si、门控为 0 的容量分支_si 各训 25 轮',
         proto='统一协议 25 轮、lr 1e-5', univ='csi300', cfg='base、graph_gat_si（门控 0）、base_ffn_si（门控 0）', seeds=[0],
         src=('files', ['test_bitwise_25.py', 'test_bitwise_25_output.txt', 'preSI/t25_0.pkl']), hw=HW_LOCAL,
         wt='preSI/t25_0.pkl（最后保存的容量分支模型，预测与原版逐位相同；预测库 tag local_base 的 seed 0）',
         out='test_bitwise_25_output.txt、test_bitwise_25.log', win=W619 + '（只用于逐位比较与硬件差异）', kind='检查（进论文）',
         dec='对齐构造 25 轮逐位成立；本机 − 服务器 seed 0 差异引出硬件段（L06）',
         refs='台账 #48 #75；审计清单 #46；论文附录 A、sec_results.tex:49–51', note='3 次训练'),
    dict(id='L06', stage='本机补充', purpose='硬件差异：原版 MASTER seed 1 在本机按统一协议训练 25 轮', proto='统一协议 25 轮、lr 1e-5',
         univ='csi300', cfg='base', seeds=[1], src=('files', ['test_hw_seed1.py', 'test_hw_output.txt', 'preSI/hw_1.pkl']), hw=HW_LOCAL,
         wt='preSI/hw_1.pkl（预测库 tag local_base 的 seed 1）', out='test_hw_output.txt、test_hw_seed1.log', win=W619,
         kind='检查（进论文）', dec='MASTER 同种子跨机器差 0.002–0.006，论文写明', refs='台账 #48 #75；审计清单 #46', note=''),
    dict(id='L07', stage='本机补充', purpose='两组新对照的代码检验（行业指示分支、固定分组；T0–T4，门控为 0 训练 1 轮）', proto='1 轮',
         univ='csi300', cfg='base、base_ind_si、graph_gat_fixed_si', seeds=[0],
         src=('files', ['test_new_arms.py', 'test_new_arms.log', 'preSI/tX_0.pkl']), hw=HW_LOCAL, wt='preSI/tX_0.pkl',
         out='test_new_arms.log', win='无', kind='检查（进论文）', dec='放行 U10', refs='台账 #48 #49；论文附录 A', note=''),
    dict(id='P07', stage='预检', purpose='X 端到端预检（行业指示_si、固定分组_si，各 1 轮）', proto='1 轮', univ='csi300',
         cfg='base_ind_si_pre、graph_gat_fixed_si_pre', seeds=[0], src=('text', '2026-09-24', '2026-09-24', ['preX.sh']), hw=HW_SRV, wt='服务器 preX/（未备份）',
         out='未备份到本机（只有 preX.sh）', win='第 0 轮训练损失', kind='预检', dec='放行 U10', refs='—', note=''),
    dict(id='U10', stage='统一协议正式', purpose='审稿补充对照：行业指示分支（对齐）与固定随机分组（对齐，键 42）', proto='同 U01；--shared-init',
         univ='csi300、csi800', cfg='base_ind_si、graph_gat_fixed_si', seeds=S16,
         src=('res', ['backup_server/results_X300', 'backup_server/results_X800'], None), hw=HW_SRV,
         wt=B + '{U}_opensource_{base_ind_si,graph_gat_fixed_si}_{s}.pkl', out='backup_server/results_X300|X800/', win=W619F,
         kind='正式', dec='无设计决策（结果改变了论文措辞：审计清单 #57）', refs='台账 #49 #57 #59 #67 #68', note=''),
    dict(id='L08', stage='本机补充', purpose='行业内去均值输入的代码检验（T0–T3，1 轮）', proto='1 轮', univ='csi300', cfg='base、base_dm',
         seeds=[0], src=('files', ['test_demean.py', 'preSI/tD_0.pkl']), hw=HW_LOCAL, wt='preSI/tD_0.pkl', out='标准输出（未存文件）',
         win='无', kind='检查', dec='放行 U11', refs='—', note=''),
    dict(id='P08', stage='预检', purpose='D 端到端预检（去均值，1 轮）', proto='1 轮', univ='csi300', cfg='base_dm_pre', seeds=[0],
         src=('text', '2026-09-29', '2026-09-29', ['preD.sh']), hw=HW_SRV, wt='服务器 preD/（未备份）', out='未备份到本机（只有 preD.sh）', win='第 0 轮训练损失',
         kind='预检', dec='放行 U11', refs='—', note=''),
    dict(id='U11', stage='统一协议正式', purpose='审稿补充对照：行业内去均值输入（D）', proto='同 U01；--industry-demean',
         univ='csi300、csi800', cfg='base_dm', seeds=S16, src=('res', ['backup_server/results_D300', 'backup_server/results_D800'], None),
         hw=HW_SRV, wt=B + '{U}_opensource_base_dm_{s}.pkl', out='backup_server/results_D300|D800/', win=W619F, kind='正式',
         dec='无设计决策', refs='台账 #51 #58', note=''),
    dict(id='L10', stage='本机补充（611 复算）', purpose='标签泄漏检验在 w611/ 下经 r3_dualwin.py 重跑（L02 的重训）',
         proto='同 L02', univ='csi300', cfg='gru221（LEAKTEST）× 2', seeds=[0],
         src=('files', ['w611/leak_test_output.txt', 'w611/dualwin_leak_test.csv']), hw=HW_LOCAL, wt='无（脚本结束时删除）',
         out='w611/leak_test_output.txt、w611/dualwin_leak_test.csv', win='测试 611 天（同一次运行另记 619 天）', kind='检查（进论文）',
         dec='无设计决策；619 值逐位复现 L02', refs='台账 #15', note=''),
    dict(id='L11', stage='本机补充（611 复算）', purpose='停止准则探针在 w611/ 下经 r3_dualwin.py 重跑（O05 的重训）',
         proto='同 O05', univ='csi300', cfg='base（PROBE）', seeds=[0],
         src=('files', ['w611/probe_stopping.json', 'w611/dualwin_probe_stopping.csv', 'w611/probe_stopping_run.log']), hw=HW_LOCAL,
         wt='无', out='w611/probe_stopping.json、w611/dualwin_probe_stopping.csv', win='验证 59 天 / 测试 611 天（同一次运行另记 67 / 619 天）',
         kind='检查（进论文）', dec='无设计决策（事后复算）', refs='台账 #47(c)；r3_probe.py', note=''),
    # ------------------------------------------------------------ 2026-10-13 补登：服务器补实验（回复意见第 4、5 条；补实验分析计划.md）
    #   五批同在一台服务器上运行：V02 与 V03 同时开始；之后 go_1013.sh（results_BB/）同时启动 U12 与「P09 → U13 CSI300 → U13 CSI800」调度链
    dict(id='V02', stage='统一协议检查',
         purpose='实验 4（拆分对齐）的逐位复现门：用正式任务的同一包装（run_split.py --check）重训 base、graph_gat_si（full）、'
                 'graph_gat（plain）的 seed 0，与已有记录比较全部权重张量、IC / ICIR / RankIC / RankICIR、门控 lam 与轮数',
         proto='同 U01（固定 25 轮，不早停，lr 1e-5）；run_split.py --check --workers 3', univ='csi300',
         cfg='base_repro、graph_gat_si_repro、graph_gat_repro', seeds=[0], src=('res', 'results_SPLIT300/_check', None), tstart=True,
         hw=HW_SRV13, wt='results_SPLIT300/model/csi300_opensource_{base,graph_gat_si,graph_gat}_repro_0.pkl',
         out='results_SPLIT300/_check/（PASS、RESULT.json、CODE.json、{tag}_0.csv|.log|_daily.csv）；服务器日志 results_BB/split_check.log',
         win='无（与已有记录逐位比较；结果文件照常记 619 天，日志另记 611 天）', kind='检查',
         dec='三项全部逐位相同（权重 30 / 34 / 34 个张量、四个指标、lam、轮数 25）→ 写 _check/PASS，放行 U12（C17）',
         refs='补实验分析计划.md 5.1；台账 #81；审计清单 #74', note='与 V03 同时运行'),
    dict(id='V03', stage='统一协议检查',
         purpose='实验 5（换主干）的逐位复现门：run_backbone.py check 重训已有 gru221、transformer221 的 seed 0（两池各 2 次），'
                 '与服务器记录比较 IC / ICIR / RankIC / RankICIR 与全部权重张量',
         proto='同 U01（固定 25 轮，不早停，lr 1e-5）；run_backbone.py check --universe {csi300,csi800}', univ='csi300、csi800',
         cfg='gru221、transformer221', seeds=[0],
         src=('res', ['results_BB/results_BB300/_check', 'results_BB/results_BB800/_check'], None), tstart=True,
         hw=HW_SRV13, wt='results_BB/results_BB{300,800}/_check/model/{U}_{gru221,transformer221}_0.pkl',
         out='results_BB/results_BB{300,800}/_check/（PASS.json、csv、log、daily/、preds/）；服务器日志 results_BB/bb_check{300,800}.log',
         win='无（与已有记录逐位比较；结果文件记 619 天与 611 天）', kind='检查',
         dec='两池四项全部逐位相同（四个指标；权重 10 / 29 个张量，原权重已上传，权重核对实际执行）→ 写 _check/PASS.json，放行 P09（C17）',
         refs='补实验分析计划.md 5.2；台账 #82；审计清单 #74', note='与 V02 同时运行'),
    dict(id='P09', stage='预检',
         purpose='实验 5 端到端预检（真实入口、1 轮、seed 0）：两种主干 × 五个变体——基线、对齐门控 0、不对齐门控 0、对齐、不对齐',
         proto='1 轮，lr 1e-5；run_backbone.py preflight --universe {csi300,csi800}', univ='csi300、csi800',
         cfg='{gru221,transformer221}{,_ffn_si_g0,_ffn_g0,_ffn_si,_ffn}', seeds=[0],
         src=('res', ['results_BB/results_BB300/_pre', 'results_BB/results_BB800/_pre'], None), tstart=True,
         hw=HW_SRV13, wt='results_BB/results_BB{300,800}/_pre/model/{U}_{tag}_0.pkl',
         out='results_BB/results_BB{300,800}/_pre/（PASS.json、csv、log、daily/、preds/）；服务器日志 results_BB/bb_pre{300,800}.log',
         win='第 0 轮训练损失、逐股预测与权重的逐位比较（结果文件另记 1 轮后的 619 / 611 天指标，只用于字段检查）', kind='预检',
         dec='对齐且门控 0 时主干权重、逐股预测、RankIC、第 0 轮损失与基线逐位相同，不对齐门控 0 与基线不同，两个正式臂门控离开 0.1'
             ' → 写 _pre/PASS.json，放行 U13',
         refs='补实验分析计划.md 5.2；审计清单 #74',
         note='对齐变体的分支 dropout 私有生成器种子 s + 7919（结果文件 branch_gen_seed 列，seed 0 即 7919）；与 U12 同时运行'),
    dict(id='U12', stage='统一协议正式',
         purpose='实验 4：拆分对齐的两步（MASTER + 行业图 GAT 分支）——只对齐初值（init）与只对齐分支随机数流（stream）',
         proto='同 U01；run_split.py --workers 8 --seeds 0-15。init：主干初值拷自同种子基线、CPU 生成器恢复，分支 dropout 仍走全局 CUDA 流；'
               'stream：常规建模（初值与 graph_gat 相同），分支 dropout 改用私有生成器，种子 s + 7919（与 U08 graph_gat_si 相同）',
         univ='csi300', cfg='graph_gat_init_si、graph_gat_stream_si', seeds=S16, src=('res', 'results_SPLIT300', None), tstart=True,
         hw=HW_SRV13, wt='results_SPLIT300/model/csi300_opensource_graph_gat_{init,stream}_si_{s}.pkl',
         out='results_SPLIT300/{tag}_{s}.csv|.log|_daily.csv、CODE.json；服务器日志 results_BB/split.log；分析 r3_out/analyze_split_*',
         win=W619N, kind='正式',
         dec='无设计决策（臂、种子 0–15、协议与分析方法在任何结果之前由 补实验分析计划.md 冻结，SHA-256 见该文件末行）',
         refs='补实验分析计划.md 第 2 节；台账 #81；审计清单 #74', note='与 P09、U13 同时运行（每批 8 个并行任务）'),
    dict(id='U13', stage='统一协议正式',
         purpose='实验 5：换主干——GRU-221、Transformer-221 加纯容量分支，不对齐（_ffn）与对齐（_ffn_si），两池',
         proto='同 U01；run_backbone.py run --universe {csi300,csi800} --workers 8；分支为 master.py ExtraFFN（门控初值 0.1、dropout 0.5）；'
               '_ffn_si 的主干初值拷自同种子基线，分支 dropout 私有生成器种子 s + 7919（baselines.py BRANCH_GEN_OFFSET）',
         univ='csi300、csi800', cfg='gru221_ffn、gru221_ffn_si、transformer221_ffn、transformer221_ffn_si', seeds=S16,
         src=('res', ['results_BB/results_BB300', 'results_BB/results_BB800'], None), tstart=True,
         hw=HW_SRV13, wt='results_BB/model/{U}_{gru221,transformer221}_ffn{,_si}_{s}.pkl',
         out='results_BB/results_BB300|BB800/（csv、log、daily/、preds/）；服务器日志 results_BB/bb300.log、bb800.log；分析 r3_out/backbone*',
         win=W619N, kind='正式', dec='无设计决策（同 U12）', refs='补实验分析计划.md 第 3 节；台账 #82；审计清单 #74',
         note='CSI300 64 次跑完后接着跑 CSI800 64 次（同一调度链，P09 之后）'),
]

KIND_DESIGN = {'设计', '设计（结论已作废）'}

# ------------------------------------------------------------------ 逐批读出
say('=' * 100)
say('种子用途登记表：逐批从记录读出的种子、时间、轮数（时间为结果文件 timestamp 列，即每次训练的完成时间；'
    '服务器时钟与本机一致，见 C13）')
say('=' * 100)
rows = []
for b in BATCHES:
    kind = b['src'][0]
    n_rec, seeds_rec, t0, t1, tsrc, ep, stop, lr = '', None, '', '', '', '', '', ''
    if kind in ('exp', 'res'):
        if kind == 'exp':
            _, tags, n_ep = b['src'][:3]
            uni = b['src'][3] if len(b['src']) > 3 else 'csi300'
            d = exp_rows(tags, n_ep, uni)
            if len(b['src']) > 4:
                sf = b['src'][4]
                if isinstance(sf, dict):      # 按 tag 分别限定种子（O03：base 只取 1–4，seed 0 属 O01）
                    d = d[d.apply(lambda r: int(r.seed) in sf[r.tag], axis=1)]
                else:
                    d = d[d.seed.isin(sf)]
            tsrc = 'experiments.csv timestamp 列'
        else:
            folders = b['src'][1] if isinstance(b['src'][1], list) else [b['src'][1]]
            d = pd.concat([res_rows(f, b['src'][2]) for f in folders], ignore_index=True)
            tsrc = '结果文件 timestamp 列（' + '、'.join(f.replace('backup_server/', '') for f in folders) + '）'
            if b.get('tstart'):   # 2026-10-13：只对新批次，另记首个任务开始时间（timestamp − time_sec 推算）与进程小时
                ts_ = pd.to_datetime(d.timestamp) - pd.to_timedelta(d.time_sec.astype(float), unit='s')
                tsrc += '；首个任务开始约 %s（timestamp − time_sec 推算）；%d 个任务合计 %.2f 进程小时' % (
                    ts_.min().strftime('%Y-%m-%d %H:%M:%S'), len(d), d.time_sec.astype(float).sum() / 3600)
        assert len(d), b['id']
        n_rec = len(d)
        seeds_rec = sorted(set(int(s) for s in d.seed))
        t0, t1 = d.timestamp.min(), d.timestamp.max()
        ep = ','.join(str(int(x)) for x in sorted(set(d.n_epoch)))
        stop = ','.join(str(int(x)) for x in sorted(set(d.stopped_at_epoch)))
        if 'lr' in d.columns and d['lr'].notna().any():
            lr = ','.join(sorted(set('%g' % x for x in d['lr'].dropna())))
        # 种子必须与声明一致（O03 的 base 只有 1–4，种子并集仍为 0–4）
        assert seeds_rec == sorted(set(b['seeds'])), (b['id'], seeds_rec, b['seeds'])
    elif kind == 'files':             # ('files', 定时间的文件, [只核对存在的文件])
        tf = b['src'][1]
        evid = b['src'][2] if len(b['src']) > 2 else []
        miss = [p for p in tf + evid if not os.path.exists(p)]
        assert not miss, (b['id'], miss)
        ts = sorted(mtime(p) for p in tf)
        t0, t1 = ts[0], ts[-1]
        tsrc = '文件修改时间（' + '、'.join(tf) + '）' + ('；另见 ' + '、'.join(evid) if evid else '')
    elif kind == 'text':              # ('text', t0, t1, [只核对存在的文件])：时间取自日志正文或推定，说明见 TNOTE
        _, t0, t1, evid = b['src']
        miss = [p for p in evid if not os.path.exists(p)]
        assert not miss, (b['id'], miss)
        tsrc = '见说明（依据 ' + '、'.join(evid) + '）'
    else:
        t0 = t1 = ''
        tsrc = b['src'][1]
    seeds = sorted(set(b['seeds']))
    rows.append(dict(b, n_rec=n_rec, seeds_set=seeds, t0=t0, t1=t1, tsrc=tsrc, ep=ep, stop=stop, lr_rec=lr))
    say('%-5s %-14s 记录 %-4s 种子 %-28s 时间 %s – %s  n_epoch %-8s stopped_at %-8s lr %s'
        % (b['id'], b['stage'], n_rec, rng_str(seeds)[:28], t0, t1, ep, stop, lr))

# 文件时间的特殊说明（脚本修改时间不等于运行时间，按日志正文订正）
TNOTE = {
    'S01': '脚本修改时间；test_gat.py 2026-09-06 12:19',
    'O05': 'probe_stopping.py 修改 09:51、probe_stopping.json 写出 10:20（2026-09-06），即运行时段',
    'V01': 'v01_seed.py 修改于 2026-09-10 14:23；台账 #14 记「2026-09-10 验证」；输出未保存，具体时刻不可考',
    'U01x': 'pool300 的保留结果最早 2026-09-09 18:03（被删的首批 gru158 0–11 更早，时刻未记）；pool300b 2026-09-09 约 22–23 时；'
            'pool300c 2026-09-10 10:57–11:12 重跑后结束；三份日志均无日期，文件时间为下载时间',
    'U02x': 'pool800 在 pool800b（2026-09-10 14:57 起有结果）之前运行；日志无日期，文件时间为下载时间',
    'L02': '首次 2026-09-10（leak_test.py 修改 15:04）；重跑 2026-09-11 17:04:17–17:12:01（leak_test_output.txt 第 1 行）',
    'L03': '本机 2026-09-18 22:43–22:47；服务器 test_server.out 无日期（文件时间为下载时间 2026-09-20），在 U08 之前',
    'L04': '本机 2026-09-22 17:45–17:47；服务器 preE_test.out 无日期（文件时间为下载时间）',
    'L05': '2026-09-24 15:18 开始（输出第 1 行）– 16:16（t25_0.pkl）',
    'L06': '2026-09-24 约 16:17–16:34（1,015 秒，test_hw_output.txt）',
    'L07': '2026-09-24 19:14–19:25',
    'L08': '2026-09-29 18:20–18:22',
    'P04': '只有日期：preS.sh 修改于 2026-09-18 12:18，U07 的 S800 首条结果 13:04',
    'P05': '预检 18:35:28–18:37:37（preSI.out 第 1–2 行，无日期）；日期按 U08 首条结果 2026-09-19 19:19（单次约 2,460 秒）推定',
    'P06': '预检 17:48:21–17:49:52（preE.out，无日期）；日期按 U09 首条结果 2026-09-22 18:31 推定',
    'P07': '只有日期：preX.sh 修改于 2026-09-24 19:15，U10 首条结果 20:03',
    'P08': '只有日期：preD.sh 修改于 2026-09-29 18:23，U11 首条结果 19:02',
    'L10': '2026-10-11 00:33–01:02（内部复核记录）',
    'L11': '2026-10-11 01:02–02:32',
    # 2026-10-13 补登
    'V02': '服务器日志 results_BB/split_check.log（3 个任务同时开始，各 1,895–2,090 秒）；PASS 记 2026-10-13T02:10:15',
    'V03': '服务器日志 results_BB/bb_check300.log、bb_check800.log（两池同时开始）；PASS.json 记 csi300 02:00:05、csi800 02:03:35',
    'P09': '调度脚本 results_BB/go_1013.sh（修改时间 02:11）启动；PASS.json 记 csi300 02:15:00、csi800 02:19:32',
    'U12': '调度脚本 results_BB/go_1013.sh 启动；服务器日志 results_BB/split.log 末行「SPLIT 全部完成，用时 4.2 小时」',
    'U13': '调度脚本 results_BB/go_1013.sh 启动（P09 之后）；服务器日志 results_BB/bb300.log、bb800.log 末行「失败 0 个」；'
           'results_BB/bb_chain.done「bb chain exit 0」',
}

# ------------------------------------------------------------------ 与设计阶段种子的重叠
say('')
say('=' * 100)
say('与设计阶段种子的重叠（设计阶段 = 性质为「设计」的旧协议批次，全部在第一条统一协议记录 %s 之前）' % U_START)
say('=' * 100)
design = [r for r in rows if r['kind'] in KIND_DESIGN]
for r in design:
    assert (r['t1'] or '9999') < U_START, (r['id'], r['t1'])
for r in rows:
    if r['kind'] in KIND_DESIGN or r['stage'] in ('交接前', '代码自测'):
        r['overlap'] = '（本身为设计阶段）' if r['kind'] in KIND_DESIGN else '—'
        continue
    parts = []
    for dsg in design:
        inter = sorted(set(r['seeds_set']) & set(dsg['seeds_set']))
        if inter:
            parts.append('%s:%s' % (dsg['id'], rng_str(inter)))
    r['overlap'] = '；'.join(parts) if parts else '无'
    if r['kind'].startswith('正式'):
        say('%-5s 种子 %-8s 重叠 %s' % (r['id'], rng_str(r['seeds_set']), r['overlap']))

# ------------------------------------------------------------------ 核对
say('')
say('=' * 100)
say('核对 C1–C17')   # 2026-10-13：C17 新增（服务器补实验）
say('=' * 100)

# C1 统一协议正式批次：n_epoch 全为 25、stopped_at 全为 24，每个 tag × 股票池恰好 seeds 0–15（F 除外）
formal = pd.concat([res_rows(f) for f in sorted(glob.glob('backup_server/results_*'))
                    if os.path.basename(f) not in ('results_Bpre', 'results_Fpre') and 'invalid' not in f], ignore_index=True)
assert set(formal.n_epoch) == {25} and set(formal.stopped_at_epoch) == {24}, (set(formal.n_epoch), set(formal.stopped_at_epoch))
g = formal[~formal.tag.str.startswith('gru158_F')].groupby(['universe', 'tag']).seed.apply(lambda s: sorted(s) == S16)
assert g.all(), g[~g]
say('C1 统一协议结果文件 %d 个：n_epoch 全为 25、stopped_at_epoch 全为 24；%d 个（股票池 × tag）组合种子均恰为 0–15（F 的 15 个另计）'
    % (len(formal), len(g)))
lr_cols = formal['lr'].dropna() if 'lr' in formal.columns else pd.Series([], dtype=float)
say('   其中写了 lr 列的 %d 个全为 %s（main.py 不写 lr 列，MASTER 族 lr=1e-5 写死于 main.py，台账 #17）'
    % (len(lr_cols), sorted(set(lr_cols))))

# C2 旧协议：同一 tag、同一 seed 在 n_epoch=40 下无重复
e40 = EXP[EXP.n_epoch == 40]
assert not e40.duplicated(['tag', 'seed', 'universe']).any()
say('C2 experiments.csv：n_epoch=40 的 %d 行中 (tag, seed) 无重复；全部 180 行的训练种子集合 %s'
    % (len(e40), rng_str(EXP.seed)))

# C3 同机同种子逐位复现：U04 base_swa 的最终权重成绩 vs U01 base；旧协议 O10 vs O01/O03/O08
bs = res_rows('backup_server/results_B', ['base_swa']).set_index('seed').sort_index()
bb = res_rows('backup_server/results_csi300', ['base']).set_index('seed').sort_index()
same = int(((bs.RankIC == bb.RankIC) & (bs.IC == bb.IC)).sum())
say('C3 服务器：results_B/base_swa（2026-09-11）最终权重的 IC 与 RankIC 与 results_csi300/base（2026-09-09）逐位相同的种子数 %d/16' % same)
assert same == 16
os_ = EXP[(EXP.tag == 'base_swa') & (EXP.n_epoch == 40)].set_index('seed').sort_index()
ob = EXP[(EXP.tag == 'base') & (EXP.n_epoch == 40) & (EXP.universe == 'csi300')].set_index('seed').sort_index()
same_o = int((os_.RankIC == ob.RankIC).sum())
d_o = (os_.RankIC - ob.RankIC).abs()
say('   本机旧协议：base_swa（O10）最终权重 RankIC 与 base（O01/O03/O08）逐位相同 %d/16；最大差 %.3g；停止轮次相同 %d/16'
    % (same_o, d_o.max(), int((os_.stopped_at_epoch == ob.stopped_at_epoch).sum())))

# C4 F 的 (0,0) 与 U01 gru158_0；作废的 F 第一次运行的症状
f00 = pd.read_csv('backup_server/results_F/gru158_Fo0_0.csv', float_precision='round_trip').iloc[0]
g0 = pd.read_csv('backup_server/results_csi300/gru158_0.csv', float_precision='round_trip').iloc[0]
say('C4 results_F/gru158_Fo0_0 RankIC %.17g vs results_csi300/gru158_0 %.17g：%s'
    % (f00.RankIC, g0.RankIC, '逐位相同' if f00.RankIC == g0.RankIC else '**不同**'))
assert f00.RankIC == g0.RankIC
inv = res_rows('backup_server/results_F_invalid_未传order_seed')
inv_o = inv[inv.tag != 'gru158_Fo0']
inv_i = inv[inv.tag == 'gru158_Fo0'].set_index('seed').sort_index()
gr = res_rows('backup_server/results_csi300', ['gru158']).set_index('seed').sort_index()
k_o = int((inv_o.RankIC == g0.RankIC).sum())
k_i = int((inv_i.RankIC == gr.RankIC.loc[inv_i.index]).sum())
say('   作废的第一次运行：「只换顺序」7 个结果与 gru158 seed 0 逐位相同 %d/7；「只换初始化」8 个与 gru158 seeds 0–7 逐位相同 %d/8'
    '（审计清单 #23 所述症状）' % (k_o, k_i))

# C5 本机 vs 服务器：seedchk seed 0 与 U01 gru158_0
sc0 = pd.read_csv('results_seedchk/gru158_seedchk_0.csv', float_precision='round_trip').iloc[0]
say('C5 本机 seedchk seed 0 RankIC %.8f vs 服务器 gru158_0 %.8f，差 %+.1e（619 天记录；gru158 跨机器几乎相同）'
    % (sc0.RankIC, g0.RankIC, sc0.RankIC - g0.RankIC))

# C6 结果时间：U01 中重跑的 gru158 / gru221 各种子的完成时间
for t in ('gru158', 'gru221'):
    d = res_rows('backup_server/results_csi300', [t]).sort_values('seed')
    groups = d.groupby(d.timestamp.str[:13]).seed.apply(lambda s: rng_str(s))
    say('C6 results_csi300/%s 各种子完成时间（按小时归组）：%s' % (t, '；'.join('%s 时 seeds %s' % (k, v) for k, v in groups.items())))

# C7 学习率试跑（O14，lr=1e-5，本机）与正式 seed 0（U01，服务器）同种子同设置
for arch in ('gru221', 'lstm221', 'transformer221'):
    a = EXP[EXP.tag == arch + '_lr1e-5'].iloc[0]
    f = pd.read_csv('backup_server/results_csi300/%s_0.csv' % arch, float_precision='round_trip').iloc[0]
    say('C7 %-15s 学习率试跑（本机，2026-09-09）RankIC %.6f vs 正式 seed 0（服务器）%.6f，差 %+.6f'
        % (arch, a.RankIC, f.RankIC, a.RankIC - f.RankIC))

# C8 探针第 24 轮 vs 本机 25 轮 seed 0（L05）；探针第 25 轮 vs 旧协议 base seed 0（O01）
pj = __import__('json').load(open('probe_stopping.json', encoding='utf-8'))
assert len(pj) == 40 and pj[24]['epoch'] == 24
bit = open('test_bitwise_25_output.txt', encoding='utf-8').read()
m = re.search(r'B 原版 MASTER 训练完成，\d+ 秒，测试 RankIC ([0-9.]+)', bit)
o01 = EXP[(EXP.tag == 'base') & (EXP.seed == 0) & (EXP.n_epoch == 40)].iloc[0]
say('C8 探针（O05，2026-09-06）第 24 轮测试 RankIC %.7f；本机统一协议 25 轮 seed 0（L05，2026-09-24）%s；'
    '探针第 25 轮 %.17g 与旧协议 base seed 0（O01）%.17g %s'
    % (pj[24]['test_ric'], m.group(1), pj[25]['test_ric'], o01.RankIC,
       '逐位相同' if pj[25]['test_ric'] == o01.RankIC else '**不同**'))
assert abs(pj[24]['test_ric'] - float(m.group(1))) < 5e-7
say('   探针第 0 轮训练损失 %.6f（本机）；服务器 results_csi300/base_0.log 为 1.038282（见 C14）' % pj[0]['train_loss'])
crit = next(e['epoch'] for e in pj if e['train_loss'] <= 0.95)
say('   探针中训练损失首次 ≤0.95 的轮次索引 %d（第 %d 轮）；统一协议固定 25 轮（索引 0–24）' % (crit, crit + 1))

# C9 旧协议权重：experiments.csv 的 weight_file 在 MASTER/ 下是否存在；同名文件是否出现在 backup_server/model/
EXP['_exists'] = EXP.weight_file.apply(lambda p: os.path.exists(p))
EXP['_srv_same_name'] = EXP.weight_file.apply(lambda p: os.path.exists(os.path.join('backup_server', p)))
mi = EXP[~EXP._exists].groupby(['tag', 'universe']).seed.apply(rng_str)
say('C9 experiments.csv 180 行中权重文件在 MASTER/ 下不存在的 %d 行：%s'
    % (int((~EXP._exists).sum()), '；'.join('%s/%s seeds %s' % (k[0], k[1], v) for k, v in mi.items())))
sn = EXP[EXP._srv_same_name & (EXP.n_epoch == 40)].groupby('tag').seed.apply(rng_str)
say('   旧协议（n_epoch=40）行中，backup_server/model/ 下有同名文件（统一协议权重）的：%s'
    % '；'.join('%s seeds %s' % (k, v) for k, v in sn.items()))

# C10 设计阶段的时间顺序：标量 → 随机图 → GAT 自测 → GAT 运行
first = {r['id']: r['t0'] for r in rows}
say('C10 时间顺序：O03 标量 %s – %s；O04 随机图 %s – %s；test_gat.py 修改 %s；O06 GAT 短跑 %s；O07 GAT 0–4 %s – %s；'
    'O08 补跑 5–15 %s – %s；第一条统一协议记录 %s'
    % (rows[[r['id'] for r in rows].index('O03')]['t0'], rows[[r['id'] for r in rows].index('O03')]['t1'],
       first['O04'], rows[[r['id'] for r in rows].index('O04')]['t1'], mtime('test_gat.py'), first['O06'],
       first['O07'], rows[[r['id'] for r in rows].index('O07')]['t1'], first['O08'],
       rows[[r['id'] for r in rows].index('O08')]['t1'], U_START))
assert first['O03'] < first['O07'] and first['O04'] < first['O07'] and mtime('test_gat.py') < first['O06']

# C11 旧协议基线的实际训练轮数（stopped_at_epoch 是从 0 起的索引，base_model.py fit 循环中 self.fitted = step）
o12 = exp_rows(['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221'], 40)
st = o12.groupby('tag').stopped_at_epoch.agg(lambda s: ','.join(str(int(x)) for x in sorted(set(s))))
say('C11 旧协议基线（O12）停止轮次索引：%s → 实际训练轮数 = 索引 + 1'
    % '；'.join('%s %s' % (k, v) for k, v in st.items()))

# C12 种子 16–31 是否在任何训练中用过
used = set()
for r in rows:
    if r['stage'] != '代码自测':
        used |= set(r['seeds_set'])
used |= set(int(s) for s in EXP.seed)
for f in glob.glob('backup_server/results_*') + ['results_seedchk', 'backup_server/pre800']:
    used |= set(int(s) for s in res_rows(f).seed)
hit = sorted(used & set(range(16, 32)))
say('C12 全部训练记录（experiments.csv、backup_server/results_*、results_seedchk、本机检验脚本）用过的种子：%s'
    % rng_str(sorted(s for s in used if s < 1000)) + ' 与 8 个大数种子；种子 16–31 用过的：%s' % (hit if hit else '无'))
assert not hit

# C13 服务器时钟：预检与正式批次的时间先后（run_B.py 本机修改 10:12，Bpre 10:14–10:15，results_B graph_gat 首条 10:54）
bpre = res_rows('backup_server/results_Bpre')
say('C13 run_B.py 本机修改 %s；服务器 results_Bpre 时间 %s – %s；results_B graph_gat 首条完成 %s（单次约 2,385 秒）'
    '→ 与「服务器时间戳和本机时钟同为东八区」相符，登记表按此把两边的时间放在一起排序'
    % (mtime('run_B.py'), bpre.timestamp.min(), bpre.timestamp.max(),
       res_rows('backup_server/results_B', ['graph_gat']).timestamp.min()))

# C14 硬件证据：设备日志与第 0 轮损失
s2 = open('backup_server/logs/setup2.log', encoding='utf-8', errors='replace').read()
s1 = open('backup_server/logs/setup.log', encoding='utf-8', errors='replace').read()
def ep0(p):
    t = open(p, encoding='utf-8', errors='replace').read()
    mm = re.search(r'Epoch 0, train_loss ([0-9.]+)', t)
    return mm.group(1) if mm else None
say('C14 setup2.log 含「RTX 5090」：%s；setup.log（第一台）含 GPU 型号：%s'
    % ('是' if 'RTX 5090' in s2 else '否', '是' if re.search(r'RTX|NVIDIA GeForce', s1) else '否'))
say('    第 0 轮训练损失（原版 MASTER 或门控为 0，CSI300 seed 0）：results_csi300/base_0.log %s；logs/test_server.out %s；'
    'logs/preE_test.out %s；本机 test_shared_init_output.txt %s'
    % (ep0('backup_server/results_csi300/base_0.log'), ep0('backup_server/logs/test_server.out'),
       ep0('backup_server/logs/preE_test.out'), ep0('test_shared_init_output.txt')))

# C15 权重是否齐全：统一协议正式批次 vs backup_server/model；旧协议本机权重
srv = set(os.listdir('backup_server/model'))
miss = []
for _, r in formal.iterrows():
    if os.path.basename(r.weight_file) not in srv:
        miss.append(r.weight_file)
say('C15 统一协议 %d 个结果文件的 weight_file 在 backup_server/model/ 中缺失 %d 个；backup_server/model/ 共 %d 个 pkl'
    % (len(formal), len(miss), len([f for f in srv if f.endswith('.pkl')])))
loc = {p: os.path.exists(p) for p in ['preSI/t_0.pkl', 'preSI/t2_0.pkl', 'preSI/t25_0.pkl', 'preSI/hw_1.pkl', 'preSI/tX_0.pkl', 'preSI/tD_0.pkl']}
say('    preSI/ 中本机检验权重：%s' % '、'.join('%s %s' % (k.split('/')[1], '有' if v else '无') for k, v in loc.items()))

# C16 旧协议随机图 GAT（O09，seeds 0–9）是正式匹配对照（U05）在设计阶段的对应物：两者逐种子「真实图 − 随机图」增益的相关
from scipy import stats
og = EXP[(EXP.tag == 'graph_gat') & (EXP.n_epoch == 40)].set_index('seed').RankIC
orr = EXP[(EXP.tag == 'graph_gat_rand') & (EXP.n_epoch == 40)].set_index('seed').RankIC
S10 = list(range(10))
old_m = (og.loc[S10] - orr.loc[S10]).values
for lab, root in (('611 天（w611/ 结果文件）', 'w611/backup_server/results_B'), ('619 天（训练时记录）', 'backup_server/results_B')):
    fr = res_rows(root, ['graph_gat', 'graph_gat_rand']).pivot(index='seed', columns='tag', values='RankIC')
    assert list(fr.index) == S16
    new_m = (fr.graph_gat - fr.graph_gat_rand).loc[S10].values
    r, p = stats.pearsonr(old_m, new_m)
    say('C16 匹配对照 真实图 − 随机图，seeds 0–9：设计阶段（O09 对 O07/O08，旧协议 619 天）均值 %+.5f（%d/10 为正）；'
        '正式（U05 对 U04，%s）均值 %+.5f（%d/10 为正）；逐种子增益 Pearson r=%.3f（p=%.2g）'
        % (old_m.mean(), int((old_m > 0).sum()), lab, new_m.mean(), int((new_m > 0).sum()), r, p))

# C17（2026-10-13 新增）服务器补实验（V02、V03、P09、U12、U13）。这些目录不在 backup_server/ 下，C1、C12、C15 不扫描它们，
#   在这里逐目录核对：每个 tag 的种子恰为 0–15（正式）或 0（复现门、预检）、轮数、权重、日志与逐日文件齐全、GPU、
#   私有生成器种子 s + 7919、复现门与预检的 PASS 记录；并按 timestamp − time_sec 给出各批的运行时段与进程小时。
GPU13, TORCH13 = 'NVIDIA GeForce RTX 5090', '2.9.1+cu128'
NEWDIRS = [   # (目录, 权重目录, 性质, tag 数, 所属批次)
    ('results_SPLIT300/_check', 'results_SPLIT300/model', 'check', 3, 'V02'),
    ('results_SPLIT300', 'results_SPLIT300/model', 'formal', 2, 'U12'),
    ('results_BB/results_BB300/_check', 'results_BB/results_BB300/_check/model', 'check', 2, 'V03'),
    ('results_BB/results_BB800/_check', 'results_BB/results_BB800/_check/model', 'check', 2, 'V03'),
    ('results_BB/results_BB300/_pre', 'results_BB/results_BB300/_pre/model', 'pre', 10, 'P09'),
    ('results_BB/results_BB800/_pre', 'results_BB/results_BB800/_pre/model', 'pre', 10, 'P09'),
    ('results_BB/results_BB300', 'results_BB/model', 'formal', 4, 'U13'),
    ('results_BB/results_BB800', 'results_BB/model', 'formal', 4, 'U13'),
]
used_new, spans, n_new = set(), {}, 0
for folder, wdir, kind, n_tag, bid in NEWDIRS:
    d = res_rows(folder)
    n_new += len(d)
    used_new |= set(int(s) for s in d.seed)
    want = S16 if kind == 'formal' else [0]
    g = d.groupby('tag').seed.apply(lambda s: sorted(int(x) for x in s))
    assert len(g) == n_tag and all(v == want for v in g), (folder, g.to_dict())
    ep = (1, 0) if kind == 'pre' else (25, 24)
    assert set(d.n_epoch) == {ep[0]} and set(d.stopped_at_epoch) == {ep[1]}, (folder, set(d.n_epoch), set(d.stopped_at_epoch))
    wmiss = [w for w in d.weight_file if not os.path.exists(os.path.join(wdir, os.path.basename(w)))]
    assert not wmiss, (folder, wmiss)
    logs = sorted(glob.glob(os.path.join(folder, '*.log')))
    daily = (glob.glob(os.path.join(folder, '*_daily.csv')) if folder.startswith('results_SPLIT300')
             else glob.glob(os.path.join(folder, 'daily', '*.csv')))
    assert len(logs) == len(d) and len(daily) == len(d), (folder, len(logs), len(daily), len(d))
    if folder.startswith('results_BB'):
        assert set(d.gpu) == {GPU13} and set(d.torch) == {TORCH13} and len(set(d.code_md5)) == 1, folder
        assert len(glob.glob(os.path.join(folder, 'preds', '*.npz'))) == len(d) + 1, folder      # 每任务一个 + _labels.npz
        si, ns = d[d.shared_init.astype(str) == 'True'], d[d.shared_init.astype(str) != 'True']
        assert (si.branch_gen_seed.astype(int) == si.seed.astype(int) + GEN_OFFSET).all() and ns.branch_gen_seed.isna().all(), folder
        gen_txt = '；对齐 %d 个 branch_gen_seed = s + %d、不对齐 %d 个为空' % (len(si), GEN_OFFSET, len(ns))
    else:
        for lf in logs:   # run_split.py 每个任务日志的 [split] 行记 torch 与 GPU
            t = open(lf, encoding='utf-8', errors='replace').read()
            assert ('torch %s，GPU %s' % (TORCH13, GPU13)) in t, lf
            if '_init_si_' in lf:
                assert 'align_mode=init:' in t and '私有生成器' not in t, lf
            if '_stream_si_' in lf:
                assert 'align_mode=stream:' in t and '分支的 dropout 改用私有生成器' in t, lf
        gen_txt = '；日志 [split] 行 torch / GPU 全部为 %s / %s' % (TORCH13, GPU13)
    ts_ = pd.to_datetime(d.timestamp) - pd.to_timedelta(d.time_sec.astype(float), unit='s')
    s0, s1, ph = ts_.min(), pd.to_datetime(d.timestamp).max(), d.time_sec.astype(float).sum() / 3600
    sp = spans.setdefault(bid, [s0, s1, 0.0])
    sp[0], sp[1], sp[2] = min(sp[0], s0), max(sp[1], s1), sp[2] + ph
    say('C17 %-32s %3d 个结果、%2d 个 tag，每个 tag 种子恰为 %s；n_epoch %d、stopped_at %d；权重 %d/%d、日志 %d、逐日 %d%s'
        % (folder, len(d), n_tag, rng_str(want), ep[0], ep[1], len(d) - len(wmiss), len(d), len(logs), len(daily), gen_txt))
# 复现门与预检的 PASS 记录（只读）
import json as _json
sp_pass = _json.load(open('results_SPLIT300/_check/PASS', encoding='utf-8'))
sp_code = _json.load(open('results_SPLIT300/CODE.json', encoding='utf-8'))
assert sp_pass['passed'] is True and sp_pass['epochs'] == 25 and sp_pass['gpu'] == GPU13 and sp_pass['torch'] == TORCH13
assert sp_pass['code'] == sp_code and len(sp_pass['lines']) == 3 and all(x.startswith('通过') for x in sp_pass['lines'])
say('    results_SPLIT300/_check/PASS：passed，%s，%d 轮，%s，torch %s；3 行全部「通过」；代码 md5 与 CODE.json 相同'
    % (sp_pass['time'], sp_pass['epochs'], sp_pass['gpu'], sp_pass['torch']))
for U in ('300', '800'):
    pc = _json.load(open('results_BB/results_BB%s/_check/PASS.json' % U, encoding='utf-8'))
    pp = _json.load(open('results_BB/results_BB%s/_pre/PASS.json' % U, encoding='utf-8'))
    md5 = set(res_rows('results_BB/results_BB%s' % U).code_md5)
    assert pc['passed'] is True and pp['passed'] is True and not pp['fails'] and pc['gpu'] == pp['gpu'] == GPU13
    assert {pc['code_md5'], pp['code_md5']} == md5 and pc['train_days'] == 0 and pp['train_days'] == 0
    assert all(all(v['equal'].values()) and v['weights']['n_diff'] == 0 for v in pc['details'].values())
    say('    results_BB%s：_check/PASS.json passed（%s；%s 四个指标逐位相等、权重 %s 个张量不同 0）；_pre/PASS.json passed（%s，fails 空）；'
        '代码 md5 %s 与正式结果行相同' % (U, pc['time'], '、'.join(pc['backbones']),
                                  ' / '.join(str(v['weights']['n']) for v in pc['details'].values()), pp['time'], pc['code_md5']))
# 服务器补实验的分支私有生成器：源码里的偏移（只读文本）
assert 'int(self.seed)) + 7919' in open('master.py', encoding='utf-8').read()
assert re.search(r'^BRANCH_GEN_OFFSET = 7919$', open('baselines.py', encoding='utf-8').read(), re.M)
say('    分支 dropout 私有生成器种子 s + %d：master.py _private_branch_dropout（U08–U10 的 _si 臂、U12 的 stream 臂）与 baselines.py '
    'BRANCH_GEN_OFFSET（U13 与 P09 的 _ffn_si 臂）；init 臂不设私有生成器（日志无此行）' % GEN_OFFSET)
# 第 0 轮训练损失：复现门（V03，与 V02 共 7 个训练进程同时运行）与预检（P09，与 U12 同时，最多 16 个）中基线 seed 0 逐位相同；V02 的 base 与 U01 日志
same0 = []
for U in ('300', '800'):
    for bb_ in ('gru221', 'transformer221'):
        a_ = pd.read_csv('results_BB/results_BB%s/_check/%s_0.csv' % (U, bb_), float_precision='round_trip').iloc[0].train_loss_ep0
        b_ = pd.read_csv('results_BB/results_BB%s/_pre/%s_0.csv' % (U, bb_), float_precision='round_trip').iloc[0].train_loss_ep0
        same0.append(a_ == b_)
say('    第 0 轮训练损失：基线 seed 0 在 V03（复现门）与 P09（预检，与 U12 同时运行）中逐位相同 %d/4；V02 base_repro %s，'
    'results_csi300/base_0.log %s' % (sum(same0), ep0('results_SPLIT300/_check/base_repro_0.log'),
                                     ep0('backup_server/results_csi300/base_0.log')))
assert all(same0)
hit_new = sorted(used_new & set(range(16, 32)))
assert used_new <= set(S16) and not hit_new
say('    新目录共 %d 个结果文件，用过的种子 %s；种子 16–31 用过的：%s' % (n_new, rng_str(used_new), hit_new if hit_new else '无'))
for bid in ('V02', 'V03', 'P09', 'U12', 'U13'):
    s0, s1, ph = spans[bid]
    say('    %s 运行时段（timestamp − time_sec 推算的首个开始 – 末个完成）%s – %s，%.2f 进程小时'
        % (bid, s0.strftime('%m-%d %H:%M:%S'), s1.strftime('%m-%d %H:%M:%S'), ph))
a0 = min(v[0] for v in spans.values()); a1 = max(v[1] for v in spans.values())
say('    服务器补实验合计：%s – %s（%.2f 小时），%.2f 进程小时（各任务 time_sec 之和）'
    % (a0.strftime('%m-%d %H:%M:%S'), a1.strftime('%m-%d %H:%M:%S'), (a1 - a0).total_seconds() / 3600,
       sum(v[2] for v in spans.values())))

# ------------------------------------------------------------------ 写 CSV
HEAD = ['编号', '阶段', '用途', '协议（轮数 / 早停 / 学习率）', '股票池', '配置（tag）', '记录条数', '种子', '首条记录时间', '末条记录时间',
        '时间来源与说明', 'n_epoch（记录）', 'stopped_at_epoch（记录，0 起索引）', 'lr（记录）', '硬件', '权重位置', '结果位置',
        '决策所用数据窗口', '性质', '影响的决策', '论文与台账', '与设计阶段种子的重叠', '备注']
with open('seed_registry.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(HEAD)
    for r in rows:
        seeds_txt = rng_str(r['seeds_set'])
        if r['id'] == 'L01':
            seeds_txt = '0；' + ' '.join(str(s) for s in SEEDCHK)
        tn = r['tsrc'] + ('；' + TNOTE[r['id']] if r['id'] in TNOTE else '')
        w.writerow([r['id'], r['stage'], r['purpose'], r['proto'], r['univ'], r['cfg'], r['n_rec'], seeds_txt, r['t0'], r['t1'],
                    tn, r['ep'], r['stop'], r['lr_rec'], r['hw'], r['wt'], r['out'], r['win'], r['kind'], r['dec'], r['refs'],
                    r['overlap'], r['note']])
say('')
say('写出 seed_registry.csv：%d 批（设计 %d、正式 %d、检查 %d、预检 %d、作废 %d、其他 %d）'
    % (len(rows), sum(r['kind'] in KIND_DESIGN for r in rows), sum(r['kind'].startswith('正式') for r in rows),
       sum(r['kind'].startswith('检查') for r in rows), sum(r['kind'] == '预检' for r in rows),
       sum(r['kind'] == '作废' for r in rows),
       len(rows) - sum(r['kind'] in KIND_DESIGN or r['kind'].startswith('正式') or r['kind'].startswith('检查')
                       or r['kind'] in ('预检', '作废') for r in rows)))
n_train = sum(int(r['n_rec']) for r in rows if r['n_rec'] != '')
say('其中有逐次记录的训练（experiments.csv 与结果文件）共 %d 次' % n_train)
OUT.close()
