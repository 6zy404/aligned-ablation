"""复现核对（复现包用）。
2026-10-11 改为 611 天流水线（审计清单 #70）：切换后 verify_all.py、paper_tables.py、paper_results_tables.py、paper_figs.py
只在 MASTER/w611/ 下运行（在 MASTER/ 下会拒绝），冻结的 619 天台账由 verify_all_619.py 在 MASTER/ 下核对。
旧版在 MASTER/ 下重跑 619 天分析脚本，这些输出已不是论文数字的出处；而且 analyze_S / analyze_SI 是追加写，
反复运行会在 MASTER/ 的输出里叠出重复块（现各有 3 个 csi300 块）。
做什么：
  1. 读 数字台账.md，列出每条引用的脚本、是否存在、在哪台机器上运行、在哪个目录下运行；
  2. 按 REPRODUCE.md 第四节的顺序，在各自的目录下逐个运行本机 CPU 能跑的步骤（GPU 步骤只列出、不运行）：
       build_w611.py（MASTER/）→ run_w611.sh 的各步（w611/）→ 改过的脚本（w611/；data_stats / graph_stats 在 MASTER/ 下
       用 MASTER_TEST_START=declared）→ r3_*.py（MASTER/）→ 表与图（w611/）→ 核对 paper/ 与 w611/paper/ 一致
       → verify_all.py（w611/，611 天台账）→ verify_all_619.py（MASTER/，冻结的 619 天台账）；
  3. 判定：退出码非 0 即失败。两个核对脚本另须打印「共核对」汇总行，其中「不一致 N」「缺少文件 N」都为 0，
     且「汇总（窗口 …）」与预期窗口相同；只解析这一行。其他脚本输出里的「不一致」字样不参与判定
     （例如 r3_time.py 打印「32 格中不一致 1 格」，是 KV 与模拟临界值的比较，不是失败）；
  4. 记录本机环境（pip freeze → requirements_local.txt），结果写 REPRODUCE_status.md；有失败项时以退出码 1 结束。
用法（在 MASTER/ 下）：python repro_check.py [--dry-run] [关键字 ...]
  --dry-run：不运行任何步骤，只写计划与台账引用表（REPRODUCE_status_dryrun.md；2026-10-13 起不写 REPRODUCE_status.md），不写 requirements_local.txt；
  关键字：只运行命令中含任一关键字的步骤（如 verify_all、r3_time；w611 选出全部在 w611/ 下运行的步骤；paper 另选中
  paper/ 与 w611/paper/ 的核对），其余记「未选」。
副作用：重写 w611/ 与 r3_out/ 下各步的输出（与 run_w611.sh、各脚本单独运行相同）；paper/ 只核对、不改动；
  verify_all_619.py 写出的 MASTER/verify_report.csv 运行后恢复原件，新报告另存为 verify_report_619_rerun.csv。
  全部 CPU 步骤合计约 7.5 小时（2026-10-12 实测 7 小时 32 分：ens_compare.py 两池与 ens_si.py 单线程共约 6.7 小时，
  verify_all.py 在 w611/ 中约 13 分钟，r3_timing.py 约 4 分钟）。
备份清单不在这里核对：本脚本会重写输出文件，跑完后清单必然不符。正确顺序：先 python repro_check.py，再 python make_manifest.py。
2026-10-12（第五轮，审计清单 #71）：新增 4 步——paper_robust.py 在 MASTER/ 下按 619 天重跑（排在 r3_portfolio.py 之前：其 619 对照块
  与 MASTER/robust_metrics.csv 做 1e-12 核对，该文件须由新版 paper_robust.py（最大回撤含初始净值 1）生成；会覆盖 MASTER/ 下的
  robust_output.txt、robust_metrics.csv、robust_subperiod.csv），以及 r3_design_seeds.py（#73）、r3_industry_stockday.py（#74）、
  r3_crossmachine.py（#75）。
2026-10-13（服务器补实验已运行，审计清单 #74）：新增 1 个伪步骤与 3 步（都在 MASTER/ 下、只用 CPU，合计约 10 秒）——
  CHECK_FROZEN：按 补实验分析计划.md 第 9 节核对其末行记下的 5 个 SHA-256（计划本身算末行之前的字节；analyze_split.py、
  analyze_backbone.py、r3_plan_seeds.py、r3_out/plan_seeds_output.txt 算全文），任一不符即判失败（只读）；
  r3_plan_seeds.py：其输出 r3_out/plan_seeds_output.txt 被上述哈希冻结，所以用 keep 运行后放回原件、新输出另存 plan_seeds_output_rerun.txt，
  并以 same=True 要求新输出与原件逐字节相同（2026-10-13 在 内部复核记录 副本中重跑核对过：逐字节相同）；
  analyze_split.py（实验 4，台账 #81）、analyze_backbone.py --root results_BB（实验 5，台账 #82；不要用默认的 --root backup_server）：
  读拷回本机的 results_SPLIT300/、results_BB/ 与 w611/、preds/、r3_out/designs.csv（所以排在 r3_designs.py 之后），重写 r3_out/ 下各自的输出；
  2026-10-13 重跑（输出写 内部复核记录）：两者的 csv 与现有 r3_out/ 文件逐字节相同，文本输出只差首行时间与输出路径行。"""
import csv, hashlib, os, re, subprocess, sys, time   # hashlib：2026-10-13 CHECK_FROZEN 用

ROOT = os.path.dirname(os.path.abspath(__file__))
W611 = os.path.join(ROOT, 'w611')
PY = sys.executable

# 运行在哪台机器上（与目录无关）
SERVER = {'run_B.py', 'run_B800.py', 'run_F.py', 'v01_seed.py', 'run_pool.py', 'daily_ic.py', 'run_S.py', 'run_SI.py',
          'run_E.py', 'run_X.py', 'run_D.py',
          'run_split.py', 'run_backbone.py'}   # GPU RTX 5090（训练）；2026-10-13 加两项补充实验（同日已在服务器上运行，审计清单 #74）
LOCAL_GPU = {'build_preds.py', 'r3_dualwin.py', 'leak_test.py', 'probe_stopping.py', 'graph_swap_test.py',
             'r3_ind_variants.py', 'r3_swap_fixed.py', 'r3_valid.py', 'seedchk.py', 'verify_weights.py', 'verify_weights800.py',
             'test_shared_init.py', 'test_bitwise_25.py', 'test_hw_seed1.py', 'test_extra_ffn.py', 'test_new_arms.py',
             'diversity.py', 'r3_ind_label_sensitivity.py', 'test_align_split.py', 'test_backbone_ffn.py'}   # 本机 RTX 5060 Ti
GPU_619_ONLY = {'ens_fix.py', 'ens_compare.py', 'div_new.py', 'ens_si.py'}   # MASTER/ 下推理（GPU）；w611/ 下只读镜像中的预测（CPU）
OLD_PROTOCOL = {'final300.py', 'perf.py', 'verdict16.py', 'swa16.py', 'colas_check.py', 'ep12.py'}    # 读 experiments.csv 等早期文件


class Step:
    """一步。d：运行目录（'MASTER' 或 'w611'）；out：标准输出重定向到的文件（相对运行目录，同 shell 的 >）；
    env：附加环境变量；verify：核对脚本的预期窗口（「汇总（窗口 …）」里的文字）；fresh：运行前清空的追加写输出
    （同 run_w611.sh 的 rm -f）；keep：(被覆盖的文件, 新文件另存名)，运行后恢复原件；gpu：只列出、不运行；
    same（2026-10-13）：与 keep 合用，要求新文件与原件逐字节相同，否则判失败（用于被 SHA-256 冻结的输出）。"""
    def __init__(self, d, script, args=(), out=None, env=None, verify=None, fresh=(), keep=None, gpu=False, note='', same=False):
        self.d, self.script, self.args, self.out, self.env = d, script, list(args), out, env or {}
        self.verify, self.fresh, self.keep, self.gpu, self.note = verify, list(fresh), keep, gpu, note
        self.same = same

    def cmd(self):
        envs = ''.join('%s=%s ' % kv for kv in self.env.items())
        s = ('python %s' % self.script) if self.d == 'MASTER' else ('cd w611 && %spython ../%s' % (envs, self.script))
        if self.d == 'MASTER':
            s = envs + s
        s += ''.join(' ' + a for a in self.args)
        if self.out:
            s += ' > ' + self.out + (' 2>&1' if self.gpu else '')
        return s


COMPARE = 'COMPARE_PAPER'    # 伪步骤：核对 paper/ 与 w611/paper/
FROZEN = 'CHECK_FROZEN'      # 伪步骤（2026-10-13）：核对 补实验分析计划.md 末行记下的 SHA-256
PLAN = '补实验分析计划.md'
PSEUDO = {COMPARE: 'COMPARE paper', FROZEN: 'CHECK_FROZEN 补实验分析计划 r3_plan_seeds analyze_split analyze_backbone'}   # 关键字选择用
U2 = ('csi300', 'csi800')
FRESH = ['analyze_%s_output.txt' % k for k in ('S', 'SI', 'E', 'X', 'DM')]
STEPS = [
    # 0. 预测库（GPU）与 611 天镜像
    Step('MASTER', 'build_preds.py', ['csi300'], gpu=True, note='统一预测库 preds/；逐种子 619 天 RankIC 对服务器记录（容差 2e-4）'),
    Step('MASTER', 'build_preds.py', ['csi800'], gpu=True),
    Step('MASTER', 'build_w611.py', note='611 天镜像 w611/（由 preds/ 重算结果文件、逐日 IC、集成用 npz）'),
    # 1. run_w611.sh 的各步（顺序与输出文件同该脚本）
    Step('w611', 'analyze_universe.py', ['backup_server/results_csi300', 'csi300'], out='analyze_universe_csi300.txt'),
    Step('w611', 'analyze_universe.py', ['backup_server/results_csi800', 'csi800'], out='analyze_universe_csi800.txt'),
    Step('w611', 'analyze_B.py', out='analyze_B_output.txt'),
    Step('w611', 'analyze_B800.py', out='analyze_B800_output.txt'),
] + [Step('w611', 'analyze_%s.py' % k, [U], fresh=FRESH if (U, k) == ('csi300', 'S') else ())
     for U in U2 for k in ('S', 'SI', 'E', 'X', 'DM')] + [
    Step('w611', 'analyze_D.py', out='analyze_D_output.txt'),
    Step('w611', 'analyze_F.py', out='analyze_F_output.txt'),
    Step('w611', 'sd_ci.py', out='sd_ci_output.txt'),
    # 2. 改过的脚本（w611/ 中只读镜像，不推理）；数据与行业图统计在 MASTER/ 下按声明窗口
    Step('w611', 'ens_fix.py', out='ens_fix_output.txt'),
    Step('w611', 'div_new.py', out='div_new_output.txt'),
    Step('w611', 'ens_compare.py'),
    Step('w611', 'ens_compare.py', ['--universe', 'csi800']),
    Step('w611', 'ens_si.py'),
    Step('w611', 'paper_backtest.py'),
    Step('w611', 'paper_robust.py'),
    Step('w611', 'lookahead_check.py'),
    Step('w611', 'analyze_bootstrap.py', out='analyze_bootstrap_stdout.log'),
    Step('w611', 'review_fix.py', out='review_fix_stdout.log'),
    Step('w611', 'review_stats.py'),
    Step('MASTER', 'data_stats.py', env={'MASTER_TEST_START': 'declared'}),
    Step('MASTER', 'graph_stats.py', env={'MASTER_TEST_START': 'declared'}),
    # 3. GPU：经 r3_dualwin 同时记 619 / 611 两种窗口（w611/），以及三个推理脚本（MASTER/）
    Step('w611', 'r3_dualwin.py', ['../leak_test.py'], env={'MASTER_TEST_START': '2020-07-01'}, out='leak_test_output.txt', gpu=True,
         note='训练 10 轮，约 29 分钟'),
    Step('w611', 'r3_dualwin.py', ['../probe_stopping.py'], env={'MASTER_TEST_START': 'declared'}, out='probe_stopping_run.log',
         gpu=True, note='训练 40 轮，约 1.5 小时'),
    Step('w611', 'r3_dualwin.py', ['../graph_swap_test.py', '--universe', 'csi300'], env={'MASTER_TEST_START': '2020-07-01'},
         out='graph_swap_run_csi300.log', gpu=True, note='graph_swap_test.py 追加写 graph_swap_output.txt，完整重跑前先移走旧文件'),
    Step('w611', 'r3_dualwin.py', ['../graph_swap_test.py', '--universe', 'csi800'], env={'MASTER_TEST_START': '2020-07-01'},
         out='graph_swap_run_csi800.log', gpu=True, note='约 2 小时'),
    Step('MASTER', 'r3_ind_variants.py', out='r3_out/ind_variants_stdout.log', gpu=True),
    Step('MASTER', 'r3_swap_fixed.py', out='r3_out/swap_fixed_stdout.log', gpu=True),
    Step('MASTER', 'r3_valid.py', out='r3_out/valid_stdout.log', gpu=True),
    Step('MASTER', 'r3_ind_label_sensitivity.py', out='r3_out/ind_label_sensitivity_stdout.log', gpu=True,
         note='台账 #77；约 6.6 分钟（2026-10-13 补列）'),
    # 4. r3_*.py（MASTER/，CPU；r3_portfolio / r3_time 在 paper_robust 之后，r3_table7 在 analyze_D / analyze_bootstrap 之后，
    #    r3_graph_swap_chk / r3_probe 读第 3 步 GPU 运行的输出）
    Step('MASTER', 'r3_designs.py'),
    Step('MASTER', 'r3_equiv.py'),
    Step('MASTER', 'r3_seedchk.py'),
    Step('MASTER', 'r3_hardware.py'),
    Step('MASTER', 'r3_subset.py'),
    Step('MASTER', 'r3_subset_spread.py'),   # 2026-10-11：图 3 子集分布（#37、#47(d)），读 w611 结果与 619 天 SWA 原始文件
    # 2026-10-12（第五轮，台账 #61）：r3_portfolio.py 的 619 对照块与 MASTER/robust_metrics.csv 做 1e-12 核对，
    # 该文件须由新版 paper_robust.py（最大回撤含初始净值 1）在 MASTER/ 下按 619 天生成，所以排在 r3_portfolio.py 之前
    Step('MASTER', 'paper_robust.py', note='619 天，只供 r3_portfolio.py 的 619 对照块核对；覆盖 MASTER/robust_output.txt、'
                                            'robust_metrics.csv、robust_subperiod.csv'),
    Step('MASTER', 'r3_portfolio.py'),
    Step('MASTER', 'r3_time.py'),
    Step('MASTER', 'r3_table7.py', out='r3_out/table7_stdout.log'),
    Step('MASTER', 'r3_timing.py'),
    Step('MASTER', 'r3_industry_06a.py'),
    Step('MASTER', 'r3_industry_06b.py'),
    Step('MASTER', 'r3_industry_06b_ci.py'),
    Step('MASTER', 'r3_industry_06c.py'),
    Step('MASTER', 'r3_industry_avail.py'),
    # 2026-10-12（第五轮）：#73 读 experiments.csv 与第 1 节 analyze_SI 的 w611/analyze_SI_{csi300,csi800}.csv；
    # #74 读 industry_raw.csv 与 preds/{U}_base.npz；#75 读 preds/csi300_{local_base,base,graph_gat,graph_gat_si}.npz
    Step('MASTER', 'r3_design_seeds.py', note='台账 #73；约 1 秒'),
    Step('MASTER', 'r3_industry_stockday.py', note='台账 #74；约 8 秒'),
    Step('MASTER', 'r3_crossmachine.py', note='台账 #75；约 18 秒'),
    # 2026-10-13：种子用途登记表（#78 的出处）与最小对齐示例（CPU，玩具数据，不进论文数字）
    # 2026-10-13 更正备注：r3_seed_registry.py 只重写 seed_registry.csv 与 r3_out/seed_registry_output.txt（种子用途登记表.md 为手写）；
    #   同日起另读 results_SPLIT300/、results_BB/（服务器补实验，核对 C17）
    Step('MASTER', 'r3_seed_registry.py', note='台账 #78；约 5 秒；重写 seed_registry.csv、r3_out/seed_registry_output.txt'
                                                '（种子用途登记表.md 为手写，不重写）；另读 results_SPLIT300/、results_BB/（C17）'),
    Step('MASTER', 'align_minimal.py', out='r3_out/align_minimal_output.txt', note='最小对齐示例，约 45 秒；末行 ALL CHECKS PASSED'),
    # 2026-10-13：服务器补实验（实验 4 拆分对齐、实验 5 换主干）的本机分析。先核对 补实验分析计划.md 末行冻结的 SHA-256，
    #   再按计划第 1 节、5.1、5.2 运行；两个分析脚本读 r3_out/designs.csv（r3_designs.py 的输出），须排在其后
    Step(None, FROZEN, note='补实验分析计划.md 第 9 节：计划本身（末行之前的字节）与 analyze_split.py、analyze_backbone.py、'
                            'r3_plan_seeds.py、r3_out/plan_seeds_output.txt 的 SHA-256 须与计划末行相同；只读'),
    Step('MASTER', 'r3_plan_seeds.py', keep=('r3_out/plan_seeds_output.txt', 'r3_out/plan_seeds_output_rerun.txt'), same=True,
         note='补实验分析计划.md 第 1 节的数字，约 1 秒；输出被计划末行 SHA-256 冻结：运行后放回原件，新输出另存 '
              'plan_seeds_output_rerun.txt，与原件逐字节不同即判失败'),
    Step('MASTER', 'analyze_split.py', out='r3_out/analyze_split_stdout.log',
         note='实验 4（台账 #81），约 2 秒；读 results_SPLIT300/（含 _check/PASS、CODE.json）与 w611/、preds/；重写 '
              'r3_out/analyze_split_output.txt、_stats.csv、_csi300.csv；门不过退出码 1，缺种子退出码 2'),
    Step('MASTER', 'analyze_backbone.py', ['--root', 'results_BB'], out='r3_out/backbone_stdout.log',
         note='实验 5（台账 #82），约 4 秒；必须 --root results_BB（默认 backup_server 下没有新臂）；重写 r3_out/backbone_output.txt、'
              'backbone.csv、backbone_summary.csv；复现标记、代码 md5、GPU 不符退出码 3，缺种子退出码 2'),
    Step('MASTER', 'r3_graph_swap_chk.py', out='r3_out/graph_swap_chk_stdout.log'),
    Step('MASTER', 'r3_probe.py', out='r3_out/probe_stdout.log'),
    # 5. 表与图（w611/，写 w611/paper/）；paper_results_tables 需 review_fix、analyze_bootstrap、r3_table7、paper_robust 的输出
    Step('w611', 'paper_tables.py', out='paper_tables_stdout.log'),
    Step('w611', 'paper_results_tables.py', out='paper_results_tables_stdout.log'),
    Step('w611', 'paper_figs.py', out='paper_figs_output.txt'),
    # 2026-10-13：补实验两张附录表（台账 #81 #82），在 MASTER/ 下运行、写 w611/paper/，再由下一步与 paper/ 核对
    Step('MASTER', 'paper_extra_tables.py', ['w611/paper'], note='表 7、表 10；读 r3_out/analyze_split_stats.csv、backbone_summary.csv 与原始结果文件'),
    # 6. paper/ 中的副本须与刚生成的 w611/paper/ 一致（本脚本只核对，复制见 REPRODUCE.md 第四节第 6 步）
    Step(None, COMPARE),
    # 7. 两本台账的独立重算
    Step('w611', 'verify_all.py', verify='611 天，首日 2020-07-01'),
    Step('MASTER', 'verify_all_619.py', verify='619 天，首日 2020-06-17', keep=('verify_report.csv', 'verify_report_619_rerun.csv')),
]

# 论文用的表与图：w611/paper/ 生成，复制到 paper/（table_seeds.tex 由 build_w611.py 从 paper/ 拷入，不核对）
PAPER_FILES = ['tables.tex', 'table_main.tex', 'table_portfolio.tex', 'table_subperiod.tex', 'table_daily.tex', 'table_split.tex', 'table_backbone.tex',
               'table_A.csv', 'table_B.csv', 'fig_numbers.csv'] + \
              ['fig_%s.%s' % (f, e) for f in ('matched', 'pairing', 'subsample', 'ensemble', 'ensemble_curve', 'diversity')
               for e in ('pdf', 'png')]


def judge(rc, stdout, window=None):
    """2026-10-11：返回 (是否通过, 说明)。
    普通脚本：退出码 0 即通过（脚本自己的核对不符时以 SystemExit / 断言退出，退出码非 0）。
    核对脚本（window 不为 None）：另须有「共核对」汇总行，且其中「不一致 N」「缺少文件 N」都为 0，
    并且输出里有「汇总（窗口 <window>）」。只解析「共核对」行，报告表格与其他脚本里的「不一致」字样不会误配。
    verify_all.py 有不一致或缺少文件时退出码为 1；verify_all_619.py 有不一致时退出码仍为 0，只有缺少文件时为 1——两者都由此判出。"""
    why = [] if rc == 0 else ['退出码 %d' % rc]
    if window is not None:
        line = [x for x in stdout.splitlines() if '共核对' in x]
        m = re.search(r'不一致 (\d+)', line[-1]) if line else None
        n = re.search(r'缺少文件 (\d+)', line[-1]) if line else None
        if not (m and n):
            why.append('没有完整的「共核对」汇总行（运行未完成或格式改变）')
        else:
            if int(m.group(1)): why.append('不一致 %s' % m.group(1))
            if int(n.group(1)): why.append('缺少文件 %s' % n.group(1))
        if '汇总（窗口 %s）' % window not in stdout:
            why.append('窗口不是 %s' % window)
    return not why, '；'.join(why)


def _canon(path):
    """比较用的文件内容：matplotlib 在 PDF 里写入生成时间（/CreationDate），比较前抹去；其他文件逐字节。"""
    b = open(path, 'rb').read()
    if path.endswith('.pdf'):
        b = re.sub(rb'/CreationDate \(D:[^)]*\)', b'/CreationDate ()', b)
    return b


def compare_paper(root=ROOT):
    """返回 paper/ 与 w611/paper/ 不一致或缺失的文件列表（空表即一致）。"""
    bad = []
    for f in PAPER_FILES:
        a, b = os.path.join(root, 'w611', 'paper', f), os.path.join(root, 'paper', f)
        if not os.path.exists(a):
            bad.append(f + '（w611/paper/ 中没有）')
        elif not os.path.exists(b):
            bad.append(f + '（paper/ 中没有）')
        elif _canon(a) != _canon(b):
            bad.append(f)
    return bad


def check_frozen(root=ROOT):
    """2026-10-13：返回与 补实验分析计划.md 末行所记 SHA-256 不符或缺失的文件列表（空表即全部相同）。
    按计划第 9 节：计划本身算「最后一行之前的全部字节」，其余文件算全文。"""
    b = open(os.path.join(root, PLAN), 'rb').read()
    i = b.rstrip(b'\n').rfind(b'\n') + 1
    pairs = re.findall(r'([^\s；：]+) ([0-9a-f]{64})', b[i:].decode('utf-8'))
    if len(pairs) != 5 or pairs[0][0] != PLAN:
        return ['%s 末行的哈希记录（找到 %d 项，期望 5 项且第一项为计划本身）' % (PLAN, len(pairs))]
    bad = []
    for name, want in pairs:
        p = os.path.join(root, name)
        if not os.path.exists(p):
            bad.append(name + '（不存在）'); continue
        got = hashlib.sha256(b[:i] if name == PLAN else open(p, 'rb').read()).hexdigest()
        if got != want:
            bad.append('%s（%s… ≠ 记录 %s…）' % (name, got[:12], want[:12]))
    return bad


def run_step(st, env0, root=ROOT):
    """在 st 的目录下运行一步，返回 (退出码, 标准输出, 标准错误, 用时)。有 out 时标准输出直接写进该文件（同 shell 的 >）。"""
    cwd = root if st.d == 'MASTER' else os.path.join(root, 'w611')
    for f in st.fresh:   # 追加写的输出先清空，避免叠出重复块（同 run_w611.sh 的 rm -f）
        open(os.path.join(cwd, f), 'w').close()
    kept = None
    if st.keep and os.path.exists(os.path.join(cwd, st.keep[0])):
        kept = open(os.path.join(cwd, st.keep[0]), 'rb').read()
    argv = [PY, '-W', 'ignore', os.path.join(root, st.script)] + st.args
    env = dict(env0, **st.env)
    t0 = time.time()
    if st.out:
        with open(os.path.join(cwd, st.out), 'wb') as fo:
            p = subprocess.run(argv, cwd=cwd, env=env, stdout=fo, stderr=subprocess.PIPE)
        so = open(os.path.join(cwd, st.out), 'rb').read()
    else:
        p = subprocess.run(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        so = p.stdout
    dt = time.time() - t0
    rc, se = p.returncode, p.stderr
    if st.keep and os.path.exists(os.path.join(cwd, st.keep[0])):   # 新报告另存，原件放回
        new = open(os.path.join(cwd, st.keep[0]), 'rb').read()
        open(os.path.join(cwd, st.keep[1]), 'wb').write(new)
        if kept is not None:
            open(os.path.join(cwd, st.keep[0]), 'wb').write(kept)
            # 2026-10-13：same=True（冻结的输出）时新文件须与原件逐字节相同，否则以退出码 1 判失败（原件已放回）
            if st.same and new != kept:
                rc = rc or 1
                se += ('\n新输出 %s 与冻结的原件 %s 不同（原件已放回）' % (st.keep[1], st.keep[0])).encode('utf-8')
    if st.same and kept is None:   # 冻结的原件不存在：无从比较，判失败
        rc = rc or 1
        se += ('\n冻结的原件 %s 不存在' % st.keep[0]).encode('utf-8')
    dec = lambda b: b.decode('utf-8', errors='replace')
    return rc, dec(so), dec(se), dt


def report_rows(path, limit=20):
    """核对报告中状态为「**不一致**」或「缺少文件」的行。"""
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r.get('状态') in ('**不一致**', '缺少文件')]
    return rows[:limit]


def main(argv):
    dry = '--dry-run' in argv
    keys = [a for a in argv if not a.startswith('--')]
    # 2026-10-13：伪步骤（COMPARE、FROZEN）按 PSEUDO 中的关键字选择，其余按命令行
    chosen = lambda st: st.script in PSEUDO and (not keys or any(k in PSEUDO[st.script] for k in keys)) or \
        st.script not in PSEUDO and (not keys or any(k in st.cmd() for k in keys))

    # ---------- 一、台账引用的脚本
    s = open(os.path.join(ROOT, '数字台账.md'), encoding='utf-8').read()
    cited = {}
    for l in s.splitlines():
        if re.match(r'^\| *\d+b? *\|', l):
            # 2026-10-13：只按未转义的 | 切列（#53 #63 的格内有 \|，原来的 split('|') 会错列，漏掉 r3_time.py、r3_timing.py）
            c = [x.strip() for x in re.split(r'(?<!\\)\|', l.strip().strip('|'))]
            for f in re.findall(r'([A-Za-z_][A-Za-z0-9_]*\.py)', c[4] if len(c) > 4 else ''):
                if c[0] not in cited.setdefault(f, []):
                    cited[f].append(c[0])
    dirs = {}
    for st in STEPS:
        if st.script not in PSEUDO:
            dirs.setdefault(st.script, set()).add('MASTER/' if st.d == 'MASTER' else 'w611/')
            for a in st.args:   # r3_dualwin 包装的脚本
                if a.startswith('../') and a.endswith('.py'):
                    dirs.setdefault(a[3:], set()).add('w611/（经 r3_dualwin）')

    def where(f):
        if f in SERVER: return '服务器 GPU'
        if f in GPU_619_ONLY: return '本机 GPU（MASTER/，619 推理）；w611/ 中 CPU'
        if f in LOCAL_GPU: return '本机 GPU'
        return '本机 CPU'

    out = ['# 复现核对结果（自动生成：`python repro_check.py%s`，%s）\n' % (' --dry-run' if dry else '', time.strftime('%Y-%m-%d %H:%M')),
           '## 一、台账引用的脚本\n', '| 脚本 | 存在 | 运行位置 | 运行目录 | 备注 | 台账条目 |', '|---|---|---|---|---|---|']
    for f, nums in sorted(cited.items()):
        out.append('| `%s` | %s | %s | %s | %s | %s |' % (
            f, '是' if os.path.exists(os.path.join(ROOT, f)) else '**否**', where(f), '、'.join(sorted(dirs.get(f, []))) or '—',
            '早期协议 / 早期文件' if f in OLD_PROTOCOL else '', ', '.join('#' + n for n in nums)))
    early = ['experiments.csv', 'probe_stopping.json', 'model/performance.xlsx', 'preds/csi300_base.npz', 'preds/csi800_base.npz',
             'w611/ens_compare_preds.npz', 'w611/probe_stopping.json', 'w611/dualwin_graph_swap_test_universe_csi800.csv']
    out.append('\n输入与 GPU 产物是否在：' + '；'.join('`%s` %s' % (p, '在' if os.path.exists(os.path.join(ROOT, p)) else '**不在**')
                                            for p in early))

    # ---------- 二、611 天流水线
    out += ['\n## 二、611 天流水线（顺序同 REPRODUCE.md 第四节；本机 CPU 步骤逐个运行，GPU 步骤只列出）\n',
            '| # | 命令（MASTER/ 下执行） | 结果 | 用时 | 输出最后一行 / 说明 |', '|---|---|---|---|---|']
    env0 = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='-1')
    ok_all, n_run, n_fail, bad_rows = True, 0, 0, []
    for i, st in enumerate(STEPS, 1):
        label = '核对 `paper/` 与 `w611/paper/` 一致（%d 个文件；PDF 抹去生成时间后逐字节）' % len(PAPER_FILES) \
            if st.script == COMPARE else '核对 `%s` 末行的 SHA-256（计划与分析脚本冻结）' % PLAN \
            if st.script == FROZEN else '`%s`' % st.cmd().replace('|', '/')
        if st.gpu:
            out.append('| %d | %s | 需 GPU，未运行 | — | %s |' % (i, label, st.note)); continue
        if dry or not chosen(st):
            out.append('| %d | %s | %s | — | %s |' % (i, label, '未运行（--dry-run）' if dry else '未选', st.note)); continue
        n_run += 1
        if st.script == COMPARE:
            t0 = time.time(); diff = compare_paper(); dt = time.time() - t0
            ok, why = not diff, ('不一致：' + '、'.join(diff)) if diff else ''
            last = '全部一致' if not diff else '先按 REPRODUCE.md 第四节第 6 步把 w611/paper/ 的输出复制到 paper/'
        elif st.script == FROZEN:   # 2026-10-13
            t0 = time.time(); diff = check_frozen(); dt = time.time() - t0
            ok, why = not diff, ('不符：' + '、'.join(diff)) if diff else ''
            last = '5 个 SHA-256 全部与计划末行相同' if not diff else '冻结文件被改动：先查原因，计划与分析脚本不得改（改动记入偏离记录）'
        else:
            rc, so, se, dt = run_step(st, env0)
            ok, why = judge(rc, so, st.verify)
            lines = [x for x in (so + '\n' + se).splitlines() if x.strip() and 'Warning' not in x]
            last = next((x for x in reversed(lines) if '共核对' in x), None) if st.verify else None
            if last is None:
                last = (se.strip().splitlines() or [''])[-1] if rc else (lines[-1] if lines else '')
            if st.verify:
                rp = os.path.join(ROOT if st.d == 'MASTER' else W611, st.keep[1] if st.keep else 'verify_report.csv')
                bad_rows += [(st.script, r) for r in report_rows(rp)]
        ok_all &= ok; n_fail += not ok
        out.append('| %d | %s | %s | %.0f 秒 | %s |' % (i, label, '通过' if ok else '**失败（%s）**' % why, dt,
                                                    last.replace('|', '/')[:160]))
        print('%-3d %-70s %s %.0f 秒' % (i, (st.cmd() if st.script not in PSEUDO else
                                             'paper/ 与 w611/paper/' if st.script == COMPARE else PLAN + ' SHA-256')[:70],
                                         '通过' if ok else '失败：' + why, dt), flush=True)
    if bad_rows:
        out += ['\n### 核对报告中的「不一致」与「缺少文件」行（各报告最多 20 行）\n', '| 脚本 | 台账 | 项目 | 台账值 | 重算值 | 状态 |',
                '|---|---|---|---|---|---|']
        out += ['| `%s` | %s | %s | %s | %s | %s |' % (f, r['台账'], r['项目'].replace('|', '/'), r['台账值'], r['重算值'], r['状态'])
                for f, r in bad_rows]

    # ---------- 三、环境
    if dry:
        out.append('\n## 三、环境\n\n--dry-run 未运行 pip freeze；本机环境见现有 `requirements_local.txt`，服务器环境见 `backup_server/setup.sh`。')
        # 2026-10-13：原文「自 611 天切换以来尚未完整运行过」已过时，改指 10-12 的完整运行
        out.append('\n**总结：--dry-run，未运行任何步骤。** 上一次完整运行为 2026-10-12（611 天流水线，56 个 CPU 步骤全部通过，'
                   '见 `REPRODUCE_status.md` 与 `REPRODUCE_status_20261012_run.log`）；此后新增的步骤尚未在完整运行中跑过。')
    else:
        freeze = subprocess.run([PY, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
        open(os.path.join(ROOT, 'requirements_local.txt'), 'w', encoding='utf-8').write(freeze)
        out.append('\n## 三、环境\n\n本机环境已写入 `requirements_local.txt`（%d 个包）；服务器环境见 `backup_server/setup.sh`。'
                   % len(freeze.splitlines()))
        part = '' if not keys else '（只运行了含关键字 %s 的 %d 步）' % (' / '.join(keys), n_run)
        out.append('\n**总结：本机 CPU 步骤%s %s。**' % (part, '全部通过' if ok_all else '有 %d 步失败，见上表' % n_fail))
    # 2026-10-13：--dry-run 改写 REPRODUCE_status_dryrun.md，不再覆盖完整运行留下的 REPRODUCE_status.md
    #   （10-13 曾因此覆盖一次 10-12 的完整运行结果；那次的逐步记录见 REPRODUCE_status_20261012_run.log）
    sname = 'REPRODUCE_status_dryrun.md' if dry else 'REPRODUCE_status.md'
    open(os.path.join(ROOT, sname), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print('写入 %s%s；%s' % (sname, '' if dry else '、requirements_local.txt',
                                            '--dry-run' if dry else ('全部通过' if ok_all else '有失败项')))
    return 0 if (dry or ok_all) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
