"""台账 #48（b）硬件差异，按 611 天重算；另附数据文件指纹（2026-10-10，第三份审阅意见 08 (iv)(v) 复现材料）。
(1) 本机 RTX 5060 Ti 按统一协议训练 25 轮的原版 MASTER（preds tag local_base：seed 0 = preSI/t25_0.pkl，
    即 test_bitwise_25.py 存下的门控为 0 的容量分支模型，预测与原版逐位相同；seed 1 = preSI/hw_1.pkl，test_hw_seed1.py）
    减去服务器 RTX 5090 训练的 MASTER（preds tag base 的 seed 0、1）。两边都在本机推理，差异只来自训练所在的 GPU 型号。
    报告 611 天（主口径）与 619 天（旧口径）的 RankIC / IC 及差值，并换算成 16 个服务器种子 RankIC 的 SD 倍数。
    619 天另与原始记录核对：本机 0.066686（test_bitwise_25_output.txt）、0.060972（test_hw_output.txt），
    服务器 = preds/csi300_base.npz 的 rec_ric619（results_csi300/base_{0,1}.csv 记录值）。
(2) data/opensource 六个 pkl 的 sha256、字节数与修改时间（与窗口无关）。
输入：preds/csi300_local_base_daily.csv、preds/csi300_base_daily.csv、preds/csi300_base.npz、data/opensource/*.pkl；
      611 天另与 w611/backup_server/results_csi300/base_{0,1}.csv 核对。
输出：r3_out/hardware_output.txt
用法：在 MASTER/ 下 python r3_hardware.py"""
import datetime, glob, hashlib, os, re
import numpy as np, pandas as pd

START = '2020-07-01'
OUT = 'r3_out'
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(s)


def per_seed(path, window):
    d = pd.read_csv(path)
    if window == '611':
        d = d[d.date >= START]
    n = 611 if window == '611' else 619
    g = d.groupby('seed')
    assert g.size().eq(n).all(), (path, window, g.size().unique())
    if window == '611':
        assert (g.date.min() == START).all()
    return g.RIC.mean(), g.IC.mean()


say('=' * 100)
say('(1) #48 硬件差异：本机 5060 Ti 训练 − 服务器 5090 训练（同为原版 MASTER、CSI300、统一协议 25 轮；都在本机推理）')
say('=' * 100)
RES = {}
for w in ('611', '619'):
    lr, li = per_seed('preds/csi300_local_base_daily.csv', w)
    sr, si = per_seed('preds/csi300_base_daily.csv', w)
    assert list(lr.index) == [0, 1] and list(sr.index) == list(range(16))
    sd = sr.std(ddof=1)
    say('-- %s 天%s' % (w, '（主口径，2020-07-01..2022-12-30）' if w == '611' else '（旧口径，含 06-17..06-30，仅脚注）'))
    say('  服务器 16 个种子 RankIC：均值 %.5f，SD %.5f' % (sr.mean(), sd))
    for s in (0, 1):
        dr, di = lr[s] - sr[s], li[s] - si[s]
        RES[w, s] = dr
        say('  seed %d  RankIC 本机 %.6f  服务器 %.6f  差 %+.5f（%.2f 个种子 SD）| IC 本机 %.6f  服务器 %.6f  差 %+.5f'
            % (s, lr[s], sr[s], dr, dr / sd, li[s], si[s], di))
    say('  两个种子的差：%+.5f、%+.5f；|差| 均值 %.5f' % (RES[w, 0], RES[w, 1], (abs(RES[w, 0]) + abs(RES[w, 1])) / 2))
    if w == '611':
        for s in (0, 1):
            r = pd.read_csv('w611/backup_server/results_csi300/base_%d.csv' % s).RankIC.iloc[0]
            assert abs(r - sr[s]) < 1e-12, (s, r, sr[s])
        say('  核对：服务器 611 天值与 w611/backup_server/results_csi300/base_{0,1}.csv 一致')
    else:
        z = np.load('preds/csi300_base.npz')
        rec = dict(zip(z['seeds'].tolist(), z['rec_ric619'].tolist()))
        loc_rec = {0: float(re.search(r'B 原版 MASTER 训练完成.*?RankIC ([0-9.]+)', open('test_bitwise_25_output.txt', encoding='utf-8').read()).group(1)),
                   1: float(re.search(r'seed 1 .*?RankIC ([0-9.]+)', open('test_hw_output.txt', encoding='utf-8').read()).group(1))}
        for s in (0, 1):
            say('  核对 seed %d：本机记录 %.6f（推理重算 %.6f，差 %.1e）；服务器记录 %.6f（推理重算 %.6f，差 %.1e）；按记录的差 %+.5f'
                % (s, loc_rec[s], lr[s], lr[s] - loc_rec[s], rec[s], sr[s], sr[s] - rec[s], loc_rec[s] - rec[s]))
            assert abs(lr[s] - loc_rec[s]) < 5e-7 + 1e-9 and abs(sr[s] - rec[s]) < 2e-4
say()
say('汇总  seed 0 差 611: %+.5f | 619: %+.5f ；seed 1 差 611: %+.5f | 619: %+.5f'
    % (RES['611', 0], RES['619', 0], RES['611', 1], RES['619', 1]))
say()

say('=' * 100)
say('(2) data/opensource 六个 pkl 的 sha256 / 字节数 / 修改时间（本地时区；与窗口无关）')
say('=' * 100)
files = sorted(glob.glob('data/opensource/*.pkl'))
assert len(files) == 6, files
for p in files:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    st = os.stat(p)
    say('  %-22s sha256 %s  %13s B  mtime %s' % (os.path.basename(p), h.hexdigest(), format(st.st_size, ','),
                                                 datetime.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S')))
open(os.path.join(OUT, 'hardware_output.txt'), 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
print('写出 r3_out/hardware_output.txt')
