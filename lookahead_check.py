"""未来函数（前视偏差）排查（2026-09-24），本机 CPU，只读数据与已存预测：
  一、特征标准化是否只用训练期统计量：若是，训练期每个特征的中位数应≈0、测试期会偏离；若用了全样本，两段都≈0。
  二、回测里的前视：原口径在选股前先剔除「未来 5 日收益缺失」的股票（停牌、退市等），实盘在 t 日并不知道哪些会缺失。
      这里改为：在当天全部有预测的股票里选前 30 只，收益缺失的按 0 超额计（等于持有但不产生超额），重算年化超额与配对差。
输出 lookahead_output.txt。
（2026-10-10：可在 611 天镜像 w611/ 里运行。w611/ 没有 data/，第一部分改读脚本所在目录 MASTER/data/opensource 下的原 pickle
  （读整个 pickle，与测试窗口无关，数字应与 619 天运行相同）；第二部分读当前目录的 npz，若带 dates 键则断言 611 天、首日 2020-07-01。）"""
import os, pickle, numpy as np, pandas as pd
from scipy import stats

out = open('lookahead_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
# 2026-10-10：当前目录没有 data/opensource（如 w611/）时改读脚本所在目录下的；在 MASTER/ 下运行时路径不变
DATA = 'data/opensource' if os.path.isdir('data/opensource') else \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'opensource')

# ---------- 一、标准化 ----------
say('=== 一、特征标准化用的是哪段数据的统计量（CSI300）===')
for part in ('train', 'test'):
    dl = pickle.load(open('%s/csi300_dl_%s.pkl' % (DATA, part), 'rb'))
    X = np.asarray(dl.data_arr if hasattr(dl, 'data_arr') else dl.data)
    X = X[:, :158] if X.shape[1] > 158 else X
    med = np.nanmedian(X, axis=0)
    say('  %-5s 样本 %d 行；158 个个股因子的中位数：绝对值中位 %.3f，最大 %.3f；超出 [-3,3] 的比例 %.4f' % (
        part, X.shape[0], np.median(np.abs(med)), np.max(np.abs(med)), np.mean(np.abs(X) > 3.0001)))

# ---------- 二、回测中的前视 ----------
say('\n=== 二、回测：选股前剔除未来收益缺失的股票（原口径） vs 不剔除（修正口径）===')
for U, sfx in (('csi300', ''), ('csi800', '_csi800')):
    z1, z2 = np.load('ens_compare%s_preds.npz' % sfx), np.load('ens_si%s_preds.npz' % sfx)
    lab, cut = z1['labels'], z1['cut']
    if 'dates' in z1.files:   # 2026-10-10：w611/ 的 npz（已切去 8 个回看补齐日）：断言 611 天、首日 2020-07-01（123 个调仓日）
        assert len(z1['dates']) == 611 and z1['dates'][0] == '2020-07-01' and len(cut) == 612, (len(z1['dates']), z1['dates'][0])
        assert np.array_equal(cut, z2['cut']) and np.array_equal(z1['dates'], z2['dates'])
    days = list(zip(cut[:-1], cut[1:])); pick = days[::5]
    miss = np.mean([np.isnan(lab[a:b]).mean() for a, b in pick])
    say('%s：调仓日上未来收益缺失的股票占比平均 %.2f%%' % (U, 100 * miss))
    def ann(pred, fix):
        ex, hit = [], 0
        for a, b in pick:
            y, p = lab[a:b], pred[a:b]
            if fix:
                top = np.argsort(-p)[:30]
                yt = y[top]; hit += int(np.isnan(yt).sum())
                mean_all = np.nanmean(y)
                ex.append(np.nanmean(np.where(np.isnan(yt), mean_all, yt)) - mean_all)   # 缺失按全池均值计，即 0 超额
            else:
                m = ~np.isnan(y); y2, p2 = y[m], p[m]
                ex.append(y2[np.argsort(-p2)[:30]].mean() - y2.mean())
        return float(np.prod(1 + np.asarray(ex)) ** (50.4 / len(ex)) - 1), hit
    for g, src in (('base', z1), ('real_si', z2)):
        r0 = np.array([ann(src[g][s], False)[0] for s in range(16)])
        r1 = [ann(src[g][s], True) for s in range(16)]
        a1 = np.array([x[0] for x in r1]); hits = np.mean([x[1] for x in r1])
        say('  %-8s 原口径 %.2f%% → 修正口径 %.2f%%（差 %+.2f pp；每个种子平均有 %.1f 次选中了未来收益缺失的股票）' % (
            g, 100 * r0.mean(), 100 * a1.mean(), 100 * (a1 - r0).mean(), hits))
    b0 = np.array([ann(z1['base'][s], False)[0] for s in range(16)]); s0 = np.array([ann(z2['real_si'][s], False)[0] for s in range(16)])
    b1 = np.array([ann(z1['base'][s], True)[0] for s in range(16)]); s1 = np.array([ann(z2['real_si'][s], True)[0] for s in range(16)])
    for nm, d in (('原口径', s0 - b0), ('修正口径', s1 - b1)):
        say('  行业图_si − MASTER（%s）：%+.2f pp，更优 %d/16，t p=%.2g' % (nm, 100 * d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue))
out.close()
