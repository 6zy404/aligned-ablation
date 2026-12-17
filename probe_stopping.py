"""
诊断:提前停止到底有没有空间? —— 只测量,不产出可报告的结果。

背景:作者的停止准则是训练损失 <= 0.95,seed 0 上它在 epoch 25 才触发,
而验证集 RankIC 在 epoch 4 就见顶。但 README 说明验证集用错了处理器,
且作者正是靠"用训练损失阈值"来规避这个缺陷 —— 所以那条验证曲线不可信。

因此这里绕开验证集,直接逐轮量【测试集】:如果测试集也在早期见顶,
早停才有真实空间;如果没有,这条线索就此结束。

注意:用测试集挑 epoch 是作弊,不能当成结果。这里只是量"天花板在哪",
确认有空间之后,还需要另找一个合法的选择准则 —— 而验证集不可信正是那一步的难点。

内置控制组:本脚本每轮的验证集指标必须与 baseline 正式训练的日志逐轮吻合,
否则说明多加的一次 predict 扰动了训练轨迹,测试曲线也就不可信。
"""
import pickle, time, json
import numpy as np
from master import MASTERModel

SEED = 0
N_EPOCH = 40

with open('data/opensource/csi300_dl_train.pkl', 'rb') as f: dl_train = pickle.load(f)
with open('data/opensource/csi300_dl_valid.pkl', 'rb') as f: dl_valid = pickle.load(f)
with open('data/opensource/csi300_dl_test.pkl', 'rb') as f: dl_test = pickle.load(f)
print('Data Loaded.', flush=True)

m = MASTERModel(
    d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
    T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
    gate_input_start_index=158, gate_input_end_index=221,
    n_epochs=N_EPOCH, lr=1e-5, GPU=0, seed=SEED,
    train_stop_loss_thred=0.95,
    save_path='model', save_prefix='PROBE_DO_NOT_USE',
    use_graph=False,
)

# 复刻 fit() 的训练循环,只多加一次测试集评估。
# 不早停、不存权重、不写 experiments.csv。
train_loader = m._init_data_loader(dl_train, shuffle=True, drop_last=True)
rows = []
start = time.time()
for step in range(N_EPOCH):
    loss = m.train_epoch(train_loader)
    m.fitted = step
    _, vm = m.predict(dl_valid)
    _, tm = m.predict(dl_test)
    rows.append(dict(epoch=step, train_loss=loss,
                     valid_ic=vm['IC'], valid_ric=vm['RIC'],
                     test_ic=tm['IC'], test_ric=tm['RIC']))
    print('epoch %2d  loss %.6f | valid ic %.4f ric %.4f | TEST ic %.4f ric %.4f%s'
          % (step, loss, vm['IC'], vm['RIC'], tm['IC'], tm['RIC'],
             '   <- 作者准则在此触发' if loss <= 0.95 else ''), flush=True)

json.dump(rows, open('probe_stopping.json', 'w'), indent=1)
print('\n用时 %.0f 秒,曲线已写入 probe_stopping.json' % (time.time() - start))

t = np.array([r['test_ric'] for r in rows])
v = np.array([r['valid_ric'] for r in rows])
fired = next((r['epoch'] for r in rows if r['train_loss'] <= 0.95), None)
print()
print('验证集 RankIC 峰值 : epoch %2d  %.4f' % (v.argmax(), v.max()))
print('测试集 RankIC 峰值 : epoch %2d  %.4f' % (t.argmax(), t.max()))
print('作者准则触发于     : epoch %s  测试 RankIC %.4f' % (fired, t[fired] if fired is not None else float('nan')))
if fired is not None:
    print()
    print('早停的天花板       : %+.5f  (峰值 %.4f - 准则处 %.4f)' % (t.max()-t[fired], t.max(), t[fired]))
    print('对照:行业图带来的  : +0.00008')
