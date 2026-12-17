"""标签泄漏检验:把训练集标签在同一天内随机打乱后训练。
若特征里没有混进答案,打乱后模型学不到任何东西,测试 RankIC 应接近 0。
同时训一个正常版本做对照。GRU221, lr=1e-5, 固定 10 轮, seed 0。"""
import pickle, torch
import base_model
from baselines import BaselineModel

class PermLoader:
    def __init__(self, loader, gen):
        self.loader, self.sampler, self.gen = loader, loader.sampler, gen
    def __iter__(self):
        for d in self.loader:
            d = d.clone(); n = d.shape[1]
            perm = torch.randperm(n, generator=self.gen)
            d[0, :, :, -1] = d[0, perm, :, -1]     # 同一天内把标签在股票间打乱
            yield d
    def __len__(self): return len(self.loader)

orig = base_model.SequenceModel._init_data_loader
def run(permute):
    def patched(self, data, shuffle=True, drop_last=True):
        L = orig(self, data, shuffle, drop_last)
        return PermLoader(L, torch.Generator().manual_seed(123)) if (permute and shuffle) else L
    base_model.SequenceModel._init_data_loader = patched
    m = BaselineModel('gru', d_feat=221, n_epochs=10, lr=1e-5, GPU=0, seed=0,
                      train_stop_loss_thred=-1.0, save_path='model', save_prefix='LEAKTEST')
    m.fit(dl_train, None)
    _, met = m.predict(dl_test)
    base_model.SequenceModel._init_data_loader = orig
    return met

d = 'data/opensource'
dl_train = pickle.load(open(d + '/csi300_dl_train.pkl', 'rb'))
dl_test = pickle.load(open(d + '/csi300_dl_test.pkl', 'rb'))
a = run(False); b = run(True)
print('正常标签  : IC %.5f  RankIC %.5f' % (a['IC'], a['RIC']))
print('打乱标签  : IC %.5f  RankIC %.5f' % (b['IC'], b['RIC']))
print('结论: %s' % ('无泄漏迹象(打乱后接近 0)' if abs(b['RIC']) < 0.01 else '**打乱后仍有信号,疑似泄漏**'))
import os
for f in os.listdir('model'):
    if f.startswith('LEAKTEST'): os.remove(os.path.join('model', f))
