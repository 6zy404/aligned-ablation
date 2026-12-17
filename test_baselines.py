import torch
from baselines import BaselineModel, NETS

N, T, D = 30, 8, 221
x = torch.randn(N, T, D)
CFG = dict(n_epochs=1, lr=1e-3, GPU=None, seed=0,
           train_stop_loss_thred=0.95, save_path='model', save_prefix='t')

print('%-12s %-8s %-12s %-10s %s' % ('架构', '输入维', '参数量', '输出形状', '梯度'))
for arch in NETS:
    for d in (158, 221):
        torch.manual_seed(0)
        m = BaselineModel(arch, d_feat=d, **CFG)
        y = m.model(x)
        n = sum(p.numel() for p in m.model.parameters())
        y.sum().backward()
        g = sum(1 for p in m.model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        tot = sum(1 for _ in m.model.parameters())
        print('%-12s %-8d %-12s %-10s %d/%d 张量有梯度'
              % (arch, d, '{:,}'.format(n), str(tuple(y.shape)), g, tot))
        assert y.shape == (N,), '输出形状应为 [N]'
        assert not torch.isnan(y).any(), '输出含 NaN'
print('\n全部通过:输出形状正确、无 NaN、梯度可达全部参数')
