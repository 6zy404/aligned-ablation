import json
r = json.load(open('probe_stopping.json'))
print('seed 0 逐轮测试集表现（探针实测，40 轮全跑）')
print('%-7s %-12s %-9s %-9s' % ('epoch', 'train_loss', 'test IC', 'test RankIC'))
for x in r:
    if x['epoch'] in (5, 8, 10, 11, 12, 13, 15, 20, 24, 25, 30, 39):
        mark = ''
        if x['epoch'] == 12: mark = '  <- 他们的 MASTER 停在这里'
        if x['epoch'] == 25: mark = '  <- 我们停在这里'
        print('%-7d %-12.6f %-9.5f %-9.5f%s'
              % (x['epoch'], x['train_loss'], x['test_ic'], x['test_ric'], mark))
e12 = [x for x in r if x['epoch'] == 12][0]
e25 = [x for x in r if x['epoch'] == 25][0]
print()
print('epoch 12 与 epoch 25 的差: RankIC %+.5f' % (e12['test_ric'] - e25['test_ric']))
print('若差异全由停止轮次造成,应能解释 0.0684 -> 0.060 的落差(-0.0084)')
print('实际只解释了 %.0f%%' % (abs(e12['test_ric']-e25['test_ric'])/0.0084*100))
print()
lo = [x for x in r if x['train_loss'] <= 0.92]
print('训练损失首次 <= 0.92 的轮次: %s' % (lo[0]['epoch'] if lo else '40 轮内从未达到'))
print('40 轮后的最终训练损失: %.6f' % r[-1]['train_loss'])
