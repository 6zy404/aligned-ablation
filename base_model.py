import os
import numpy as np
import pandas as pd
import copy

from torch.utils.data import DataLoader
from torch.utils.data import Sampler
import torch
import torch.optim as optim

def calc_ic(pred, label):
    df = pd.DataFrame({'pred':pred, 'label':label})
    ic = df['pred'].corr(df['label'])
    ric = df['pred'].corr(df['label'], method='spearman')
    return ic, ric

def zscore(x):
    return (x - x.mean()).div(x.std())

def drop_extreme(x):
    sorted_tensor, indices = x.sort()
    N = x.shape[0]
    percent_2_5 = int(0.025*N)  
    # Exclude top 2.5% and bottom 2.5% values
    filtered_indices = indices[percent_2_5:-percent_2_5]
    mask = torch.zeros_like(x, device=x.device, dtype=torch.bool)
    mask[filtered_indices] = True
    return mask, x[mask]

def drop_na(x):
    mask = ~x.isnan()
    return mask, x[mask]

class DailyBatchSamplerRandom(Sampler):
    def __init__(self, data_source, shuffle=False):
        self.data_source = data_source
        self.shuffle = shuffle
        # calculate number of samples in each batch
        self.daily_count = pd.Series(index=self.data_source.get_index()).groupby("datetime").size().values
        self.daily_index = np.roll(np.cumsum(self.daily_count), 1)  # calculate begin index of each batch
        self.daily_index[0] = 0

        # ---------- 以下为行业图改动新增 ----------
        # 预先算出每一天的日期和股票列表。
        # 直接复用上面的 daily_index / daily_count 做切片,
        # 所以和 sampler 实际产出的 batch 严格对齐,不依赖任何排序假设。
        idx = self.data_source.get_index()
        names = list(idx.names)
        if "instrument" in names:
            inst_level = "instrument"
        else:
            inst_level = [n for n in names if n != "datetime"][0]
        insts = np.asarray(idx.get_level_values(inst_level))
        dates = np.asarray(idx.get_level_values("datetime"))

        self.day_dates = [dates[s] for s in self.daily_index]
        self.day_insts = [insts[s:s + c] for s, c in zip(self.daily_index, self.daily_count)]

        # 断言:每一天的行必须连续且同属一个日期。
        # 原版 sampler 本来就依赖这个前提(否则 daily_index 切片就是错的),
        # 这里把隐含假设显式化,数据换版本时能第一时间发现。
        bad = [i for i, (s, c) in enumerate(zip(self.daily_index, self.daily_count))
               if dates[s] != dates[s + c - 1]]
        assert not bad, f"数据行不是按日期连续排列的,出问题的日期下标: {bad[:5]}"

        self.batch_order = None  # 每轮 __iter__ 时记录本轮的日期访问顺序

    def __iter__(self):
        index = np.arange(len(self.daily_count))
        if self.shuffle:
            np.random.shuffle(index)
        self.batch_order = index          # 记录顺序,供训练循环还原"第 k 个 batch 是哪一天"
        for i in index:
            yield np.arange(self.daily_index[i], self.daily_index[i] + self.daily_count[i])

    def __len__(self):
        return len(self.data_source)


class SequenceModel():
    def __init__(self, n_epochs, lr, GPU=None, seed=None, train_stop_loss_thred=None, save_path = 'model/', save_prefix= '',
                 industry_graph=None, graph_kwargs=None, swa_epochs=0, order_seed=None):
        self.n_epochs = n_epochs
        self.lr = lr
        self.device = torch.device(f"cuda:{GPU}" if (GPU is not None and torch.cuda.is_available()) else "cpu")
        self.seed = seed
        self.train_stop_loss_thred = train_stop_loss_thred

        # 行业图。传 None 就完全退回原版行为(adj 全程为 None)。
        self.industry_graph = industry_graph
        # 建邻接矩阵时的额外参数(消融 D 行归一化 / 消融 E 自环)。
        # 空字典时与原行为完全一致。
        self.graph_kwargs = dict(graph_kwargs or {})
        # SWA:保留最后 swa_epochs 轮的权重求平均。0 = 关闭,行为与原版逐位一致。
        # MASTER 用 LayerNorm 而非 BatchNorm,没有需要重估的 running 统计量,
        # 所以权重平均后可直接推理,不需要额外的一遍前向。
        self.swa_epochs = int(swa_epochs)
        self.swa_state = None

        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.deterministic = True
        # 训练日期打乱只用 numpy 全局随机数（DailyBatchSamplerRandom.__iter__），网络初始化与 dropout 只用 torch。
        # 给了 order_seed 就单独重设 numpy，使「数据顺序」与「初始化」可分开控制；None 时与原行为逐位一致。
        self.order_seed = order_seed
        if order_seed is not None:
            np.random.seed(order_seed)
        self.fitted = -1

        self.model = None
        self.train_optimizer = None

        self.save_path = save_path
        self.save_prefix = save_prefix

    def _adj_for_batch(self, sampler, k, n_expect):
        """
        还原第 k 个 batch 对应的那一天,取出该日的行业邻接矩阵。
        没有配行业图时返回 None。
        """
        # 只带行业指示分支、不用图的模型（industry_embed）也会配 industry_graph，但不需要邻接矩阵
        if self.industry_graph is None or not getattr(self, 'use_graph', True):
            return None
        i = sampler.batch_order[k]
        insts = sampler.day_insts[i]
        date = sampler.day_dates[i]
        # 安全网:如果 batch 顺序和 sampler 记录的顺序对不上,N 几乎必然不匹配。
        assert len(insts) == n_expect, (
            f"第 {k} 个 batch 的股票数 {n_expect} 与 sampler 记录的 {len(insts)} 不符。"
            f"若 DataLoader 用了 num_workers>0 或自定义 collate,请检查取 batch 的顺序。"
        )
        return self.industry_graph.adj_for(insts, date, device=self.device,
                                          **self.graph_kwargs)

    def _ind_for_batch(self, sampler, k, n_expect):
        """行业指示分支 / 行业内去均值用：第 k 个 batch 那天每只股票的行业下标（LongTensor [N]）。不需要时返回 None。"""
        if not (getattr(self, 'industry_embed', False) or getattr(self, 'industry_demean', False)):
            return None
        i = sampler.batch_order[k]
        insts, date = sampler.day_insts[i], sampler.day_dates[i]
        assert len(insts) == n_expect
        return self.industry_graph.index_for(insts, date, device=self.device)

    def _demean_features(self, feature, ind):
        """行业内去均值（2026-09-29，审稿意见 3.6）：把 158 个个股特征在当天同行业股票内部减去均值，每个时间步分别做；
        63 个市场特征不动（各股票相同）；查不到行业的股票不动。只改输入，不改架构，随机数消耗与原版逐位相同，
        因此与同种子的原版 MASTER 天然配对。在 drop_extreme 之前、用当天完整的 N 做。"""
        if ind is None or not getattr(self, 'industry_demean', False):
            return feature
        d = self.industry_graph
        nf = getattr(self, 'd_feat', 158)
        x = feature[:, :, :nf]
        n_ind = d.n_industries + 1
        sums = torch.zeros(n_ind, x.shape[1], nf, dtype=x.dtype, device=x.device).index_add_(0, ind, x)
        cnt = torch.bincount(ind, minlength=n_ind).to(x.dtype).clamp(min=1)
        means = sums / cnt[:, None, None]
        known = (ind != d.n_industries)
        x_dm = torch.where(known[:, None, None], x - means[ind], x)
        out = feature.clone()
        out[:, :, :nf] = x_dm
        return out

    def _call_model(self, feature, adj, ind):
        # ind 为 None 时保持原调用方式，使已有模型（含不接受 ind 的基线架构）逐位不变；
        # 只做去均值、不带指示分支的模型也不把 ind 传给网络。
        if ind is None or not getattr(self, 'industry_embed', False):
            return self.model(feature, adj)
        return self.model(feature, adj, ind=ind)

    def init_model(self):
        if self.model is None:
            raise ValueError("model has not been initialized")

        self.train_optimizer = optim.Adam(self.model.parameters(), self.lr)
        self.model.to(self.device)

    def loss_fn(self, pred, label):
        mask = ~torch.isnan(label)
        loss = (pred[mask]-label[mask])**2
        return torch.mean(loss)

    def train_epoch(self, data_loader):
        self.model.train()
        losses = []
        sampler = data_loader.sampler

        for k, data in enumerate(data_loader):
            data = torch.squeeze(data, dim=0)
            '''
            data.shape: (N, T, F)
            N - number of stocks
            T - length of lookback_window, 8
            F - 158 factors + 63 market information + 1 label           
            '''
            feature = data[:, :, 0:-1].to(self.device)
            label = data[:, -1, -1].to(self.device)

            # 取当天的行业邻接矩阵,此时还是完整的 N
            adj = self._adj_for_batch(sampler, k, feature.shape[0])
            ind = self._ind_for_batch(sampler, k, feature.shape[0])
            feature = self._demean_features(feature, ind)

            # Additional process on labels
            # If you use original data to train, you won't need the following lines because we already drop extreme when we dumped the data.
            # If you use the opensource data to train, use the following lines to drop extreme labels.
            #########################
            mask, label = drop_extreme(label)
            feature = feature[mask, :, :]
            label = zscore(label) # CSZscoreNorm
            #########################

            # 防线:drop_extreme 在 N<40 时 int(0.025*N)==0,
            # indices[0:-0] 是空切片,会把整批清空且不报错,loss 直接变 nan。
            # CSI300 上 N≈300 不会触发,但换股票池或遇到极端稀疏日就会中招。
            assert int(mask.sum()) > 1, (
                f"drop_extreme 后只剩 {int(mask.sum())} 只股票(原 N={len(mask)})。"
                f"N<40 时该函数会静默清空整批,请检查数据。"
            )

            # drop_extreme 把 N 砍成了 N',邻接矩阵必须同步砍。
            # 漏掉这一步不会报错,只会让结果悄悄变差 —— 所以 apply_mask 里带断言。
            if adj is not None:
                adj = self.industry_graph.apply_mask(adj, mask)
            if ind is not None:
                ind = ind[mask]

            pred = self._call_model(feature.float(), adj, ind)
            loss = self.loss_fn(pred, label)
            losses.append(loss.item())

            self.train_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 3.0)
            self.train_optimizer.step()

        return float(np.mean(losses))

    def test_epoch(self, data_loader):
        self.model.eval()
        losses = []
        sampler = data_loader.sampler

        for k, data in enumerate(data_loader):
            data = torch.squeeze(data, dim=0)
            feature = data[:, :, 0:-1].to(self.device)
            label = data[:, -1, -1].to(self.device)

            # Note the difference: 
            # 1) The qlib.DropnaLabel drop **samples** according to label.
            # 2) Here we use all samples to compute the inter-stock correlation, but only drop the na labels to compute metrics (loss, etc.).
            # 3) If you already used qlib.DropnaLabel to process the validation data, this will do nothing.
            mask, label = drop_na(label)
            label = zscore(label)

            # 注意:这里模型吃的是完整的 N(mask 只用于筛选算指标的 pred),
            # 所以 adj 也必须是完整的 N,不能套用训练时的过滤逻辑。
            adj = self._adj_for_batch(sampler, k, feature.shape[0])
            ind = self._ind_for_batch(sampler, k, feature.shape[0])
            feature = self._demean_features(feature, ind)

            pred = self._call_model(feature.float(), adj, ind)
            loss = self.loss_fn(pred[mask], label)
            losses.append(loss.item())

        return float(np.mean(losses))
    
    def _init_data_loader(self, data, shuffle=True, drop_last=True):
        sampler = DailyBatchSamplerRandom(data, shuffle)
        data_loader = DataLoader(data, sampler=sampler, drop_last=drop_last)
        return data_loader

    def load_param(self, param_path):
        self.model.load_state_dict(torch.load(param_path, map_location=self.device))
        self.fitted = 'Previously trained.'

    def fit(self, dl_train, dl_valid=None):
        train_loader = self._init_data_loader(dl_train, shuffle=True, drop_last=True)
        best_param = None
        from collections import deque
        swa_buf = deque(maxlen=self.swa_epochs) if self.swa_epochs > 0 else None
        for step in range(self.n_epochs):
            train_loss = self.train_epoch(train_loader)
            self.fitted = step
            if swa_buf is not None:
                swa_buf.append({k: v.detach().clone().float()
                                for k, v in self.model.state_dict().items()})
            # 监控 λ:如果一路停在 0 附近不动,说明梯度没通,要停下来查
            lam_str = ""
            if hasattr(self, 'get_lam'):
                lam = self.get_lam()
                if lam is not None:
                    lam_str = ", lam %.4f" % lam
            if dl_valid:
                predictions, metrics = self.predict(dl_valid)
                print("Epoch %d, train_loss %.6f, valid ic %.4f, icir %.3f, rankic %.4f, rankicir %.3f%s." % (step, train_loss, metrics['IC'],  metrics['ICIR'],  metrics['RIC'],  metrics['RICIR'], lam_str))
            else: print("Epoch %d, train_loss %.6f%s" % (step, train_loss, lam_str))
        
            if train_loss <= self.train_stop_loss_thred:
                best_param = copy.deepcopy(self.model.state_dict())
                torch.save(best_param, f'{self.save_path}/{self.save_prefix}_{self.seed}.pkl')
                break

        # 关掉早停(固定轮数)时上面的分支永不触发,权重就一个都存不下来。
        # 集成分析与函数多样性测量都依赖这些权重,所以训练结束时无条件补存一次。
        if best_param is None:
            best_param = copy.deepcopy(self.model.state_dict())
            torch.save(best_param, f'{self.save_path}/{self.save_prefix}_{self.seed}.pkl')

        if swa_buf:
            ref = self.model.state_dict()
            self.swa_state = {k: torch.stack([b[k] for b in swa_buf], 0).mean(0).to(ref[k].dtype)
                              for k in swa_buf[0]}
            print('  [SWA] 已平均最后 %d 轮的权重' % len(swa_buf), flush=True)

    def use_swa(self):
        """切换到 SWA 平均权重,返回原权重以便切回。"""
        if self.swa_state is None:
            return None
        orig = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(self.swa_state)
        return orig

    def predict(self, dl_test):
        if isinstance(self.fitted, int) and self.fitted < 0:
            raise ValueError("model is not fitted yet!")
        else:
            print('Epoch:', self.fitted)

        test_loader = self._init_data_loader(dl_test, shuffle=False, drop_last=False)
        sampler = test_loader.sampler

        preds = []
        ic = []
        ric = []

        self.model.eval()
        for k, data in enumerate(test_loader):
            data = torch.squeeze(data, dim=0)
            feature = data[:, :, 0:-1].to(self.device)
            label = data[:, -1, -1]
            
            # nan label will be automatically ignored when compute metrics.
            # zscorenorm will not affect the results of ranking-based metrics.

            # 和 test_epoch 一样,这里用的是完整的 N,adj 不过滤
            adj = self._adj_for_batch(sampler, k, feature.shape[0])
            ind = self._ind_for_batch(sampler, k, feature.shape[0])
            feature = self._demean_features(feature, ind)

            with torch.no_grad():
                pred = self._call_model(feature.float(), adj, ind).detach().cpu().numpy()
            preds.append(pred.ravel())

            daily_ic, daily_ric = calc_ic(pred, label.detach().numpy())
            ic.append(daily_ic)
            ric.append(daily_ric)

        predictions = pd.Series(np.concatenate(preds), index=dl_test.get_index())

        # 2026-10-10：qlib 0.9.7 的 get_index 不看 start_idx，测试集会连同 06-17..06-30 这 8 个回看补齐日一起打分
        # （验证集同样多出 03-20..03-31）。设环境变量 MASTER_TEST_START 时只在该日期及以后的日子上算指标：
        # 取值为日期（如 2020-07-01），或 declared（用数据集自己声明的起点 dl.start：测试 2020-07-01、验证 2020-04-01）。
        # 预测本身不变。给定日期而数据集里没有一天落在其后（如验证集）时不筛。默认不设，行为与原版相同。
        _start = os.environ.get('MASTER_TEST_START')
        if _start == 'declared':
            _start = str(getattr(dl_test, 'start', '') or '')[:10] or None
        if _start:
            keep = [str(d)[:10] >= _start for d in sampler.day_dates]
            if any(keep):
                ic = [v for v, k in zip(ic, keep) if k]
                ric = [v for v, k in zip(ric, keep) if k]

        metrics = {
            'IC': np.mean(ic),
            'ICIR': np.mean(ic)/np.std(ic),
            'RIC': np.mean(ric),
            'RICIR': np.mean(ric)/np.std(ric)
        }

        return predictions, metrics
