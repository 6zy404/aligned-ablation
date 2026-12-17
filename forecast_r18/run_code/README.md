# R18-C 长时序预测对齐消融

目标环境为 Linux、RTX 5090、Python 3.11、torch 2.9.1+cu128、NumPy 1.26.4、pandas 1.5.3。训练要求 CUDA。分析只需要 Python 3.11 和 NumPy。将六个 Python 文件放在同一目录，以下命令在该目录执行。

## 服务器运行

将只读的 `ETTm1.csv` 与 `weather.csv` 放入 `data`，首列为 `date`，后面依次为 7 或 21 个数值变量。保持原始行序。可将 `data`、`results` 替换为实际目录。

```bash
python run_all.py check --data data --datasets ETTm1,weather --workers 1 --out results
python run_all.py run   --data data --datasets ETTm1,weather --workers 1 --out results
python analyze.py results
```

- `check` 首先清除旧 PASS，串行运行两个数据集的检验。每个数据集用四个独立进程依次跑 B、重复 B、A 和 P，各用种子 0 训练一轮。A、P 冻结零门控，仍计算适配器及 dropout。报告单轮训练加测试耗时，首轮包含预热。检查进程的临时预测和主干快照在比较后清除。
- B 重跑和 A 都必须与 B 的主干初值指纹、训练后主干参数及 BatchNorm 缓冲区、预测、指标和全局 CUDA 随机状态一致。P 的初值指纹、训练后参数、预测和全局 CUDA 状态须与 B 有差异。四次运行的训练顺序指纹必须相同。全部通过才写 `results/PASS`，其中记录已检数据和代码的 SHA-256。
- `run` 检查 PASS 是否覆盖当前数据和代码。每个数据集运行 16 个种子 × 3 组，共 96 次训练。默认一个进程，`--workers N` 控制同一可见 GPU 上的并发上限。Weather 有 21 个通道，建议按实测显存调整并发。串行总小时数可用每个数据集三组的单轮秒数之和相加，再乘 16 × 20 并除以 3600 粗估。
- 续跑时重复同一条 `run` 命令。校验配置、数据与代码指纹、每轮有限值、终点和逐窗口文件。失败按原配置再试一次。结束时检查 `MISSING.txt` 和终端汇总。换代码或数据后重新执行 `check`，建议使用新输出目录保留旧实验。不要让两个调度器同时写同一目录。
- 分析按两个计划数据集报告。若有缺失，先核对有效种子数和缺失清单。配对不一致或结果损坏会报错。

单独检查与单次训练示例，调试输出使用独立目录，以免覆盖正式结果。

```bash
python gate_test.py --dataset weather --data data --out checks
python train.py --data data --dataset ETTm1 --arm aligned --seed 0 --epochs 1 --freeze_gate_zero --save_preds --out debug
python train.py --data data --dataset ETTm1 --arm base --seed 0 --epochs 20 --out single
```

## 文件与实验约定

| 文件 | 用途 |
| --- | --- |
| `data.py` | 只读加载、标准化、切窗、DataLoader、原子写入与结果校验 |
| `model.py` | 通道共享主干、门控适配器、按名称拷贝和指纹检查 |
| `train.py` | 单次训练与隔离随机状态的逐轮测试 |
| `gate_test.py` | 独立进程检查和逐字节比较 |
| `run_all.py` | 预检、调度、重试、续跑与跨组检查 |
| `analyze.py` | 配对估计、Pitman–Morgan 检验、Holm 校正与功效规划 |

**数据**　起止下标从 0 算起，右端不含。ETTm1 的训练、验证、测试目标分界为 34560、46080、57600，忽略其后行。Weather 训练行数取 `int(0.7*N)`，测试取 `int(0.2*N)`，余下为验证。仅训练行拟合各列均值和总体标准差，标准化后转 float32。回看 336 步，预测 96 步，窗口步长 1。验证和测试可回看边界前 336 行，目标完全落在各自分段。ETTm1 三段依次有 34129、11425、11425 个窗口。验证段不参与选模。

**主干**　各通道共享编码器与预测头，不使用 RevIN。末尾复制 8 步，以长度 16、步长 8 切出 42 个 patch。线性嵌入加可学习位置编码，经过 dropout 和 3 层后归一化编码器。使用跨层残差注意力分数、16 头、宽度 128、前馈宽度 256、GELU、BatchNorm 和 0.2 dropout。按特征和 patch 展平，预测头 dropout 为 0。

**配对**　B 为 `base`。P 为 `plain`，在第 2、3 层之间创建 128→32→128 适配器，标量 gate 初值 0.1。CPU 全局流影响第 3 层和预测头初值，首次模块 dropout 开始消耗全局 CUDA 流。A 为 `aligned`，先建临时 B，按名复制包括缓冲区在内的主干，核对额外键并恢复建完 B 的 CPU 状态。模块 Linear 初始化与模块 dropout 分别用独立 CPU、CUDA 生成器，两者种子均为 `s + 7919`。通过 SHA-256 核对独立 B 与 A 的临时 B 初始主干和 CPU 状态。

**训练**　Adam，固定学习率 0.0001，batch 128，保留末批，固定 20 轮。训练集打乱使用以 s 初始化的独立生成器，零加载工作进程。逐轮测试在 `fork_rng` 内执行，恢复并检查 Python、NumPy、全局 CPU/CUDA 以及顺序和私有生成器状态。测试不影响训练决策。主终点为第 20 轮标准化尺度的测试 MSE，另记 MAE。

## 输出与统计

- `gate_check_<dataset>.json` 记录逐项检验、不同参数张量和缓冲区的数量与名称。`PASS` 仅由调度器的 check 阶段写出。
- `<dataset>/<arm>_s<seed>.json` 最后原子发布，含每轮损失、MSE、MAE、秒数、随机状态恢复标记、设备、参数量、门值和指纹。`data_order_sha256` 散列首轮实际前三批训练窗口的零基索引，按小端 int64 连续拼接。
- 同前缀的 `_test_mse_per_window.npy` 按测试窗口起点升序保存 float32 MSE，各窗口对 96 步和全部变量取平均。启用 `--save_preds` 时另存 `_test_preds.npy`，形状为窗口数 × 96 × 变量数。日志为 `.attempt1.log` 和重试时的 `.attempt2.log`。`MISSING.txt` 列出本轮调度仍缺失的配置。
- `summary.csv` 每个数据集一行。`summary.txt` 另列逐种子 MSE。所有估计统一使用 B、P、A 齐全的种子，SD 分母为 n−1。r_P、r_A 分别是 P 与 B、A 与 B 的跨种子 Pearson 相关。逐窗口误差保留用于配对，统计样本量按种子计。
- 令 X=P−B、Y=A−B，VR=Var(X)/Var(Y)。对 X+Y 与 X−Y 的相关做双侧 Pitman–Morgan 检验，自由度 n−2。反演该检验得到逐数据集 95% 区间。两个 p 值做 Holm 校正，缺失时仍保留大小为 2 的检验族。推断假定不同种子独立、配对差近似二元正态。样本不足或退化时不可估项在文本中记 NA，CSV 留空。
- 以两种配对差各自的样本 SD 代入双侧配对 t 检验，按 α=0.05、目标差绝对值 0.002 MSE、功效 80% 数值积分并搜索最小种子数，超过 5000 标明上界。仅作规划预估，不改变本实验的 16 个种子。
