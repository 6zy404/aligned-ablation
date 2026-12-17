#!/bin/bash
set -e
PY="${PYTHON:-python}"
PIP="$PY -m pip"
echo "########## 1/4 装 torch 2.9.1##########"
$PIP install -q torch==2.9.1 2>&1 | tail -3
echo "########## 2/4 装 numpy/pandas/pyqlib ##########"
$PIP install -q "numpy<2" "pandas==1.5.3"
$PIP install -q pyqlib 2>&1 | tail -3
echo "########## 3/4 回滚 numpy ##########"
# pyqlib 会把 numpy 顶到 2.x,而 pandas 1.5.3 按 numpy 1.x ABI 编译。
# 不回滚会导致 pkl 反序列化失败,且报错不明显。
$PIP install -q "numpy==1.26.4" 2>&1 | grep -v "dependency resolver" | tail -2 || true
echo "########## 4/4 验证 ##########"
$PY - <<'PYEOF'
import sys
print('python', sys.version.split()[0])
import numpy, pandas
print('numpy', numpy.__version__, '| pandas', pandas.__version__)
assert numpy.__version__.startswith('1.'), 'numpy 必须是 1.x'
assert pandas.__version__ == '1.5.3', 'pandas 必须是 1.5.3'
import torch
print('torch', torch.__version__, '| cuda', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA 不可用'
print('device:', torch.cuda.get_device_name(0))
arch = torch.cuda.get_arch_list()
print('arch list:', arch)
assert 'sm_120' in arch, 'sm_120 不在预编译架构列表里（Blackwell 必需）'
import time
a = torch.randn(4096,4096,device='cuda'); b = torch.randn(4096,4096,device='cuda')
torch.cuda.synchronize(); t=time.time()
for _ in range(20): c = a@b
torch.cuda.synchronize()
print('matmul 实测 %.1f TFLOPS' % (20*2*4096**3/(time.time()-t)/1e12))
import qlib; print('qlib', qlib.__version__)
print('\n===== 依赖验证全部通过 =====')
PYEOF
