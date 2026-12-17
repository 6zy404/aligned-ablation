#!/bin/bash
# R16 server environment (2026-12-15). Same versions as the 2026-10-13 RTX 5090 runs whose bitwise check passed:
# Python 3.11, torch 2.9.1+cu128, numpy 1.26.4, pandas 1.5.3, pyqlib 0.9.7 (pyqlib needed to unpickle the MASTER data).
set -e
CONDA=${CONDA_EXE:-conda}
ENV=${R16_ENV:-$HOME/miniconda3/envs/r16}
PY=$ENV/bin/python
# PyPI mirror used for the runs (same package versions as PyPI)
PIP="$PY -m pip"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
if [ ! -x "$PY" ]; then
  $CONDA create -n r16 python=3.11 -y -q
fi
$PY --version
$PIP install -q --upgrade pip
if ! $PY -c "import torch,sys; sys.exit(0 if torch.__version__=='2.9.1+cu128' else 1)" 2>/dev/null; then
  # official PyTorch wheel index; resume and retry on dropped connections
  ok=0
  # Same wheel from a mirror,
  # accepted only if its sha256 equals the one published in download.pytorch.org/whl/cu128/torch/
  WHL=torch-2.9.1+cu128-cp311-cp311-manylinux_2_28_x86_64.whl
  SHA=2a1da940f0757621d098c9755f7504d791a72a40920ec85a4fd98b20253fca4e
  mkdir -p wheels
  if curl -sSL --retry 20 --retry-delay 3 -C - -o wheels/$WHL \
       "https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch-2.9.1%2Bcu128-cp311-cp311-manylinux_2_28_x86_64.whl" \
     && echo "$SHA  wheels/$WHL" | sha256sum -c \
     && $PIP install -q wheels/$WHL; then ok=1; fi
  [ $ok = 1 ] || for i in 1 2 3 4 5 6; do
    if $PIP install -q --resume-retries 30 torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128; then ok=1; break; fi
    echo "torch install attempt $i failed, retrying"; sleep 5
  done
  [ $ok = 1 ]
fi
$PIP install -q "numpy==1.26.4" "pandas==1.5.3"
$PIP install -q "pyqlib==0.9.7" 2>&1 | tail -2 || true
# pyqlib may lift numpy to 2.x; pandas 1.5.3 needs numpy 1.x, otherwise the data pickles fail to load
$PIP install -q "numpy==1.26.4" 2>&1 | grep -v "dependency resolver" | tail -2 || true
$PY - <<'PYEOF'
import sys, numpy, pandas, torch
print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| torch', torch.__version__)
assert numpy.__version__ == '1.26.4' and pandas.__version__ == '1.5.3', 'numpy/pandas versions'
assert torch.__version__ == '2.9.1+cu128', 'torch must be 2.9.1+cu128 (the version of the original 5090 runs)'
assert torch.cuda.is_available() and 'sm_120' in torch.cuda.get_arch_list(), 'CUDA / Blackwell support'
print('device', torch.cuda.get_device_name(0))
import qlib; print('qlib', qlib.__version__)
print('ENV OK')
PYEOF
