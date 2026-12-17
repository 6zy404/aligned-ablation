"""种子 0-15 是否有系统偏差：gru158 / CSI300 / 统一协议，用 8 个随机大数种子重跑。
种子由固定随机数生成器产生（写入 seedchk_seeds.txt），不是挑出来的。
先单独跑 seed 0 作对照：既量本机真实耗时，也核对本机 5060 Ti 与服务器 5090 的结果是否一致。
PYTHONUNBUFFERED=1 让每轮进度实时写进日志；每进程限 6 线程，2 路并行共 12 核，给本机留 4 核。"""
import subprocess, os, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
import sys
PY = sys.executable; OUT = 'results_seedchk'; NT = '6'
os.makedirs(OUT, exist_ok=True)
seeds = [int(s) for s in np.random.default_rng(20260910).integers(1000, 2**31 - 1, 8)]
open('seedchk_seeds.txt', 'w').write(' '.join(map(str, seeds)) + '\n')
print('随机种子:', seeds, flush=True)
env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT,
           OPENBLAS_NUM_THREADS=NT, NUMEXPR_NUM_THREADS=NT, TORCH_NUM_THREADS=NT)
def run(s):
    if os.path.exists(os.path.join(OUT, 'gru158_seedchk_%d.csv' % s)):
        return s, 0
    t = time.time()
    with open(os.path.join(OUT, 'gru158_seedchk_%d.log' % s), 'w', encoding='utf-8') as f:
        r = subprocess.run([PY, 'run_arch.py', '--arch', 'gru', '--d-feat', '158', '--lr', '1e-5',
                            '--epochs', '25', '--no-early-stop', '--universe', 'csi300',
                            '--tag-suffix', '_seedchk', '--out-dir', OUT, '--seeds', str(s)],
                           stdout=f, stderr=subprocess.STDOUT, env=env)
    print('[完成] seed %d  返回码 %d  %.0f 秒' % (s, r.returncode, time.time() - t), flush=True)
    return s, r.returncode
run(0)                                   # 对照，单独跑
with ThreadPoolExecutor(2) as ex:
    list(ex.map(run, seeds))
print('全部结束', flush=True)
