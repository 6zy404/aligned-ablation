"""验证种子真的控制了训练随机性。同种子两次必须完全相同;不同种子必须不同。"""
import subprocess, os, csv, glob, shutil
import sys
PY=sys.executable; OUT='_v01'
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
def run(seed, tag):
    subprocess.run([PY,'run_arch.py','--arch','gru','--d-feat','221','--seeds',str(seed),'--epochs','2',
                    '--lr','1e-5','--no-early-stop','--universe','csi300','--tag-suffix',tag,'--out-dir',OUT],
                   capture_output=True, timeout=1800)
    f=glob.glob(os.path.join(OUT,'*%s_%d.csv'%(tag,seed)))
    return float(list(csv.DictReader(open(f[0],encoding='utf-8')))[0]['RankIC']) if f else None
a=run(5,'A'); b=run(5,'B'); c=run(6,'C')
print('seed5 第一次 %r'%a); print('seed5 第二次 %r'%b); print('seed6        %r'%c)
print('同种子可复现: %s'%('是' if a is not None and a==b else '**否**'))
print('不同种子不同: %s'%('是' if c is not None and c!=a else '**否**'))
shutil.rmtree(OUT, ignore_errors=True)
for f in glob.glob('model/csi300_gru221[ABC]_*.pkl'): os.remove(f)
