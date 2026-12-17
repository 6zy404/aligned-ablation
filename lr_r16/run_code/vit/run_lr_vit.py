"""R16 ViT scheduler for one RTX 5090 (plan v2, 2026-12-15). Run from this folder on the server.
  python run_lr_vit.py check --data DIR   preflight (all bit-for-bit), writes results_lr/PASS only if every item passes:
      (1) B2 original code (orig/) vs this code with per-epoch logging, 1 epoch, base and full: logits, losses, data fingerprint;
      (2) 3 epochs, base: original without logging vs this code logging epochs 1-3: final logits and losses;
      (3) logged last-epoch logits equal the final logits (also asserted inside train.py);
      (4) peak 1e-4 takes effect (epoch-1 rate 5e-5, loss differs) and is recorded;
      (5) zero-gate check passes at peak 1e-3, 3e-4 and 1e-4.
  python run_lr_vit.py run --data DIR [--workers 4]
      144 formal runs: peak in {1e-3, 3e-4, 1e-4} x arms {base, plain, full} x seeds 0-15, 30 epochs, logging on.
      Results: results_lr/lr{tag}/{arm}_s{seed}.json and .npz. A failed run is retried once with the same settings (plan);
      a second failure is recorded in results_lr/MISSING.txt and left missing.
"""
import argparse, json, subprocess, sys, time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_lr'
PF = OUT / 'preflight'
LRS = (1e-3, 3e-4, 1e-4)
ARMS = ('base', 'plain', 'full')
SEEDS = range(16)


def tag(lr):
    return ('%.0e' % lr).replace('e-0', 'e-')


def sh(cmd, log=None):
    print('$ ' + ' '.join(map(str, cmd)), flush=True)
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding='utf-8', errors='replace')
    text = r.stdout + r.stderr
    if log:
        Path(log).write_text(text, encoding='utf-8')
    print(text[-1500:], flush=True)
    return r.returncode, text


def check(data):
    py = sys.executable
    PF.mkdir(parents=True, exist_ok=True)
    res, ok_all = {}, True

    def note(name, ok, detail=''):
        nonlocal ok_all
        ok_all &= bool(ok)
        res[name] = dict(ok=bool(ok), detail=detail)
        print(('PASS ' if ok else 'FAIL ') + name + ('  ' + detail if detail else ''), flush=True)

    orig, orig3 = ROOT / 'orig', ROOT / 'orig3'
    if not orig3.exists():
        orig3.mkdir()
        for f in ('train.py', 'b2.py'):
            (orig3 / f).write_bytes((orig / f).read_bytes())
    for arm in ('base', 'full'):
        sh([py, orig / 'train.py', '--data', data, '--arm', arm, '--seed', 0, '--epochs', 1, '--save_preds'], PF / f'orig_{arm}.log')
        sh([py, ROOT / 'train.py', '--data', data, '--arm', arm, '--seed', 0, '--epochs', 1, '--save_preds', '--log_epochs',
            '--out', PF / 'new_default'], PF / f'new_{arm}.log')
        o = json.loads((orig / 'results/debug' / f'{arm}_s0.json').read_text(encoding='utf-8'))
        n = json.loads((PF / 'new_default/debug' / f'{arm}_s0.json').read_text(encoding='utf-8'))
        same = (np.array_equal(np.load(orig / 'results/debug' / f'{arm}_s0.npy'), np.load(PF / 'new_default/debug' / f'{arm}_s0.npy'))
                and [h['train_loss'] for h in o['history']] == [h['train_loss'] for h in n['history']]
                and o['data_choices_sha256'] == n['data_choices_sha256'] and o['test_correct'] == n['test_correct'])
        note(f'default_path_unchanged_{arm}', same, f"correct {o['test_correct']} / {n['test_correct']}")
        z = np.load(PF / 'new_default/debug' / f'{arm}_s0.npz')
        note(f'logged_last_equals_final_{arm}', np.array_equal(z['e1'], z['final']) and n['last_logged_equals_final'] is True)
    sh([py, orig3 / 'train.py', '--data', data, '--arm', 'base', '--seed', 0, '--epochs', 3, '--save_preds'], PF / 'orig3.log')
    sh([py, ROOT / 'train.py', '--data', data, '--arm', 'base', '--seed', 0, '--epochs', 3, '--save_preds', '--log_epochs',
        '--out', PF / 'new_default3'], PF / 'new3.log')
    o3 = json.loads((orig3 / 'results/debug/base_s0.json').read_text(encoding='utf-8'))
    n3 = json.loads((PF / 'new_default3/debug/base_s0.json').read_text(encoding='utf-8'))
    note('logging_3_epochs_no_effect',
         np.array_equal(np.load(orig3 / 'results/debug/base_s0.npy'), np.load(PF / 'new_default3/debug/base_s0.npy'))
         and [h['train_loss'] for h in o3['history']] == [h['train_loss'] for h in n3['history']] and n3['log_epochs'] == [1, 2, 3])
    sh([py, ROOT / 'train.py', '--data', data, '--arm', 'base', '--seed', 0, '--epochs', 1, '--save_preds', '--log_epochs',
        '--peak_lr', '1e-4', '--out', PF / 'new_lr1e-4'], PF / 'new_lr.log')
    nl = json.loads((PF / 'new_lr1e-4/debug/base_s0.json').read_text(encoding='utf-8'))
    nd = json.loads((PF / 'new_default/debug/base_s0.json').read_text(encoding='utf-8'))
    note('lr_takes_effect', nl['peak_lr'] == 1e-4 and abs(nl['history'][0]['lr'] - 5e-5) < 1e-18
         and nl['history'][0]['train_loss'] != nd['history'][0]['train_loss'],
         f"epoch-1 lr {nl['history'][0]['lr']} vs {nd['history'][0]['lr']}")
    for lr in LRS:
        rc, text = sh([py, ROOT / 'gate_test.py', '--data', data, '--peak_lr', repr(lr)], PF / f'gate_{tag(lr)}.log')
        note(f'gate_test_{tag(lr)}', rc == 0 and 'PASS: zero-gate check' in text)
    import torch
    info = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                all_passed=bool(ok_all), checks=res)
    (OUT / 'CHECK.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    if ok_all:
        (OUT / 'PASS').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
        print('ALL PASSED: results_lr/PASS written')
    else:
        sys.exit('PREFLIGHT FAILED: see results_lr/CHECK.json')


def run(data, workers):
    assert (OUT / 'PASS').exists(), 'run the check stage first'
    py = sys.executable
    todo = deque((lr, arm, s) for lr in LRS for s in SEEDS for arm in ARMS)
    total, running, t0, n_done, missing = len(todo), [], time.time(), 0, []

    def path(lr, arm, s):
        return OUT / f'lr{tag(lr)}' / f'{arm}_s{s}.json'

    def start(lr, arm, s, attempt):
        d = OUT / f'lr{tag(lr)}'
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / f'{arm}_s{s}.attempt{attempt}.log', 'w', encoding='utf-8')
        cmd = [py, str(ROOT / 'train.py'), '--data', data, '--arm', arm, '--seed', str(s), '--epochs', '30',
               '--peak_lr', repr(lr), '--log_epochs', '--out', str(d)]
        return (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), lr, arm, s, attempt, log, time.time())

    todo = deque(j for j in todo if not path(*j).exists())
    print(f'ViT R16: {total} runs, {len(todo)} to do, {workers} workers', flush=True)
    while todo or running:
        while todo and len(running) < workers:
            lr, arm, s = todo.popleft()
            running.append(start(lr, arm, s, 1))
        time.sleep(5)
        for it in running[:]:
            p, lr, arm, s, attempt, log, st = it
            if p.poll() is None:
                continue
            running.remove(it); log.close()
            if p.returncode == 0 and path(lr, arm, s).exists():
                n_done += 1
                el = time.time() - t0
                print(f'[done] lr {lr:g} {arm} s{s} {time.time() - st:.0f}s | {n_done}/{total} | eta {el / n_done * (total - n_done) / 3600:.1f} h', flush=True)
            elif attempt == 1:
                print(f'[retry] lr {lr:g} {arm} s{s} exit {p.returncode}', flush=True)
                running.append(start(lr, arm, s, 2))
            else:
                missing.append(f'{lr:g} {arm} s{s}')
                n_done += 1
                print(f'[MISSING] lr {lr:g} {arm} s{s}', flush=True)
    if missing:
        (OUT / 'MISSING.txt').write_text('\n'.join(missing) + '\n', encoding='utf-8')
    print(f'ViT R16 finished in {(time.time() - t0) / 3600:.2f} h; missing {len(missing)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('check', 'run'))
    ap.add_argument('--data', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    check(a.data) if a.stage == 'check' else run(a.data, a.workers)
