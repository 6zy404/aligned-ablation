"""Resume one B2 job, retaining a failure record across batch restarts."""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from b2 import ARMS, DEFAULT_DATA, EPOCHS, RESULTS, ROOT, SEEDS, load_result, result_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--save_preds", action="store_true")
    args = parser.parse_args()
    path = result_path(args.arm, args.seed)
    if path.is_file():
        load_result(args.arm, args.seed)
        print(f"Skip {path}")
        return

    RESULTS.mkdir(exist_ok=True)
    cmd = [sys.executable, str(ROOT / "train.py"), "--data", str(args.data),
           "--arm", args.arm, "--seed", str(args.seed), "--epochs", str(EPOCHS)]
    if args.save_preds:
        cmd.append("--save_preds")
    for attempt in (1, 2):
        log = path.with_suffix(f".failed-{attempt}.log")
        if log.exists():
            continue
        print(f"Run {path.stem}, attempt {attempt}/2", flush=True)
        # A fresh process gives the identical retry a clean CUDA context.
        proc = subprocess.run(cmd, stderr=subprocess.PIPE)
        if proc.stderr:
            sys.stderr.buffer.write(proc.stderr)
            sys.stderr.buffer.flush()
        if proc.returncode == 0:
            load_result(args.arm, args.seed)
            return
        if proc.returncode in (-2, 130, -1073741510, 3221225786):
            raise KeyboardInterrupt
        header = (f"{datetime.now().astimezone().isoformat()} exit={proc.returncode}\n"
                  f"{cmd!r}\n")
        log.write_bytes(header.encode("utf-8") + proc.stderr)
        print(f"Failure recorded: {log}", flush=True)
    # Continue the sweep. Analysis reports all missing cells and exits nonzero.
    print(f"MISSING {path.stem}: both attempts failed", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
