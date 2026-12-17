"""Compare independent one-epoch runs at seed zero, including BN buffers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from data import CHANNELS, data_hash, write_json

TRAIN = Path(__file__).with_name("train.py")


def equal_bits(x, y):
    return (x.shape == y.shape and x.dtype == y.dtype and
            np.array_equal(x.ravel().view(np.uint8), y.ravel().view(np.uint8)))


def compare(base, other, params):
    with np.load(str(base) + "_state.npz") as b, np.load(str(other) + "_state.npz") as a:
        if set(b.files) != set(a.files) or not set(params).issubset(b.files):
            raise AssertionError("Different backbone keys")
        changed = [k for k in b.files if not equal_bits(b[k], a[k])]
    x, y = (np.load(str(p) + "_test_preds.npy", mmap_mode="r") for p in (base, other))
    if x.shape != y.shape or x.dtype != y.dtype:
        raise AssertionError("Different prediction formats")
    return dict(different_parameters=len(set(changed).intersection(params)),
                different_buffers=len(set(changed).difference(params)),
                different_names=changed, predictions_equal=equal_bits(x, y))


def check(args, report, tmp):
    name = args.dataset
    reference = None
    for label, arm in (("B", "base"), ("B_repeat", "base"), ("A", "aligned"), ("P", "plain")):
        dest = tmp / label
        cmd = [sys.executable, str(TRAIN), "--data", str(args.data), "--dataset", name,
               "--seed", "0", "--epochs", "1", "--arm", arm, "--out", str(dest),
               "--check_state", "--save_preds"]
        if arm != "base":
            cmd.append("--freeze_gate_zero")
        status = subprocess.run(cmd, check=False)
        if status.returncode:
            raise RuntimeError(f"{label} exited with code {status.returncode}")
        prefix = dest / name / f"{arm}_s0"
        row = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if (row["data_sha256"] != report["data_sha256"] or row["rng_restored"] != [True]
                or (arm != "base" and row["gate_final"] != 0)):
            raise AssertionError(f"{label} has inconsistent metadata")
        report["runs"][label] = {k: row[k] for k in (
            "init_backbone_sha256", "init_cpu_rng_sha256", "data_order_sha256",
            "final_cuda_rng_sha256", "history", "gpu", "torch_version", "gate_final")}
        if reference is None:
            reference, base = row, prefix
            continue
        comp = compare(base, prefix, reference["parameter_names"])
        for key in ("init_backbone_sha256", "init_cpu_rng_sha256", "data_order_sha256",
                    "final_cuda_rng_sha256", "parameter_names", "gpu", "torch_version"):
            comp[key + "_equal"] = row[key] == reference[key]
        comp["metrics_equal"] = all(row["history"][0][k] == reference["history"][0][k]
                                    for k in ("train_loss", "test_mse", "test_mae"))
        shared = all(comp[k + "_equal"] for k in (
            "data_order_sha256", "parameter_names", "gpu", "torch_version"))
        if arm == "plain":
            ok = (shared and comp["different_parameters"] > 0 and not comp["predictions_equal"]
                  and not comp["init_backbone_sha256_equal"] and not comp["final_cuda_rng_sha256_equal"])
        else:
            ok = (shared and not comp["different_names"] and comp["predictions_equal"]
                  and comp["init_backbone_sha256_equal"] and comp["init_cpu_rng_sha256_equal"]
                  and comp["final_cuda_rng_sha256_equal"] and comp["metrics_equal"])
        comp["passed"] = ok
        report["comparisons"][label] = comp
        print(f"{'PASS' if ok else 'FAIL'} {name} {label} vs B: "
              f"{comp['different_parameters']} different parameter tensors, "
              f"{comp['different_buffers']} different buffers, "
              f"predictions_equal={comp['predictions_equal']}", flush=True)
    report["passed"] = all(c["passed"] for c in report["comparisons"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=CHANNELS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(dataset=args.dataset, seed=0, epochs=1, passed=False, runs={}, comparisons={})
    try:
        report["data_sha256"] = data_hash(args.data, args.dataset)
        with TemporaryDirectory(dir=args.out) as tmp:
            check(args, report, Path(tmp))
    except Exception as exc:
        report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        print(f"FAIL {args.dataset} {exc}", flush=True)
    write_json(args.out / f"gate_check_{args.dataset}.json", report)
    print(f"{'PASS' if report['passed'] else 'FAIL'} {args.dataset} gate and repeat checks")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
