"""Shared B2 schedule and checks for completed runs (standard library only).
R16 copy (2026-12-15): learning_rate() takes the peak rate; the default keeps B2 unchanged."""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DEFAULT_DATA = ROOT.parent / "data/cifar10/cifar-10-batches-py"
ARMS = ("base", "plain", "init", "stream", "full")
SEEDS = range(16)
EPOCHS = 30
PEAK_LR = 1e-3
WARMUP = 2


def learning_rate(epoch, peak=PEAK_LR):
    """One-based epoch. A short run always uses the prefix of the formal schedule."""
    if epoch <= WARMUP:
        return peak * epoch / WARMUP
    # CosineAnnealingLR convention: t=0 at the start, T_max after the final step.
    t = (epoch - WARMUP - 1) / (EPOCHS - WARMUP)
    return peak * (1 + math.cos(math.pi * t)) / 2


def result_path(arm, seed):
    return RESULTS / f"{arm}_s{seed}.json"


def load_result(arm, seed):
    """The same validity checks apply on resume and during analysis."""
    path = result_path(arm, seed)
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row["arm"] != arm or row["seed"] != seed or row["epochs"] != EPOCHS
            or row["freeze_gate"] is not False or len(row["history"]) != EPOCHS):
        raise ValueError(f"Not a formal B2 run: {path}")
    for epoch, item in enumerate(row["history"], 1):
        if (item["epoch"] != epoch or not math.isfinite(item["train_loss"])
                or not math.isclose(item["lr"], learning_rate(epoch), rel_tol=1e-12)):
            raise ValueError(f"Invalid history at epoch {epoch}: {path}")
    if row["determinism"] != {
        "deterministic_algorithms": True, "cudnn_deterministic": True,
        "cudnn_benchmark": False, "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }:
        raise ValueError(f"Unexpected determinism settings: {path}")
    gate = row["gate_final"]
    if (arm == "base" and gate is not None) or (arm != "base" and not math.isfinite(gate)):
        raise ValueError(f"Invalid final gate: {path}")
    if not re.fullmatch("[0-9a-f]{64}", row["data_choices_sha256"]):
        raise ValueError(f"Invalid data fingerprint: {path}")
    correct = row["test_correct"]
    if (type(correct) is not int or not 0 <= correct <= 10000
            or row["test_acc"] != correct / 100):
        raise ValueError(f"Invalid test accuracy: {path}")
    return row
