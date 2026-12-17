"""Read-only benchmark loading, window indices and atomic experiment files."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

SEQ, PRED, BATCH = 336, 96, 128
CHANNELS = {"ETTm1": 7, "weather": 21}
ARMS = ("base", "plain", "aligned")
EPOCHS, LR = 20, 1e-4


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_sources():
    root = Path(__file__).resolve().parent
    return {f: sha256(root / f) for f in ("model.py", "data.py", "train.py")}


def data_hash(directory, name):
    path = directory / f"{name}.csv"
    digest = sha256(path)
    print(f"{path.name} SHA-256 {digest}", flush=True)
    return digest


def split_bounds(name, n):
    if name == "ETTm1":
        month = 30 * 24 * 4
        train, val, end = 12 * month, 16 * month, 20 * month
    elif name == "weather":
        train, val, end = int(n * 0.7), n - int(n * 0.2), n
    else:
        raise ValueError(name)
    if n < end or train < SEQ + PRED or min(val - train, end - val) < PRED:
        raise ValueError(f"Insufficient rows for {name}: {n}")
    return {"train": (0, train), "val": (train - SEQ, val), "test": (val - SEQ, end)}


def read_series(directory, name):
    import pandas as pd

    frame = pd.read_csv(directory / f"{name}.csv")
    if frame.columns[0] != "date" or frame.shape[1] != CHANNELS[name] + 1:
        raise ValueError(f"Unexpected columns for {name}")
    bounds = split_bounds(name, len(frame))
    raw = frame.iloc[:bounds["test"][1], 1:].to_numpy(dtype=np.float64)
    train = raw[:bounds["train"][1]]
    mean, std = train.mean(axis=0), train.std(axis=0, ddof=0)
    if not np.isfinite(raw).all() or (std <= 0).any():
        raise ValueError("Non-finite observations or constant training channel")
    values = np.ascontiguousarray((raw - mean) / std, dtype=np.float32)
    return values, bounds


class Windows:
    def __init__(self, values, bounds):
        start, end = bounds
        self.series = values[start:end]

    def __len__(self):
        return len(self.series) - SEQ - PRED + 1

    def __getitem__(self, i):
        return i, self.series[i:i + SEQ], self.series[i + SEQ:i + SEQ + PRED]


def loaders(directory, name, seed):
    import torch
    from torch.utils.data import DataLoader

    values, bounds = read_series(directory, name)
    tensor = torch.from_numpy(values)
    order = torch.Generator().manual_seed(seed)
    train = DataLoader(Windows(tensor, bounds["train"]), batch_size=BATCH, shuffle=True,
                       generator=order, num_workers=0, drop_last=False)
    test = DataLoader(Windows(tensor, bounds["test"]), batch_size=BATCH, shuffle=False,
                      num_workers=0, drop_last=False)
    return train, test


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            writer(f)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text(path, text):
    atomic(path, lambda f: f.write(text.encode("utf-8")))


def write_json(path, record):
    write_text(path, json.dumps(record, indent=2, allow_nan=False) + "\n")


def write_array(path, array):
    atomic(path, lambda f: np.save(f, array, allow_pickle=False))


def load_result(out, dataset, arm, seed, digest=None):
    """Validate a formal run for both resume and analysis."""
    tag = f"{arm}_s{seed}"
    folder = out / dataset
    row = json.loads((folder / f"{tag}.json").read_text(encoding="utf-8"))
    expected = dict(dataset=dataset, arm=arm, seed=seed, epochs=EPOCHS, lr=LR,
                    batch_size=BATCH, freeze_gate_zero=False, rng_restored=[True] * EPOCHS)
    if not isinstance(row, dict) or any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Not a formal run")
    if digest is not None:
        if row["data_sha256"] != digest or row["sources"] != training_sources():
            raise ValueError("Different input data or training code")
    for key in ("gpu", "torch_version", "determinism", "n_train", "n_test", "sources"):
        if not row.get(key):
            raise ValueError(f"Missing {key}")
    for key in ("data_sha256", "data_order_sha256", "init_backbone_sha256",
                "init_cpu_rng_sha256", "windows_sha256"):
        if len(bytes.fromhex(row[key])) != 32:
            raise ValueError(f"Invalid {key}")
    hist = row["history"]
    if len(hist) != EPOCHS or [h["epoch"] for h in hist] != list(range(1, EPOCHS + 1)):
        raise ValueError("Incomplete history")
    if not np.isfinite([[h[k] for k in ("train_loss", "test_mse", "test_mae", "seconds")]
                        for h in hist]).all():
        raise ValueError("Non-finite history")
    if any(row[k] != hist[-1][k] for k in ("test_mse", "test_mae")):
        raise ValueError("Wrong endpoint")
    gate = row["gate_final"]
    if (arm == "base" and gate is not None) or (arm != "base" and not np.isfinite(gate)):
        raise ValueError("Invalid gate")
    path = folder / f"{tag}_test_mse_per_window.npy"
    if sha256(path) != row["windows_sha256"]:
        raise ValueError("Window file checksum mismatch")
    values = np.load(path, allow_pickle=False)
    if (values.dtype != np.float32 or values.shape != (row["n_test"],) or not values.size
            or not np.isfinite(values).all() or (values < 0).any()
            or not np.isclose(values.mean(dtype=np.float64), row["test_mse"], rtol=1e-12, atol=0)):
        raise ValueError("Invalid window losses")
    return row


def verify_pair(base, other):
    keys = ["dataset", "seed", "data_sha256", "data_order_sha256", "gpu",
            "torch_version", "determinism", "n_train", "n_test", "sources"]
    if other["arm"] == "aligned":
        keys += ["init_backbone_sha256", "init_cpu_rng_sha256"]
    for k in keys:
        if base[k] != other[k]:
            raise ValueError(f"Unmatched {k} for {other['dataset']} {other['arm']} s{other['seed']}")
