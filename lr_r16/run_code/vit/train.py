"""B2 CIFAR-10 ViT. One training path for timing, gate checks and formal runs.
R16 copy (2026-12-15): --peak_lr scales the same warmup+cosine schedule; --log_epochs evaluates the test set after
the listed epochs inside a saved-and-restored RNG context (CPU, all CUDA, NumPy) and stores the logits; --out sets the
result folder. With the defaults the training path is that of B2."""
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # before importing torch

import argparse
import hashlib
import json
import math
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from b2 import ARMS, DEFAULT_DATA, EPOCHS, PEAK_LR, RESULTS, SEEDS, learning_rate

BATCH = 256
DEVICE = torch.device("cuda:0")
DIM, HEADS, DEPTH = 192, 3, 6
PATCH = 4
DROP = 0.1


def configure():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("B2 requires a CUDA GPU.")


def determinism():
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.attn_drop = nn.Dropout(DROP)
        self.proj = nn.Linear(DIM, DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.mlp = nn.Sequential(
            nn.Linear(DIM, 2 * DIM), nn.GELU(), nn.Dropout(DROP), nn.Linear(2 * DIM, DIM)
        )

    def forward(self, x):
        b, n, d = x.shape
        h = d // HEADS
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, HEADS, h)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (h ** -0.5)
        weights = self.attn_drop(scores.softmax(dim=-1))
        attended = (weights @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attended)
        return x + self.mlp(self.norm2(x))


class Adapter(nn.Module):
    def __init__(self, freeze_gate):
        super().__init__()
        self.norm = nn.LayerNorm(DIM)
        self.down = nn.Linear(DIM, 96)
        self.up = nn.Linear(96, DIM)
        self.g = nn.Parameter(torch.tensor(0.0 if freeze_gate else 0.1),
                              requires_grad=not freeze_gate)
        self.generator = None

    def dropout(self, x):
        if not self.training:
            return x
        if self.generator is None:
            return F.dropout(x, p=DROP, training=True)
        mask = torch.rand(x.shape, generator=self.generator, device=x.device) >= DROP
        return x * mask / (1.0 - DROP)

    def forward(self, x):
        # Always draw the training mask, even when the gate is frozen at zero.
        hidden = F.gelu(self.down(self.norm(x)))
        return x + self.g * self.up(self.dropout(hidden))


class ViT(nn.Module):
    def __init__(self, extended, freeze_gate=False):
        super().__init__()
        self.patch = nn.Conv2d(3, DIM, PATCH, stride=PATCH)
        self.cls = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos = nn.Parameter(torch.empty(1, 1 + (32 // PATCH) ** 2, DIM))
        nn.init.normal_(self.pos, std=0.02)
        # CPU draw order matters. Never re-initialize the tree after construction.
        self.blocks = nn.ModuleList(Block() for _ in range(3))
        self.adapter = Adapter(freeze_gate) if extended else None
        self.blocks.extend(Block() for _ in range(3, DEPTH))
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, 10)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls.expand(x.size(0), -1, -1), x), dim=1) + self.pos
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == 2 and self.adapter is not None:
                x = self.adapter(x)
        return self.head(self.norm(x[:, 0]))


def aligned_initialization(freeze_gate):
    base = ViT(False)
    after = torch.get_rng_state()
    try:
        model = ViT(True, freeze_gate)
        backbone = base.state_dict()
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        state = model.state_dict()
        expected = {f"adapter.{key}" for key in model.adapter.state_dict()}
        if unexpected or set(missing) != expected or state.keys() - backbone.keys() != expected:
            raise AssertionError((missing, unexpected))
        for key, tensor in backbone.items():
            if not torch.equal(tensor, state[key]):
                raise AssertionError(f"Backbone copy failed: {key}")
    finally:
        torch.set_rng_state(after)
    return model


def build_model(arm, seed, freeze_gate=False):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    if arm in ("init", "full"):
        model = aligned_initialization(freeze_gate)
    else:
        model = ViT(arm != "base", freeze_gate)
    if arm in ("stream", "full"):
        model.adapter.generator = torch.Generator(device=DEVICE).manual_seed(seed + 1_000_003)
    return model


@dataclass
class Data:
    padded: torch.Tensor  # training images, zero padded, NHWC uint8
    labels: torch.Tensor
    test: torch.Tensor
    targets: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor

    def normalize(self, images):
        return (images.float() - self.mean) / self.std


def read_batch(path):
    with path.open("rb") as f:
        batch = pickle.load(f, encoding="bytes")  # trusted official Python batches only
    images = np.asarray(batch[b"data"])
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    if images.shape != (10000, 3072) or images.dtype != np.uint8:
        raise ValueError(f"Invalid CIFAR-10 images in {path}")
    if labels.shape != (10000,) or labels.min() < 0 or labels.max() > 9:
        raise ValueError(f"Invalid CIFAR-10 labels in {path}")
    return images.reshape(-1, 3, 32, 32), labels


def load_data(directory):
    batches = [read_batch(directory / f"data_batch_{i}") for i in range(1, 6)]
    images, labels = (np.concatenate(parts) for parts in zip(*batches))
    test, targets = read_batch(directory / "test_batch")
    # Population moments in raw pixel units, fitted only on unpadded training data.
    axes = (0, 2, 3)
    mean = images.mean(axis=axes, dtype=np.float64, keepdims=True)
    std = images.std(axis=axes, dtype=np.float64, keepdims=True)

    def gpu(a):
        return torch.from_numpy(a).to(DEVICE)

    padded = F.pad(gpu(images), (4, 4, 4, 4)).permute(0, 2, 3, 1).contiguous()
    return Data(padded, gpu(labels), gpu(test), gpu(targets), gpu(mean).float(), gpu(std).float())


def train_batches(data, order_rng, aug_rng, digest):
    n = len(data.labels)
    order = torch.randperm(n, device=DEVICE, generator=order_rng)
    offsets = torch.randint(9, (n, 2), device=DEVICE, generator=aug_rng)
    flips = torch.randint(2, (n,), device=DEVICE, generator=aug_rng)
    # Fingerprint the actual order and all crop/flip choices, once per epoch.
    choices = torch.column_stack((order, offsets, flips))
    digest.update(choices.cpu().numpy().tobytes())
    axis = torch.arange(32, device=DEVICE)
    for start in range(0, n, BATCH):
        sl = slice(start, start + BATCH)
        idx = order[sl]
        rows = offsets[sl, 0, None, None] + axis[None, :, None]
        cols = offsets[sl, 1, None, None] + torch.where(
            flips[sl, None, None].bool(), 31 - axis, axis
        )
        crops = data.padded[idx[:, None, None], rows, cols]
        x = crops.permute(0, 3, 1, 2).contiguous()
        yield data.normalize(x), data.labels[idx]


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    logits = torch.cat([model(data.normalize(x)) for x in data.test.split(BATCH)])
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Non-finite test logits")
    correct = (logits.argmax(dim=1) == data.targets).sum().item()
    return logits.float().cpu(), correct


LOG_EPOCHS = (1, 2, 3, 5, 8, 12, 16, 20, 25, 30)   # R16 plan


def run(data, arm, seed, epochs, freeze_gate=False, time_one_epoch=False, peak_lr=PEAK_LR, log_epochs=()):
    if time_one_epoch:
        epochs = 1
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()
    order_rng = torch.Generator(device=DEVICE).manual_seed(seed + 10000)
    aug_rng = torch.Generator(device=DEVICE).manual_seed(seed + 20000)
    model = build_model(arm, seed, freeze_gate).to(DEVICE)
    cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state(DEVICE)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=peak_lr, weight_decay=0.05, foreach=False
    )
    history = []
    logged = {}
    digest = hashlib.sha256()
    torch.cuda.synchronize(DEVICE)
    for epoch in range(1, epochs + 1):
        tick = time.perf_counter()
        model.train()
        total = torch.zeros((), dtype=torch.float64, device=DEVICE)
        lr = learning_rate(epoch, peak_lr)
        optimizer.param_groups[0]["lr"] = lr
        for x, y in train_batches(data, order_rng, aug_rng, digest):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.detach().double() * len(y)
        torch.cuda.synchronize(DEVICE)
        avg = total.item() / len(data.labels)
        if not math.isfinite(avg):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        seconds = time.perf_counter() - tick
        history.append(dict(epoch=epoch, lr=lr, train_loss=avg, seconds=seconds))
        print(f"{arm} s{seed} {epoch}/{epochs} loss={avg:.6f} {seconds:.2f}s", flush=True)
        if epoch in log_epochs:
            before = (torch.get_rng_state().clone(), [s.clone() for s in torch.cuda.get_rng_state_all()])
            np_state = np.random.get_state()
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                logged[epoch] = evaluate(model, data)
            np.random.set_state(np_state)
            after = (torch.get_rng_state(), torch.cuda.get_rng_state_all())
            if not (torch.equal(before[0], after[0]) and all(torch.equal(x, y) for x, y in zip(before[1], after[1]))):
                raise AssertionError(f"RNG state not restored after logging epoch {epoch}")

    if not torch.equal(cpu_state, torch.get_rng_state()):
        raise AssertionError("Global CPU RNG advanced after initialization")
    if torch.equal(cuda_state, torch.cuda.get_rng_state(DEVICE)):
        raise AssertionError("Backbone dropout did not advance global CUDA RNG")
    gate = None if model.adapter is None else model.adapter.g
    if freeze_gate and gate is not None and (gate.requires_grad or gate.item() != 0):
        raise AssertionError("Gate did not stay frozen at zero")
    if time_one_epoch:
        estimate = seconds * EPOCHS
        print(f"Training only: {seconds:.2f} s/epoch; rough {EPOCHS}-epoch estimate: "
              f"{estimate / 60:.2f} min. No test evaluation or files written.")
        if estimate > 15 * 60:
            print("Estimate exceeds 15 min/run. B2: use a server before formal runs.")
        return

    logits, correct = evaluate(model, data)
    last_same = None
    if epochs in logged:
        last_same = bool(torch.equal(logged[epochs][0], logits) and logged[epochs][1] == correct)
        if not last_same:
            raise AssertionError("Logged final-epoch logits differ from the final evaluation")
    record = dict(
        arm=arm, seed=seed, epochs=epochs, freeze_gate=freeze_gate,
        test_acc=100.0 * correct / len(data.targets), test_correct=correct,
        history=history, seconds=time.perf_counter() - start,
        gpu=torch.cuda.get_device_name(DEVICE), torch_version=str(torch.__version__),
        determinism=determinism(), data_choices_sha256=digest.hexdigest(),
        gate_final=None if gate is None else gate.item(),
        peak_lr=peak_lr, log_epochs=sorted(logged), log_correct={str(e): c for e, (_, c) in sorted(logged.items())},
        last_logged_equals_final=last_same,
    )
    record["_logged_logits"] = {e: l for e, (l, _) in logged.items()}
    return model, logits, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--time_one_epoch", action="store_true")
    parser.add_argument("--freeze_gate", action="store_true")
    parser.add_argument("--save_preds", action="store_true")
    parser.add_argument("--peak_lr", type=float, default=PEAK_LR)
    parser.add_argument("--log_epochs", action="store_true", help="R16: store test logits after LOG_EPOCHS")
    parser.add_argument("--out", type=Path, default=None, help="R16: result folder (default: B2 results/)")
    args = parser.parse_args()
    if not 1 <= args.epochs <= EPOCHS:
        parser.error(f"--epochs must be between 1 and {EPOCHS}")
    configure()
    data = load_data(args.data)
    if args.time_one_epoch:
        run(data, args.arm, args.seed, 1, args.freeze_gate, time_one_epoch=True)
        return
    _, logits, record = run(data, args.arm, args.seed, args.epochs, args.freeze_gate, peak_lr=args.peak_lr,
                            log_epochs=[e for e in LOG_EPOCHS if e <= args.epochs] if args.log_epochs else ())
    logged = record.pop("_logged_logits")
    base_out = RESULTS if args.out is None else args.out
    output = base_out if args.epochs == EPOCHS and not args.freeze_gate else base_out / "debug"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{args.arm}_s{args.seed}.json"
    if args.save_preds:
        np.save(path.with_suffix(".npy"), logits.numpy(), allow_pickle=False)
    if logged:
        np.savez_compressed(path.with_suffix(".npz"), final=logits.numpy(),
                            **{f"e{e}": l.numpy() for e, l in sorted(logged.items())})
    # A JSON file is the completion marker for the batch runners.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"{path}  final top-1={record['test_acc']:.2f}%  {record['seconds']:.2f}s")


if __name__ == "__main__":
    main()
