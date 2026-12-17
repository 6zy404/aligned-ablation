"""Train one arm in a fresh process, using the same path for preflight."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import (ARMS, BATCH, CHANNELS, EPOCHS, LR, atomic, data_hash, loaders,
                  sha256, training_sources, write_array, write_json)
from model import backbone, build_model


def configure(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA device")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return torch.device("cuda", torch.cuda.current_device())


def settings():
    return dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                CUBLAS_WORKSPACE_CONFIG=os.environ["CUBLAS_WORKSPACE_CONFIG"])


@torch.no_grad()
def evaluate(model, test, device, save):
    model.eval()
    errors, predictions = [], []
    for _, x, y in test:
        pred = model(x.to(device))
        diff = pred - y.to(device)
        errors.append(torch.stack((diff.square().mean((1, 2)), diff.abs().mean((1, 2))), 1))
        if save:
            predictions.append(pred.cpu())
    scores = torch.cat(errors).cpu().numpy()
    if not np.isfinite(scores).all() or len(scores) != len(test.dataset):
        raise FloatingPointError("Invalid test errors")
    mse, mae = scores.mean(axis=0, dtype=np.float64)
    return (float(mse), float(mae), scores[:, 0].copy(),
            torch.cat(predictions).numpy() if save else None)


def isolated_eval(model, test, device, save, order):
    private = model.adapter.mask_rng if model.adapter is not None else None

    def states():
        streams = [torch.get_rng_state(), torch.cuda.get_rng_state(device), order.get_state()]
        if private is not None:
            streams.append(private.get_state())
        return streams

    before, py, np_before = states(), random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index]):
            result = evaluate(model, test, device, save)
    finally:
        random.setstate(py)
        np.random.set_state(np_before)
    np_after = np.random.get_state()
    if not (all(torch.equal(a, b) for a, b in zip(before, states(), strict=True))
            and py == random.getstate() and np_before[0] == np_after[0]
            and np.array_equal(np_before[1], np_after[1]) and np_before[2:] == np_after[2:]):
        raise AssertionError("Evaluation changed a random stream")
    return result


def run(args):
    name, arm, seed = args.dataset, args.arm, args.seed
    digest = data_hash(args.data, name)
    train, test = loaders(args.data, name, seed)
    device = configure(seed)
    model, initial = build_model(arm, seed, args.freeze_gate_zero, device)
    s1 = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    model.to(device)
    private = model.adapter.mask_rng if arm == "aligned" else None
    private_start = private.get_state() if private is not None else None
    global_start = torch.cuda.get_rng_state(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=LR, foreach=False)
    order_hash = hashlib.sha256()
    history, restored = [], []
    torch.cuda.synchronize(device)
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        for batch, (indices, x, y) in enumerate(train):
            if epoch == 1 and batch < 3:
                order_hash.update(indices.numpy().astype("<i8", copy=False).tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.detach().double() * len(x)
        avg = total.item() / len(train.dataset)
        if not math.isfinite(avg):
            raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
        mse, mae, windows, preds = isolated_eval(
            model, test, device, args.save_preds and epoch == args.epochs, train.generator)
        restored.append(True)
        seconds = time.perf_counter() - start
        history.append(dict(epoch=epoch, train_loss=avg, test_mse=mse, test_mae=mae,
                            seconds=seconds))
        print(f"{name} {arm} s{seed} {epoch}/{args.epochs} loss={avg:.7f} "
              f"MSE={mse:.7f} MAE={mae:.7f} {seconds:.2f}s", flush=True)

    if torch.equal(global_start, torch.cuda.get_rng_state(device)):
        raise AssertionError("Backbone dropout did not advance the global CUDA stream")
    if private is not None and torch.equal(private_start, private.get_state()):
        raise AssertionError("Aligned adapter did not advance its private CUDA stream")
    gate = model.adapter.gate if model.adapter is not None else None
    if args.freeze_gate_zero and gate is not None and (gate.requires_grad or gate.item() != 0):
        raise AssertionError("Frozen gate changed")
    record = dict(dataset=name, arm=arm, seed=seed, epochs=args.epochs, lr=LR,
                  batch_size=BATCH, freeze_gate_zero=args.freeze_gate_zero,
                  test_mse=mse, test_mae=mae, history=history,
                  gate_final=None if gate is None else gate.item(),
                  n_params=sum(p.numel() for p in model.parameters()),
                  gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                  determinism=settings(), data_sha256=digest, data_order_sha256=order_hash.hexdigest(),
                  init_backbone_sha256=initial, init_cpu_rng_sha256=s1, rng_restored=restored,
                  n_train=len(train.dataset), n_test=len(test.dataset),
                  sources=training_sources(), save_preds=args.save_preds)
    folder = args.out / name
    tag = f"{arm}_s{seed}"
    marker = folder / f"{tag}.json"
    marker.unlink(missing_ok=True)
    path = folder / f"{tag}_test_mse_per_window.npy"
    write_array(path, windows)
    record["windows_sha256"] = sha256(path)
    pred_path = folder / f"{tag}_test_preds.npy"
    if preds is not None:
        write_array(pred_path, preds)
    else:
        pred_path.unlink(missing_ok=True)
    if args.check_state:
        arrays = {k: v.cpu().numpy() for k, v in backbone(model).items()}
        atomic(folder / f"{tag}_state.npz", lambda f: np.savez(f, **arrays))
        record["parameter_names"] = [k for k, _ in model.named_parameters()
                                     if not k.startswith("adapter.")]
        record["final_cuda_rng_sha256"] = hashlib.sha256(
            torch.cuda.get_rng_state(device).numpy().tobytes()).hexdigest()
    # Publish this completion marker only after the arrays are in place.
    write_json(marker, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=CHANNELS, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze_gate_zero", action="store_true")
    parser.add_argument("--save_preds", action="store_true")
    parser.add_argument("--check_state", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args)


if __name__ == "__main__":
    main()
