"""B2 zero-gate check. No training JSONs or prediction files are created."""
import argparse
from pathlib import Path

from b2 import ARMS, DEFAULT_DATA
from train import DEVICE, configure, load_data, run

import torch


def snapshot(data, arm, peak_lr):
    model, logits, record = run(data, arm, seed=0, epochs=1, freeze_gate=(arm != "base"), peak_lr=peak_lr)
    params = {k: p.detach().cpu() for k, p in model.named_parameters()
              if not k.startswith("adapter.")}
    return params, logits, record["data_choices_sha256"], torch.cuda.get_rng_state(DEVICE)


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise AssertionError(f"Backbone key mismatch: {reference.keys() ^ candidate.keys()}")
    different = [k for k in reference if not torch.equal(reference[k], candidate[k])]
    if different:
        print(f"  {len(different)}/{len(reference)} tensors differ; first: {different[0]}")
    return not different


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--peak_lr", type=float, default=1e-3)
    args = parser.parse_args()
    configure()
    data = load_data(args.data)
    params, logits, digest, cuda_state = snapshot(data, "base", args.peak_lr)
    passed = True
    for arm in ARMS[1:]:
        other_params, other_logits, other_digest, other_state = snapshot(data, arm, args.peak_lr)
        print(f"base vs {arm} (g frozen at 0)")
        same_data = digest == other_digest
        same_params = compare(params, other_params)
        same_logits = torch.equal(logits, other_logits)
        same_state = torch.equal(cuda_state, other_state)
        print(f"  data choices equal={same_data}  backbone parameters equal={same_params}"
              f"  logits equal={same_logits}  final global CUDA RNG equal={same_state}",
              flush=True)
        passed &= same_data
        if arm == "full":
            passed &= same_params and same_logits
        elif arm in ("plain", "stream"):
            passed &= not (same_params and same_logits)
        # B2 explicitly allows either outcome for Init. RNG states are diagnostic.
    if not passed:
        raise SystemExit("FAIL: zero-gate check")
    print("PASS: zero-gate check")


if __name__ == "__main__":
    main()
