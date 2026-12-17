"""Compare paired held-out MSE differences on a tiny CPU regression task."""

import sys
from pathlib import Path
from statistics import variance

import torch
from torch import nn

if __package__ in (None, ""):
    # Allow direct execution from a source checkout before installation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aligned_ablation import (
    GatedModule,
    assert_gate_zero_equal,
    build_aligned,
    build_plain,
    gate_zero_check,
    init_with_generator,
    paired_variance_ratio,
)


class MLP(nn.Module):
    def __init__(self, extended=False, module_generator=None):
        super().__init__()
        self.encoder = nn.Linear(12, 32)
        self.dropout = nn.Dropout(0.3)
        self.branch = None
        if extended:
            # Construct the branch before the head to shift its plain initialization.
            inner = nn.Sequential(
                nn.Linear(32, 8), nn.ReLU(), nn.Dropout(0.3), nn.Linear(8, 32)
            )
            if module_generator is not None:
                init_with_generator(inner, module_generator)
            self.branch = GatedModule(inner)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        z = self.dropout(self.encoder(x).relu())
        if self.branch is not None:
            z = z + self.branch(z)
        return self.head(z)


def extension(module_generator):
    return MLP(extended=True, module_generator=module_generator)


def step(model, x, y):
    model.zero_grad(set_to_none=True)
    prediction = model(x)
    (prediction - y).square().mean().backward()
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                param.add_(param.grad, alpha=-0.03)
    return prediction.detach()


def score(model, start, x, y):
    torch.set_rng_state(start)
    model.train()
    for _ in range(3):
        for i in range(0, 256, 32):
            step(model, x[i:i + 32], y[i:i + 32])
    model.eval()
    with torch.no_grad():
        return (model(x[256:]) - y[256:]).square().mean().item()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = torch.Generator().manual_seed(2026)
    x = torch.randn(512, 12, generator=data)
    y = (x[:, :1].sin() + 0.5 * x[:, 1:2] * x[:, 2:3]
         + 0.3 * torch.randn(512, 1, generator=data))

    def train_step(model):
        return step(model, x[:32], y[:32])

    plain_diff, aligned_diff = [], []
    for seed in range(16):
        base, aligned = build_aligned(MLP, extension, seed, ["branch"])
        after_base = torch.get_rng_state()
        plain_base, plain = build_plain(MLP, extension, seed)
        after_plain = torch.get_rng_state()
        if seed == 0:
            ok = assert_gate_zero_equal(base, aligned, [aligned.branch], train_step, 6, seed)
            control = gate_zero_check(plain_base, plain, ["branch"], train_step, 6, seed)
            print("Frozen zero gate, aligned:", ok)
            print("Frozen zero gate, plain:  ", control)
            if control["n_different"] == 0 or control["outputs_equal"]:
                raise AssertionError("Expected the plain control to diverge")

        # Both comparisons use the same baseline score. Each plain arm starts
        # at its own post-construction state. The aligned arms both start at S1.
        reference = score(base, after_base, x, y)
        plain_diff.append(score(plain, after_plain, x, y) - reference)
        aligned_diff.append(score(aligned, after_base, x, y) - reference)

    ratio, lower, upper = paired_variance_ratio(plain_diff, aligned_diff)
    print(f"Variance of paired MSE differences over {len(plain_diff)} seeds (E - B)")
    print(f"  plain    {variance(plain_diff):.6g}")
    print(f"  aligned  {variance(aligned_diff):.6g}")
    print(f"  plain / aligned = {ratio:.3f}  (95% CI {lower:.3f}, {upper:.3f})")


if __name__ == "__main__":
    main()
