# aligned-ablation

Compare a PyTorch baseline B with an extension E that adds a gated branch.
Building the branch before the prediction head can change that head's initial
weights even with the same seed. Drawing extra dropout masks can then change
every later backbone mask. This package controls both effects so that a
frozen zero gate provides a direct check of the training setup.

Python 3.9+ and PyTorch are required. If NumPy is installed, its global
random state is seeded and restored too. The statistics code uses only the
Python standard library.

```sh
python -m pip install -e .
python -m examples.toy_ablation
python -m pip install pytest
python -m pytest -q
```

The CPU example trains on synthetic regression data for 16 seeds. It prints
both zero-gate reports, the sample variances of the paired test MSE differences
and their ratio with a 95% interval. CUDA tests run when CUDA is available.

## How alignment works

1. `seed_everything(s)` seeds Python, NumPy when available, and PyTorch on
   CPU and all CUDA devices.
2. Build B normally. Save the global RNG states, including the CPU state S1
   immediately after construction.
3. Build E with a private CPU generator seeded with `s + 7919`. Use it to
   initialize the new branch. Copy B's named parameters and buffers into E
   and verify equality. Restore S1 and the other saved states, even on error.
   Temporary draws made by layer constructors leave no net advance.
4. Under the branch paths, replace ordinary `nn.Dropout` layers with
   `PrivateDropout` and reset existing private layers. Each layer creates a
   generator on first use per device, seeded with `s + 7919`. Backbone
   dropout continues to draw from the global stream.

## Minimal example

```python
import torch
from torch import nn
from aligned_ablation import (
    GatedModule, assert_gate_zero_equal, build_aligned, build_plain,
    gate_zero_check, init_with_generator,
)


class Net(nn.Module):
    def __init__(self, extended=False, module_generator=None):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Dropout(0.2))
        self.branch = None
        if extended:
            inner = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.3))
            if module_generator is not None:
                init_with_generator(inner, module_generator)
            self.branch = GatedModule(inner, gate_init=0.1)
        self.head = nn.Linear(8, 1)

    def forward(self, x):
        z = self.encoder(x)
        if self.branch is not None:
            z = z + self.branch(z)
        return self.head(z)


def extend(module_generator):
    return Net(extended=True, module_generator=module_generator)


b, e = build_aligned(Net, extend, seed=7, module_prefixes=["branch"])
s1 = torch.get_rng_state()
assert torch.equal(b.head.weight, e.head.weight)
```

For two sequential CPU runs with fixed batches, call `torch.set_rng_state(s1)`
before each training run. If training uses other global streams, capture and
restore them too, including `torch.cuda.get_rng_state_all()` on CUDA.
Alternatively, build the aligned pair afresh per run and train one member.
Training B first advances the process-wide stream.

`build_plain(Net, extend, seed=7)` independently reseeds each constructor
and passes `None` to the extension factory. A zero-argument factory also
works for plain construction. No tensors are copied and dropout is unchanged.
For ordinary training, each plain model starts at its own post-construction
state. See `examples/toy_ablation.py` for the full comparison.

## Frozen zero-gate check

`GatedModule(inner)` returns `gate * inner(x)`. Its scalar gate starts at
0.1. `freeze_gate_at_zero()` sets it to zero and disables its gradients.
The branch still runs, so accidental draws from the global stream remain
observable. Continue the example with a fixed batch and momentum-free SGD.

```python
x = torch.arange(32, dtype=torch.float32).view(8, 4) / 32
y = x[:, :1]


def train_step(model):
    model.zero_grad(set_to_none=True)
    prediction = model(x)
    (prediction - y).square().mean().backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.01)
    return prediction.detach()


report = assert_gate_zero_equal(b, e, [e.branch], train_step, n_steps=5, seed=7)
assert report == {"n_equal": 4, "n_different": 0, "outputs_equal": True}

bp, ep = build_plain(Net, extend, seed=7)
control = gate_zero_check(bp, ep, ["branch"], train_step, n_steps=5, seed=7)
assert control["n_different"] > 0 and not control["outputs_equal"]
```

The check deep-copies the models, enables training mode and freezes only the
specified gates on the extension copy. Supply gate objects or dotted paths.
The two copies start from the same seeded global RNG state and advance
independently. The callback runs once per model per step, alternating B and E.
Keep a separate optimizer and batch iterator per model if they have state.
Return one prediction tensor per call. The report counts final backbone
parameter tensors and checks every returned prediction with `torch.equal`.
The assertion helper raises `AssertionError` on any mismatch. The original
models and caller's global RNG states are preserved.

## Variance ratio

For each seed compute the same metric difference E minus B under each
construction. Keep both vectors in the same seed order.

```python
from aligned_ablation import paired_variance_ratio

ratio, lower, upper = paired_variance_ratio([1, 2, 3, 4], [0, 1, 0, 1])
assert ratio == 5.0
```

The estimate is `Var(plain_diff) / Var(aligned_diff)`. Values above one
indicate smaller observed variance under alignment. The two-sided 95%
Pitman–Morgan interval uses the within-pair correlation and a Student t
critical value with `n - 2` degrees of freedom. It assumes independent,
bivariate normal pairs. Use at least three finite pairs with positive
variance on both sides. Perfect correlation gives the limiting point
interval. Variance reduction with a trainable gate is empirical.

## Reproducibility and scope

- Build on CPU, then move both models to the same device. Keep backbone
  paths, shapes and dtypes identical. Prefixes are dotted module paths such
  as `"blocks.2.adapter"`. A trailing dot is optional. `"branch"` cannot
  match `"branch_other"`. Each path must contain new parameters. Use
  separate model instances and avoid sharing layers across the boundary.
- `init_with_generator(module, generator)` recursively applies the PyTorch
  defaults for Linear, Conv and transposed Conv in 1D–3D, LayerNorm and
  Embedding. Initialize custom branch parameters with the same generator.
  The generator must match the parameter device.
- `PrivateDropout(p, generator_seed)` uses inverted dropout during training
  and acts as the identity in evaluation. `reset(seed)` restarts all device
  streams. `module_seed_offset` defaults to 7919 for both private initialization
  and dropout. Separate generators with equal seeds can repeat draws. For
  multiple equal-shaped private layers, call `reset` with distinct seeds
  after construction if different masks are needed. Private RNG positions
  are outside `state_dict()`.
- Automatic replacement covers standard out-of-place `nn.Dropout`. Handle
  functional dropout, attention dropout, channel-wise dropout and other
  stochastic operations explicitly. Keep backbone draw order and shapes
  identical. Use the same batches, order and augmentations, with matching
  worker and sampler seeds. Independent NumPy `Generator` objects require
  their own seeds.
- Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the environment before starting
  Python for CUDA runs. Call `torch.use_deterministic_algorithms(True)`
  before training. Unsupported nondeterministic operations may raise errors.
  Different GPU models, software versions or devices can give different
  bit patterns. The zero-gate test checks one configuration at a time.

## MIT License

Copyright (c) 2026 Shaofei Wu and Zongyang Liu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
