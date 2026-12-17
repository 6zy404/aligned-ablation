"""Align stochastic training of a baseline and its gated extension."""

import copy
import inspect
import math
import random

import torch
from torch import nn

from ._stats import paired_variance_ratio

try:
    import numpy as np
except ImportError:
    np = None

__all__ = [
    "seed_everything", "PrivateDropout", "GatedModule", "init_with_generator",
    "build_aligned", "build_plain", "gate_zero_check", "assert_gate_zero_equal",
    "paired_variance_ratio",
]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy when installed, and the CPU and CUDA torch streams."""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed % (2**32))
    torch.manual_seed(seed)  # Seeds CPU and all CUDA devices.


def _snapshot():
    return (
        random.getstate(),
        np.random.get_state() if np is not None else None,
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def _restore(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    if numpy is not None:
        np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)


class PrivateDropout(nn.Module):
    """Inverted dropout with a lazy, independent generator per input device."""

    def __init__(self, p: float, generator_seed: int):
        super().__init__()
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.p = float(p)
        self.reset(generator_seed)

    def reset(self, seed: int) -> None:
        """Restart the sequence on every device at the next training call."""
        self.generator_seed = seed
        self._generators = {}

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            return x * 0
        if x.device not in self._generators:
            gen = torch.Generator(device=x.device)
            self._generators[x.device] = gen.manual_seed(self.generator_seed)
        keep = torch.empty_like(x).bernoulli_(
            1 - self.p, generator=self._generators[x.device]
        )
        return x * keep / (1 - self.p)


class GatedModule(nn.Module):
    """Scale a branch by a trainable scalar. The caller adds the residual."""

    def __init__(self, inner: nn.Module, gate_init: float = 0.1):
        super().__init__()
        self.inner = inner
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x):
        # Keep running the branch at zero to expose accidental RNG consumption.
        return self.gate * self.inner(x)

    @torch.no_grad()
    def freeze_gate_at_zero(self) -> None:
        self.gate.zero_()
        self.gate.requires_grad_(False)
        self.gate.grad = None


_AFFINE = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
           nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


@torch.no_grad()
def init_with_generator(module: nn.Module, generator: torch.Generator) -> nn.Module:
    """Reinitialize supported layers in traversal order and return the module.

    The generator must match the parameter device. Custom parameters, including
    scalar gates, are left to the caller.
    """
    if generator is None:
        raise ValueError("A private generator is required")
    for layer in module.modules():
        if isinstance(layer, _AFFINE):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
            if layer.bias is not None:
                fan_in = math.prod(layer.weight.shape[1:])
                bound = 1 / math.sqrt(fan_in) if fan_in else 0
                layer.bias.uniform_(-bound, bound, generator=generator)
        elif isinstance(layer, nn.LayerNorm):
            if layer.weight is not None:
                layer.weight.fill_(1)
            if layer.bias is not None:
                layer.bias.zero_()
        elif isinstance(layer, nn.Embedding):
            layer.weight.normal_(generator=generator)
            if layer.padding_idx is not None:
                layer.weight[layer.padding_idx].zero_()
    return module


def _paths(module_prefixes):
    if isinstance(module_prefixes, str):
        module_prefixes = [module_prefixes]
    paths = tuple(p.rstrip(".") for p in module_prefixes)
    if not paths or any(not p for p in paths):
        raise ValueError("Specify at least one nonempty module path")
    return paths


def _under(name, paths):
    return any(name == path or name.startswith(path + ".") for path in paths)


@torch.no_grad()
def _copy_backbone(baseline, extension, paths):
    # Include nonpersistent buffers (e.g. lookup tables) as well as parameters.
    for kind in ("named_parameters", "named_buffers"):
        base = dict(getattr(baseline, kind)(remove_duplicate=False))
        ext = dict(getattr(extension, kind)(remove_duplicate=False))
        branch = {name for name in ext if _under(name, paths)}
        missing = base.keys() - ext.keys()
        extra = ext.keys() - base.keys() - branch
        overlap = base.keys() & branch
        if missing or extra or overlap:
            raise ValueError(
                f"{kind}: missing={sorted(missing)}, unexpected={sorted(extra)}, "
                f"prefix overlaps backbone={sorted(overlap)}"
            )
        if kind == "named_parameters":
            for path in paths:
                if not any(_under(name, (path,)) for name in branch):
                    raise ValueError(f"No new parameters under {path!r}")
        for name, src in base.items():
            dst = ext[name]
            if src.shape != dst.shape or src.dtype != dst.dtype or src.device != dst.device:
                raise ValueError(f"Incompatible backbone tensor: {name}")
            dst.copy_(src)
        for name, src in base.items():
            if not torch.equal(src, ext[name]):
                raise ValueError(f"Backbone copy failed: {name}")


def _privatize_dropout(extension, paths, seed):
    replacements = {}
    for name, layer in list(extension.named_modules(remove_duplicate=False)):
        if not _under(name, paths):
            continue
        if isinstance(layer, PrivateDropout):
            layer.reset(seed)
        elif type(layer) is nn.Dropout:
            if layer.inplace:
                raise ValueError(f"In-place dropout is unsupported: {name}")
            parent, _, key = name.rpartition(".")
            if layer not in replacements:
                replacements[layer] = PrivateDropout(layer.p, seed).train(layer.training)
            setattr(extension.get_submodule(parent), key, replacements[layer])


def _make_extension(factory, generator):
    # Bind before calling so a TypeError inside a constructor is never retried.
    signature = inspect.signature(factory)
    if "module_generator" in signature.parameters:
        param = signature.parameters["module_generator"]
        if param.kind == inspect.Parameter.KEYWORD_ONLY:
            return factory(module_generator=generator)
    if generator is None:
        try:
            signature.bind(None)
        except TypeError:
            return factory()
    return factory(generator)


def build_aligned(build_baseline, build_extension, seed, module_prefixes,
                  module_seed_offset=7919):
    """Build a CPU pair and leave global streams at the post-baseline state.

    build_extension(module_generator) must use the supplied CPU generator for
    new parameters. Prefixes are dotted paths to extension-only submodules.
    """
    paths = _paths(module_prefixes)
    seed_everything(seed)
    baseline = build_baseline()
    after_baseline = _snapshot()
    try:
        private_seed = seed + module_seed_offset
        generator = torch.Generator(device="cpu").manual_seed(private_seed)
        extension = _make_extension(build_extension, generator)
        _copy_backbone(baseline, extension, paths)
        _privatize_dropout(extension, paths, private_seed)
    finally:
        _restore(after_baseline)
    return baseline, extension


def build_plain(build_baseline, build_extension, seed):
    """Reseed each constructor separately. Pass None for ordinary initialization."""
    seed_everything(seed)
    baseline = build_baseline()
    seed_everything(seed)
    extension = _make_extension(build_extension, None)
    return baseline, extension


def _gate_paths(extension, gate_modules):
    if isinstance(gate_modules, (str, nn.Module)):
        gate_modules = [gate_modules]
    names = {id(module): name for name, module in extension.named_modules()}
    paths = []
    for gate in gate_modules:
        path = gate if isinstance(gate, str) else names.get(id(gate))
        if path is None or path not in names.values():
            raise ValueError(f"Gate does not belong to extension: {gate!r}")
        paths.append(path)
    if not paths:
        raise ValueError("At least one gate is required")
    return paths


def gate_zero_check(baseline, extension, gate_modules, train_step, n_steps, seed):
    """Compare all step outputs and final backbone parameters on training copies.

    Supply gate objects from extension or their dotted paths. Each call to
    train_step(model) updates its argument and returns a prediction tensor.
    Keep optimizer and data iterator state separate for the two copies.
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    paths = _gate_paths(extension, gate_modules)
    original = _snapshot()
    try:
        base = copy.deepcopy(baseline).train()
        ext = copy.deepcopy(extension).train()
        for path in paths:
            ext.get_submodule(path).freeze_gate_at_zero()

        # Advance each stream independently. Resetting both at every step
        # would hide random draws made after the last backbone dropout.
        seed_everything(seed)
        base_state = ext_state = _snapshot()
        outputs_equal = True
        for _ in range(n_steps):
            _restore(base_state)
            left = train_step(base)
            base_state = _snapshot()
            _restore(ext_state)
            right = train_step(ext)
            ext_state = _snapshot()
            if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
                raise TypeError("train_step must return a prediction tensor")
            if not torch.equal(left, right):
                outputs_equal = False

        params = dict(ext.named_parameters())
        same = different = 0
        for name, param in base.named_parameters():
            if name in params and torch.equal(param, params[name]):
                same += 1
            else:
                different += 1
        return dict(n_equal=same, n_different=different, outputs_equal=outputs_equal)
    finally:
        _restore(original)


def assert_gate_zero_equal(baseline, extension, gate_modules, train_step, n_steps, seed):
    """Run gate_zero_check, raise on a mismatch and otherwise return the report."""
    result = gate_zero_check(baseline, extension, gate_modules, train_step, n_steps, seed)
    if result["n_different"] or not result["outputs_equal"]:
        raise AssertionError(f"Frozen zero gate mismatch: {result}")
    return result
