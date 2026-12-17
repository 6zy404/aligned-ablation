"""CPU regression tests and optional CUDA checks."""

import random

import pytest
import torch
from torch import nn

from aligned_ablation import (
    GatedModule,
    PrivateDropout,
    assert_gate_zero_equal,
    build_aligned,
    build_plain,
    gate_zero_check,
    init_with_generator,
    paired_variance_ratio,
    seed_everything,
)


class Net(nn.Module):
    def __init__(self, extended=False, generator=None):
        super().__init__()
        self.first = nn.Linear(5, 8)
        self.dropout = nn.Dropout(0.25)
        self.register_buffer("shift", torch.rand(8))
        self.register_buffer("scale", torch.rand(8), persistent=False)
        self.branch = None
        if extended:
            inner = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5))
            if generator is not None:
                init_with_generator(inner, generator)
            self.branch = GatedModule(inner)
        self.last = nn.Linear(8, 2)

    def forward(self, x):
        h = self.dropout(self.first(x) * self.scale + self.shift)
        if self.branch is not None:
            h = h + self.branch(h)
        return self.last(h)


def extend(module_generator):
    return Net(True, module_generator)


def train_step(model):
    if model.branch is not None:
        assert not model.branch.gate.requires_grad
        assert model.branch.gate.item() == 0
    device = model.first.weight.device
    x = torch.randn(12, 5, device=device) * random.random()
    model.zero_grad(set_to_none=True)
    pred = model(x)
    pred.square().mean().backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.05)
    return pred.detach()


def test_python_and_torch_seeds():
    def draw():
        assert seed_everything(9) is None
        return random.random(), torch.rand(5).tolist()

    assert draw() == draw()


def test_numpy_seed_when_installed():
    np = pytest.importorskip("numpy")
    seed_everything(9)
    first = np.random.rand(3)
    seed_everything(9)
    assert np.array_equal(first, np.random.rand(3))


@pytest.mark.parametrize("offset", [7919, 13])
def test_alignment_and_restoration(offset):
    seed_everything(17)
    reference = Net()
    s1 = torch.get_rng_state()

    def factory(module_generator):
        assert torch.equal(s1, torch.get_rng_state())
        assert module_generator.initial_seed() == 17 + offset
        return extend(module_generator)

    base, ext = build_aligned(Net, factory, 17, ["branch."], offset)
    assert torch.equal(s1, torch.get_rng_state())
    for name, p in base.named_parameters():
        other = ext.get_parameter(name)
        assert torch.equal(p, reference.get_parameter(name))
        assert torch.equal(p, other)
        assert p.data_ptr() != other.data_ptr()
    for name, buf in base.named_buffers():
        assert torch.equal(buf, ext.get_buffer(name))
    assert isinstance(ext.dropout, nn.Dropout)
    private = ext.branch.inner[1]
    assert isinstance(private, PrivateDropout)
    assert private.generator_seed == 17 + offset
    seed_everything(17 + offset)
    expected = nn.Linear(8, 8)
    assert torch.equal(expected.weight, ext.branch.inner[0].weight)
    assert torch.equal(expected.bias, ext.branch.inner[0].bias)


def test_explicit_private_dropout_and_plain_factory():
    def factory(*, module_generator):
        model = extend(module_generator)
        model.branch.inner[1] = PrivateDropout(0.5, 0)
        return model

    _, ext = build_aligned(Net, factory, 8, "branch")
    assert ext.branch.inner[1].generator_seed == 8 + 7919
    _, plain = build_plain(Net, lambda: Net(True), 8)
    assert isinstance(plain.branch.inner[1], nn.Dropout)


def test_live_gate_keeps_backbone_masks_in_step():
    base, ext = build_aligned(Net, extend, 7, "branch")
    s1 = torch.get_rng_state()

    def masks(model):
        result = []
        hook = model.dropout.register_forward_hook(
            lambda layer, inputs, out: result.append(out != 0)
        )
        torch.set_rng_state(s1)
        for _ in range(5):
            model(torch.ones(16, 5))
        hook.remove()
        return torch.stack(result), torch.get_rng_state()

    left, end_left = masks(base)
    right, end_right = masks(ext)
    assert torch.equal(left, right)
    assert torch.equal(end_left, end_right)


@pytest.mark.parametrize("problem", ["extra", "missing", "shape", "overlap"])
def test_invalid_backbone_and_rng_rollback(problem):
    seed_everything(4)
    Net()
    state = torch.get_rng_state()

    def broken(gen):
        ext = extend(gen)
        if problem == "extra":
            ext.branch_other = nn.Linear(2, 2)
        elif problem == "missing":
            del ext.last
        elif problem == "shape":
            ext.last = nn.Linear(8, 3)
        return ext

    paths = ["branch", "first"] if problem == "overlap" else ["branch"]
    with pytest.raises(ValueError):
        build_aligned(Net, broken, 4, paths)
    assert torch.equal(state, torch.get_rng_state())


def test_private_initialization_matches_defaults():
    def layers():
        return nn.Sequential(
            nn.Linear(5, 4), nn.Conv1d(4, 4, 3, groups=2),
            nn.Conv2d(3, 4, 2, bias=False), nn.Conv3d(2, 3, 2),
            nn.ConvTranspose2d(4, 2, 3), nn.LayerNorm(4),
            nn.Embedding(10, 5, padding_idx=2),
        )

    seed_everything(12)
    expected = layers()
    actual = layers()
    with torch.no_grad():
        for p in actual.parameters():
            p.fill_(7)
    state = torch.get_rng_state()
    init_with_generator(actual, torch.Generator().manual_seed(12))
    assert torch.equal(state, torch.get_rng_state())
    for a, b in zip(actual.parameters(), expected.parameters()):
        assert torch.equal(a, b)


def test_zero_gate_aligned_and_copies_untouched():
    base, ext = build_aligned(Net, extend, 3, ["branch"])
    original = [p.detach().clone() for p in ext.parameters()]
    base.eval()
    ext.eval()
    before = torch.get_rng_state()
    result = assert_gate_zero_equal(base, ext, [ext.branch], train_step, 5, 23)
    assert result == {"n_equal": 4, "n_different": 0, "outputs_equal": True}
    assert torch.equal(before, torch.get_rng_state())
    assert not base.training and not ext.training
    assert ext.branch.gate.requires_grad and ext.branch.gate.ndim == 0
    assert all(torch.equal(a, b) for a, b in zip(original, ext.parameters()))


def test_plain_is_a_negative_control():
    base, ext = build_plain(Net, extend, 3)
    assert torch.equal(base.first.weight, ext.first.weight)
    assert not torch.equal(base.last.weight, ext.last.weight)
    assert isinstance(ext.branch.inner[1], nn.Dropout)
    args = (base, ext, ["branch"], train_step, 5, 23)
    report = gate_zero_check(*args)
    assert report["n_different"] > 0
    assert not report["outputs_equal"]
    with pytest.raises(AssertionError):
        assert_gate_zero_equal(*args)


def test_stream_drift_alone_is_detected():
    base, ext = build_aligned(Net, extend, 3, ["branch"])
    ext.branch.inner[1] = nn.Dropout(0.5)
    args = (base, ext, ["branch"], train_step)
    assert gate_zero_check(*args, 1, 23)["outputs_equal"]
    assert not gate_zero_check(*args, 3, 23)["outputs_equal"]


def check_dropout(device, get_state):
    x = torch.ones(1024, device=device)
    layer = PrivateDropout(0.5, 17)
    state = get_state()
    first = layer(x)
    assert set(first.tolist()) == {0.0, 2.0}
    assert not torch.equal(first, layer(x))
    layer.reset(17)
    assert layer.eval()(x) is x
    assert torch.equal(first, layer.train()(x))
    assert torch.equal(state, get_state())


def test_private_dropout_cpu():
    check_dropout("cpu", torch.get_rng_state)
    x = torch.ones(5, requires_grad=True)
    assert PrivateDropout(0, 1)(x) is x
    PrivateDropout(1, 1)(x).sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x))
    with pytest.raises(ValueError):
        PrivateDropout(1.1, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_dropout_and_gate():
    check_dropout("cuda", torch.cuda.get_rng_state)
    base, ext = build_aligned(Net, extend, 13, "branch")
    base.cuda()
    ext.cuda()
    state = torch.cuda.get_rng_state()
    assert_gate_zero_equal(base, ext, "branch", train_step, 4, 19)
    assert torch.equal(state, torch.cuda.get_rng_state())


@pytest.mark.parametrize("plain, aligned, expected", [
    # df=1 and df=2 have closed-form t quantiles.
    ([1, 2, 3], [1, 4, 1], (1 / 3, 0.000514570836224711, 215.929670492615)),
    ([1, 2, 3, 4], [0, 1, 0, 1], (5, 0.158283667703374, 157.944280434861)),
    # df=6, t(0.975) = 2.4469118511449692, nonzero correlation.
    ([2, -1, 3, 7, 0, 4, -2, 5], [1, 0, 2, 3, 1, -1, 1, 2],
     (6.206896551724138, 1.265758558133547, 30.43674052705101)),
    ([2, 4, 6], [3, 2, 1], (4, 4, 4)),
])
def test_paired_variance_ratio(plain, aligned, expected):
    assert paired_variance_ratio(plain, aligned) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("bad", [[1, 2], [0, 0, 0], [1, 2, float("nan")]])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError):
        paired_variance_ratio([1, 2, 3], bad)
