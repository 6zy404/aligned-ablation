"""Channel-independent patch forecasting and paired initialization."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from data import SEQ, PRED

DIM, HEADS, FF, BOTTLENECK = 128, 16, 256, 32
PATCH, STRIDE, DROP = 16, 8, 0.2
PATCHES = (SEQ + STRIDE - PATCH) // STRIDE + 1
OFFSET = 7919


class Block(nn.Module):
    """Post-norm encoder with residual attention scores across layers."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.attn_drop = nn.Dropout(DROP)
        self.proj = nn.Linear(DIM, DIM)
        self.drop1 = nn.Dropout(DROP)
        self.norm1 = nn.BatchNorm1d(DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, FF), nn.GELU(), nn.Dropout(DROP),
                                nn.Linear(FF, DIM))
        self.drop2 = nn.Dropout(DROP)
        self.norm2 = nn.BatchNorm1d(DIM)

    def forward(self, x, previous=None):
        b, n, d = x.shape
        width = d // HEADS
        qkv = self.qkv(x).reshape(b, n, 3, HEADS, width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (width ** -0.5)
        if previous is not None:
            scores = scores + previous
        weights = self.attn_drop(scores.softmax(dim=-1))
        attended = (weights @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop1(self.proj(attended))
        x = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop2(self.ff(x))
        # Keep identical strides at the next layer with and without the adapter.
        return self.norm2(x.transpose(1, 2)).transpose(1, 2).contiguous(), scores


class PrivateLinear(nn.Linear):
    """Override the very first reset, including the one inside Linear.__init__."""

    def __init__(self, inputs, outputs, generator):
        self._init_rng = generator
        super().__init__(inputs, outputs)
        self._init_rng = None

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5), generator=self._init_rng)
        bound = 1 / math.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound, generator=self._init_rng)


class Adapter(nn.Module):
    def __init__(self, freeze, init_rng=None):
        super().__init__()

        def linear(i, o):
            return nn.Linear(i, o) if init_rng is None else PrivateLinear(i, o, init_rng)

        self.down = linear(DIM, BOTTLENECK)
        self.up = linear(BOTTLENECK, DIM)
        self.gate = nn.Parameter(torch.tensor(0.0 if freeze else 0.1), requires_grad=not freeze)
        self.drop = nn.Dropout(DROP)
        self.mask_rng = None

    def forward(self, x):
        # Exercise the real mask and gradient path even in the zero-gate test.
        z = F.gelu(self.down(x))
        if self.mask_rng is None:
            z = self.drop(z)
        elif self.training:
            keep = torch.rand(z.shape, device=z.device, generator=self.mask_rng) >= DROP
            z = z * keep / (1 - DROP)
        return x + self.gate * self.up(z)


class Forecaster(nn.Module):
    def __init__(self, extended=False, freeze=False, init_rng=None):
        super().__init__()
        self.embed = nn.Linear(PATCH, DIM)
        self.pos = nn.Parameter(torch.empty(1, PATCHES, DIM))
        nn.init.uniform_(self.pos, -0.02, 0.02)
        self.drop = nn.Dropout(DROP)
        self.first = Block()
        self.second = Block()
        if init_rng is not None:
            before = torch.get_rng_state()
        self.adapter = Adapter(freeze, init_rng) if extended else None
        if init_rng is not None and not torch.equal(before, torch.get_rng_state()):
            raise AssertionError("Private initialization changed the global CPU stream")
        self.third = Block()
        self.head = nn.Sequential(nn.Dropout(0.0), nn.Linear(DIM * PATCHES, PRED))

    def forward(self, x):
        # [batch, time, channels] -> one shared encoder and head per channel.
        b, _, c = x.shape
        x = F.pad(x.transpose(1, 2), (0, STRIDE), mode="replicate")
        patches = x.unfold(-1, PATCH, STRIDE).reshape(b * c, PATCHES, PATCH)
        x = self.drop(self.embed(patches) + self.pos)
        x, scores = self.first(x)
        x, scores = self.second(x, scores)
        if self.adapter is not None:
            x = self.adapter(x)
        x, _ = self.third(x, scores)
        return self.head(x.transpose(1, 2).flatten(1)).reshape(b, c, PRED).transpose(1, 2)


def backbone(model):
    return {k: v for k, v in model.state_dict().items() if not k.startswith("adapter.")}


def fingerprint(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        a = tensor.detach().cpu().numpy()
        h.update(f"{key}|{a.dtype}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def build_model(arm, seed, freeze, device):
    """Caller seeds all streams first. Build on CPU before transfer."""
    if arm in ("base", "plain"):
        model = Forecaster(arm == "plain", freeze)
        return model, fingerprint(backbone(model))
    if arm != "aligned":
        raise ValueError(arm)

    base = Forecaster()
    s1 = torch.get_rng_state()
    try:
        original = base.state_dict()
        initial = fingerprint(original)
        private = torch.Generator().manual_seed(seed + OFFSET)
        model = Forecaster(True, freeze, private)
        missing, unexpected = model.load_state_dict(original, strict=False)
        extra = {"adapter." + k for k, _ in model.adapter.named_parameters()}
        if unexpected or set(missing) != extra or model.state_dict().keys() - original.keys() != extra:
            raise AssertionError((missing, unexpected))
        if fingerprint(backbone(model)) != initial:
            raise AssertionError("Backbone copy changed bits")
    finally:
        torch.set_rng_state(s1)
    del base, original
    model.adapter.mask_rng = torch.Generator(device=device).manual_seed(seed + OFFSET)
    return model, initial
