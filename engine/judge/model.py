"""The judge: a small network that hears a passage and reports faults and where they are, or whether two parts fit."""

import torch
from torch import nn
import torch.nn.functional as F

from .examples import FAULTS
from .features import FLOOR, SPAN

CHANNELS = 2            # faults: the mix and its singer.  fit: one side and the other


class Block(nn.Module):
    def __init__(self, a, b, stride):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(),
                                  nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Conv2d(a, b, 1, stride, bias=False)

    def forward(self, x):
        return F.silu(self.main(x) + self.skip(x))


class Wide(nn.Module):
    """Looks further along the passage without losing the exact moment."""
    def __init__(self, n, step):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(n, n, 5, padding=2 * step, dilation=step, bias=False), nn.BatchNorm1d(n),
                                 nn.SiLU(), nn.Dropout(.1), nn.Conv1d(n, n, 1))

    def forward(self, x):
        return x + self.net(x)


class Judge(nn.Module):
    def __init__(self, outputs: int, whole: bool):
        super().__init__()
        self.whole = whole
        self.net = nn.Sequential(
            nn.Conv2d(CHANNELS, 32, (7, 5), (1, 1), (3, 2), bias=False), nn.BatchNorm2d(32), nn.SiLU(),
            Block(32, 48, (2, 2)), Block(48, 96, (2, 2)), Block(96, 128, (3, 1)), Block(128, 128, (2, 1)))
        self.fold = nn.Conv2d(128, 192, (7, 1))
        self.time = nn.Sequential(nn.BatchNorm1d(192), nn.SiLU(), *[Wide(192, d) for d in (1, 2, 4, 8, 16)])
        self.out = nn.Conv1d(192, outputs * (2 if whole else 1), 1)

    def forward(self, x):
        h = self.time(self.fold(self.net(x)).squeeze(2))
        y = self.out(h)
        if not self.whole:
            return y                                            # (batch, faults, frames / 4)
        score, weight = y.chunk(2, 1)
        return (score * weight.softmax(-1)).sum(-1)              # (batch, outputs)


def fault_judge():
    return Judge(len(FAULTS), False)


def fit_judge():
    return Judge(2, True)                                        # out of time, notes clash


def layer_power(a, b, w, g):
    """Bytes from `gather`, (batch, layers, rows, frames) -> power of each layer."""
    w = w[:, :, None]
    db = (a.float() * (1 - w) + b.float() * w) * (SPAN / 255) + FLOOR + g[:, :, None]
    return 10 ** (db / 10)


def to_input(p, floor=-50.0):
    """Power -> what the network sees. Quiet separation leftovers are hidden below the floor."""
    return (10 * torch.log10(p + 1e-9)).clamp(min=floor, max=20) / 20 + .75


def disguise(x, gen=None):
    """Random tone, loudness and masked bands, so recordings cannot be recognised by their sound."""
    n, c, rows, t = x.shape
    line = torch.linspace(-1, 1, rows, device=x.device)[None, None, :, None]
    x = x + torch.randn(n, 1, 1, 1, device=x.device) * .12 + torch.randn(n, c, 1, 1, device=x.device) * .1 * line
    at = torch.randint(0, rows, (n, 1, 1, 1), device=x.device)
    size = torch.randint(0, 14, (n, 1, 1, 1), device=x.device)
    r = torch.arange(rows, device=x.device)[None, None, :, None]
    return x.masked_fill((r >= at) & (r < at + size), -1.75) + torch.randn_like(x) * .02
