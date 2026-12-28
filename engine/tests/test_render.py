import numpy as np
import pytest

import synth
from emulsifier import planner as pl
from emulsifier.audio import SR
from emulsifier.render import CEILING, _grids, render, warp


@pytest.fixture(scope="module")
def pair():
    return (synth.song("a", bpm=120, drift=0.004, vocals=((8, 60),)),
            synth.song("b", bpm=126, drift=0.004, seed=1, vocals=((16, 56),)))


def plan(a, b, kind):
    return max((p for p in pl.candidates(a, b) if p.kind == kind), key=lambda p: p.score)


def hits(x, expected):
    """Offset in ms of the sharpest rise near each expected sample."""
    env = np.sqrt(np.convolve(x.mean(0) ** 2, np.ones(64) / 64, "same"))
    rise = np.maximum(0, env[128:] - env[:-128])
    out = []
    for e in expected.astype(int):
        lo = max(0, e - 64 - 1300)
        out.append((lo + np.argmax(rise[lo:e - 64 + 1300]) - (e - 64)) / SR * 1000)
    return np.array(out)


@pytest.mark.parametrize("semitones", [0, 2])
def test_warp_follows_a_drifting_grid(semitones):
    stems, beats, _ = synth.make(bpm=120, drift=0.02, bars=12)
    src = beats * SR
    dst = np.arange(len(beats)) * 0.52 * SR
    y = warp(stems["drums"], src, dst, semitones)
    base = hits(stems["drums"], src[1:-1])
    moved = hits(y, dst[1:-1] + y.shape[1] - dst[-1])
    assert np.abs(moved - base).max() < 10
    assert np.abs(np.median(moved - base)) < 4


@pytest.mark.parametrize("kind", [pl.ACAPELLA, pl.BLEND, pl.BRIDGE, pl.ECHO])
def test_mix(pair, kind):
    a, b = pair
    p = plan(a, b, kind)
    mix = render(a, b, p)
    x, s, e = mix.audio, int(mix.start * SR), int(mix.end * SR)
    assert np.isfinite(x).all() and np.abs(x).max() <= CEILING + 1e-6

    # Outside the transition each song is untouched apart from volume.
    head = a.mix[:, :s - 2000]
    k = np.vdot(x[:, :s - 2000], head) / np.vdot(head, head)
    assert np.abs(x[:, :s - 2000] - k * head).max() < 1e-3
    cut = int(round(b.bar_time(p.b_start + p.b_bars) * SR))
    late = 3 * SR * 3                       # echoes have died away
    m = x.shape[1] - e - late
    tail = b.mix[:, cut + late:cut + late + m]
    y = x[:, e + late:e + late + tail.shape[1]]
    k = np.vdot(y, tail) / np.vdot(tail, tail)
    assert np.abs(y - k * tail).max() < 3e-3

    if kind == pl.ECHO:
        return
    # Every beat keeps landing on time, straight through both joins.
    _, _, dst = _grids(a, b, p)
    after = b.beats[b.downbeats[p.b_start + p.b_bars]:][1:9]
    before = a.beats[:a.downbeats[p.a_start]][-8:]
    grid = np.concatenate([before * SR, s + dst, e + (after - b.bar_time(p.b_start + p.b_bars)) * SR])
    off = hits(x, grid)
    # A few hits may read wrong because the detector can grab a chord change instead of a drum.
    assert np.mean(np.abs(off) < 8) > 0.95 and np.median(np.abs(off)) < 6
    # No hole in the sound.
    level = np.sqrt((x[:, s - 2 * SR:e + 2 * SR] ** 2).mean(0))
    blocks = level[:len(level) // SR * SR].reshape(-1, SR).mean(1)
    assert blocks.min() > 0.25 * np.median(blocks)


def test_both_beats_line_up_during_a_blend(pair):
    a, b = pair
    p = plan(a, b, pl.BLEND)
    src_a, src_b, dst = _grids(a, b, p)
    grid = dst[1:-1] + 529
    gap = (hits(warp(a.stems["drums"], src_a, dst), grid)
           - hits(warp(b.stems["drums"], src_b, dst), grid))
    assert np.abs(gap).max() < 8
