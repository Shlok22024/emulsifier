"""Turns a Plan into audio. B's grid is never bent during an acapella blend."""

from dataclasses import dataclass

import numpy as np
from python_stretch.Signalsmith import Stretch
from scipy.signal import butter, sosfilt

from .analysis import STEMS, Song
from .audio import SR
from .planner import ACAPELLA, BLEND, ECHO, Plan

EDGE = int(0.012 * SR)      # crossfade that ends exactly on each join
CEILING = 10 ** (-1 / 20)


@dataclass
class Mix:
    audio: np.ndarray
    start: float            # seconds, transition start in the output
    end: float
    layers: dict            # transition-only audio per song, for tests


def _take(x, start, stop):
    """x[start:stop], padded with silence where it runs past the ends."""
    out = np.zeros((2, stop - start), np.float32)
    lo, hi = max(0, start), min(x.shape[1], stop)
    if hi > lo:
        out[:, lo - start:hi - start] = x[:, lo:hi]
    return out


def warp(x, src, dst, semitones=0.0):
    """Fit x so that sample src[i] lands on dst[i]. Returns audio from dst[0]-EDGE to dst[-1]."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    origin = int(round(dst[0])) - EDGE
    out = np.zeros((2, int(round(dst[-1])) - origin), np.float32)
    i = 0
    while i < len(src) - 1:
        # Longest run that one constant speed can follow to within 4 ms.
        k = i + 1
        while k + 1 < len(src):
            line = np.interp(dst[i:k + 2], [dst[i], dst[k + 1]], [src[i], src[k + 1]])
            if np.abs(line - src[i:k + 2]).max() > 0.004 * SR:
                break
            k += 1
        d0, d1 = int(round(dst[i])), int(round(dst[k]))
        speed = (src[k] - src[i]) / (dst[k] - dst[i])
        want = d1 - d0 + EDGE
        if abs(speed - 1) < 1e-4 and abs(semitones) < 0.02:
            s0 = int(round(src[i]))
            piece = _take(x, s0 - EDGE, s0 - EDGE + want)
        else:
            margin = SR // 5
            s0 = int(round(src[i] - margin * speed))
            tool = Stretch(1)
            tool.preset(2, SR)
            tool.setTimeFactor(speed)
            tool.setTransposeSemitones(semitones, 8000 / SR)
            y = tool.process(_take(x, s0, int(round(src[k] + margin * speed))))
            piece = _take(y, margin - EDGE, margin - EDGE + want)
        ramp = np.linspace(0, 1, EDGE, dtype=np.float32)
        piece[:, :EDGE] *= ramp
        if k < len(src) - 1:
            piece[:, -EDGE:] *= 1 - ramp
        at = d0 - EDGE - origin
        out[:, at:at + want] += piece
        i = k
    out[:, -EDGE:] *= np.linspace(1, 0, EDGE, dtype=np.float32)
    return out


def _curve(points, total, bars):
    """Gain over the region from (bar, gain) points."""
    pos, gain = zip(*points)
    t = np.linspace(0, bars, total - EDGE, endpoint=False)
    body = np.interp(t, pos, gain)
    return np.concatenate([np.full(EDGE, body[0]), body]).astype(np.float32)


def _echo(tail, period, feedback=0.6, repeats=8, cut=250):
    """Fading, thinning repeats of a short sound, starting one period after it begins."""
    sos = butter(2, cut, "high", fs=SR, output="sos")
    tail = tail.copy()
    ramp = min(EDGE, tail.shape[1] // 4)
    tail[:, :ramp] *= np.linspace(0, 1, ramp)
    tail[:, -ramp:] *= np.linspace(1, 0, ramp)
    out = np.zeros((2, period * repeats + tail.shape[1]), np.float32)
    for n in range(repeats):
        tail = sosfilt(sos, tail).astype(np.float32) * feedback
        out[:, n * period:n * period + tail.shape[1]] += tail
    return out


def _add(out, x, at):
    lo = max(0, -at)
    hi = min(x.shape[1], out.shape[1] - at)
    if hi > lo:
        out[:, at + lo:at + hi] += x[:, lo:hi]


def _grids(a: Song, b: Song, p: Plan):
    """Matching beats of A and B, and where they land in the output (samples from region start)."""
    beats = p.b_bars * b.meter
    step = 1 if p.ratio >= 1 else 2
    pos = np.arange(0, beats + 1, step)
    src_b = b.beats[b.downbeats[p.b_start] + pos] * SR
    src_a = a.beats[a.downbeats[p.a_start] + (pos * p.ratio).astype(int)] * SR
    if p.kind == ACAPELLA:
        return src_a, src_b, src_b - src_b[0]
    # Glide from A's tempo to B's, so neither song jumps in speed.
    slow_a, slow_b = (src_a[-1] - src_a[0]) / len(pos[1:]), (src_b[-1] - src_b[0]) / len(pos[1:])
    share = (np.arange(len(pos) - 1) + 0.5) / (len(pos) - 1)
    return src_a, src_b, np.concatenate([[0], np.cumsum(slow_a + (slow_b - slow_a) * share)])


def _automation(p: Plan, a: Song, b: Song):
    """Per-stem gain points, in output bars, for A and B."""
    n, half = p.b_bars, p.b_bars / 2
    on, off = [(0, 1), (n, 1)], [(0, 0), (n, 0)]
    if p.kind == ACAPELLA:
        gain_a = dict(vocals=[(0, 1.1), (n - 0.5, 1.1), (n, 0)], drums=off, bass=off, other=off)
        # B's own singer stays out until A has finished, apart from the pickup into the next bar.
        gain_b = dict(drums=on, bass=on, other=[(0, 0.75), (half, 0.9), (n, 1)],
                      vocals=[(0, 0), (n - 0.5, 0), (n - 0.25, 1), (n, 1)])
        return gain_a, gain_b
    swap = 0.05
    if p.kind == BLEND:
        gain_a = dict(vocals=[(0, 1), (half - 0.5, 1), (half, 0), (n, 0)],
                      bass=[(0, 1), (half - swap, 1), (half, 0), (n, 0)],
                      drums=[(0, 1), (half, 0.8), (n, 0)],
                      other=[(0, 1), (half, 0.7), (n, 0)])
        gain_b = dict(vocals=[(0, 0), (half - swap, 0), (half, 1), (n, 1)],
                      bass=[(0, 0), (half - swap, 0), (half, 1), (n, 1)],
                      drums=[(0, 0), (half, 0.8), (n, 1)],
                      other=[(0, 0), (half, 0.7), (n, 1)])
        return gain_a, gain_b
    quarter = n / 4
    # Melodies never overlap: A's fades before B's starts, with drums and one bass line between.
    gain_a = dict(vocals=[(0, 1), (quarter, 0), (n, 0)],
                  other=[(0, 1), (half, 0), (n, 0)],
                  bass=[(0, 1), (half - swap, 1), (half, 0), (n, 0)],
                  drums=[(0, 1), (3 * quarter, 0.9), (n, 0)])
    gain_b = dict(drums=[(0, 0), (quarter, 0.8), (half, 1), (n, 1)],
                  bass=[(0, 0), (half - swap, 0), (half, 1), (n, 1)],
                  other=[(0, 0), (half - swap, 0), (half, 1), (n, 1)],
                  vocals=[(0, 0), (half - swap, 0), (half, 1), (n, 1)])
    return gain_a, gain_b


def render(a: Song, b: Song, p: Plan) -> Mix:
    # Bring the louder song down to the quieter one. Never boosts, so never distorts.
    target = min(a.lufs, b.lufs)
    gain_a, gain_b = 10 ** ((target - a.lufs) / 20), 10 ** ((target - b.lufs) / 20)
    cut_a = int(round(a.bar_time(p.a_start) * SR))
    cut_b = int(round(b.bar_time(p.b_start + p.b_bars) * SR))
    fade = np.linspace(1, 0, EDGE, dtype=np.float32)

    if p.kind == ECHO:
        beat = int(np.median(np.diff(a.beats[-33:] if p.a_start == a.bars else
                                     a.beats[a.downbeats[p.a_start - 1]:a.downbeats[p.a_start] + 1])) * SR)
        ends = p.a_start == a.bars          # A plays to its natural end
        stop = a.mix.shape[1] if ends else cut_a
        head = a.mix[:, :stop] * gain_a
        gap = beat if ends else beat * a.meter
        join = stop + gap
        pre = cut_b if p.b_start == 0 else EDGE     # keep whatever B plays before its first bar
        pre = min(pre, cut_b)
        out = np.zeros((2, join + b.mix.shape[1] - cut_b), np.float32)
        head[:, -EDGE:] *= fade
        _add(out, head, 0)
        if not ends:
            _add(out, _echo(a.mix[:, stop - beat:stop] * gain_a, beat), stop)
        tail = b.mix[:, cut_b - pre:] * gain_b
        n = min(EDGE, tail.shape[1])
        tail[:, :n] *= fade[::-1][:n]
        _add(out, tail, join - pre)
        layers, end = {}, join
    else:
        src_a, src_b, dst = _grids(a, b, p)
        dst = np.round(dst)
        size = int(dst[-1])
        auto_a, auto_b = _automation(p, a, b)
        out = np.zeros((2, cut_a + size + b.mix.shape[1] - cut_b), np.float32)
        layers = {"a": np.zeros((2, size + EDGE), np.float32), "b": np.zeros((2, size + EDGE), np.float32)}
        for key, song, src, auto, gain in (("a", a, src_a, auto_a, gain_a), ("b", b, src_b, auto_b, gain_b)):
            for stem in STEMS:
                if max(g for _, g in auto[stem]) == 0:
                    continue
                y = warp(song.stems[stem], src, dst, p.semitones if key == "a" else 0)
                layers[key] += y * _curve(auto[stem], y.shape[1], p.b_bars) * gain
        head = a.mix[:, :cut_a] * gain_a
        head[:, -EDGE:] *= fade
        tail = b.mix[:, cut_b - EDGE:] * gain_b
        tail[:, :EDGE] *= fade[::-1]
        _add(out, head, 0)
        _add(out, layers["a"], cut_a - EDGE)
        _add(out, layers["b"], cut_a - EDGE)
        _add(out, tail, cut_a + size - EDGE)
        if p.kind == ACAPELLA:
            # Let A's band ring out under the new beat instead of vanishing, and A's voice trail off.
            beat = int(np.median(np.diff(src_b)) / (1 if p.ratio >= 1 else 2))
            band = (a.mix - a.stems["vocals"])[:, max(0, cut_a - beat):cut_a] * gain_a
            _add(out, _echo(band, beat, 0.45, 4, 400), cut_a)
            at = size + EDGE - 2 * beat         # just before the vocal fade
            _add(out, _echo(layers["a"][:, at - beat:at], beat, 0.4, 4, 300), cut_a - EDGE + at)
        end = cut_a + size
    peak = float(np.abs(out).max())
    if peak > CEILING:
        out *= CEILING / peak
    start = cut_a if p.kind != ECHO else join - gap
    return Mix(out, start / SR, end / SR, layers)
