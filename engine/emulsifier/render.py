"""Turns a Plan into audio."""

from dataclasses import dataclass

import numpy as np
from python_stretch.Signalsmith import Stretch
from scipy.signal import butter, sosfilt

from .analysis import STEMS, Song
from .audio import SR, loudness
from .planner import ECHO, HANDOVER, SLIDE, Plan

EDGE = int(0.012 * SR)      # crossfade that ends exactly on each join
CEILING = 10 ** (-1 / 20)
CARRY = 1.4                 # A's drums rise 3 dB while they carry the mix alone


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


def warp(x, src, dst):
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
        if abs(speed - 1) < 1e-4:
            s0 = int(round(src[i]))
            piece = _take(x, s0 - EDGE, s0 - EDGE + want)
        else:
            margin = SR // 5
            s0 = int(round(src[i] - margin * speed))
            tool = Stretch(1)
            tool.preset(2, SR)
            tool.setTimeFactor(speed)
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


def respace(drums, src, dst):
    """Like warp, but moves each drum hit to its new time without stretching it.

    Large tempo changes smear stretched drums. Samplers cut at the hits instead.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    hop, pre = 64, int(0.004 * SR)
    lo, hi, origin = int(src[0]) - SR // 20, int(src[-1]), int(round(dst[0])) - EDGE
    mono = _take(drums, lo, hi).mean(0)
    env = np.sqrt((mono[:len(mono) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    rise = np.maximum(0, env[3:] - env[:-3])
    floor = 0.2 * np.percentile(rise, 99.8)
    cuts = [lo + (i + 2) * hop for i in range(len(rise))
            if rise[i] > floor and rise[i] == rise[max(0, i - 40):i + 41].max()]
    cuts = np.array([c for c in cuts if src[0] - 0.02 * SR <= c < hi - 2 * EDGE] + [hi])
    cuts = cuts[np.diff(cuts, prepend=-SR) > 2 * EDGE]       # one cut per hit
    out = np.zeros((2, int(round(dst[-1])) - origin), np.float32)
    first = int(cuts[0] - src[0])
    if first > pre:         # whatever rings on before the first hit
        _add(out, _take(drums, int(src[0]) - EDGE, cuts[0] - pre) *
             np.interp(np.arange(EDGE + first - pre), [0, EDGE, EDGE + first - 2 * pre, EDGE + first - pre],
                       [0, 1, 1, 0]).astype(np.float32), 0)
    times = np.interp(cuts, src, dst)
    times[0] += min(0, cuts[0] - src[0])
    for c, e, t, u in zip(cuts, cuts[1:], times, times[1:]):
        size = int(min(e - c, u - t + pre))
        piece = _take(drums, c - pre, c - pre + size)
        piece[:, :pre] *= np.linspace(0, 1, pre, dtype=np.float32)
        n = min(size // 3, int(0.03 * SR))
        piece[:, size - n:] *= np.linspace(1, 0, n, dtype=np.float32)
        _add(out, piece, int(round(t)) - pre - origin)
    return out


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
    step = 1 if p.ratio >= 1 else 2
    pos = np.arange(0, (p.lead + p.tail) * b.meter + 1, step)
    src_a = a.beats[a.downbeats[p.a_exit] + (pos * p.ratio).astype(int)] * SR
    idx = b.downbeats[p.b_land] - p.lead * b.meter + pos
    # B may land before it has `lead` bars behind it, so continue its beat backwards.
    first = b.beats[1] - b.beats[0]
    src_b = np.where(idx >= 0, b.beats[np.maximum(idx, 0)], b.beats[0] + idx * first) * SR
    # Glide from A's tempo to B's before B lands. From there on B plays at its own speed.
    n = p.lead * b.meter // step
    slow_a = (src_a[n] - src_a[0]) / n
    share = (np.arange(n) + 0.5) / n
    own = np.diff(src_b)
    lengths = np.concatenate([slow_a + (np.median(own[:n]) - slow_a) * share, own[n:]])
    return src_a, src_b, np.concatenate([[0], np.cumsum(lengths)])


def _frames(x, start, stop, step=0.02):
    """Level in dB for every 20 ms between two times in seconds."""
    n = max(1, int(round((stop - start) / step)))
    x = _take(x, int(start * SR), int(start * SR) + n * int(step * SR))
    return 10 * np.log10((x ** 2).mean(0).reshape(n, -1).mean(1) + 1e-10)


def vocal_stop(a: Song, b: Song, p: Plan) -> float:
    """Where A's singer should stop, in output bars: at the end of a line, never mid-word.

    If the singer pauses for a bar or more around the landing, that is the natural stop.
    Otherwise they finish their current line over B's beat, unless B's singer comes in first.
    """
    src_a, _, dst = _grids(a, b, p)
    bars_at = np.arange(len(dst)) * (p.lead + p.tail) / (len(dst) - 1)
    first, last = p.lead - 1, p.lead + 2.5
    d = b.downbeats[p.b_land]
    singing = np.flatnonzero(b.vocal_beat[d:d + int(2.5 * b.meter)])
    if len(singing):
        last = p.lead + singing[0] / b.meter
    t0, t1 = (np.interp(v, bars_at, src_a) / SR for v in (first, p.lead + p.tail))
    level = _frames(a.stems["vocals"], t0, t1)
    loud = np.percentile(_frames(a.stems["vocals"], a.bar_time(max(0, p.a_exit - 8)), t1), 90)
    quiet = np.concatenate([[False], level < loud - 16, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(int)))
    # A blip under 0.1 s inside a pause is separation noise, not singing.
    blip = np.flatnonzero(edges[2::2] - edges[1:-1:2] < 5)
    edges = np.delete(edges, np.concatenate([2 * blip + 1, 2 * blip + 2]))
    to_bar = lambda f: float(np.interp((t0 + f * 0.02) * SR, src_a, bars_at))
    gaps = [(to_bar(s), to_bar(e)) for s, e in zip(edges[::2], edges[1::2]) if e - s >= 9]
    gaps = [g for g in gaps if g[0] <= last]
    for start, end in gaps:
        if end - start >= 1:
            return max(start, first)
    after = [s for s, _ in gaps if s >= p.lead + 0.5]
    before = [s for s, _ in gaps if s < p.lead + 0.5]
    return after[0] if after else before[-1] if before else float(min(last, p.lead + 1))


def first_pause(a: Song, p: Plan) -> float:
    """For a tempo slide: when A's singer first finishes a line, in output bars, within two bars."""
    t = a.bar_time(p.a_exit)
    level = _frames(a.stems["vocals"], t, a.bar_time(p.a_exit + 2))
    loud = np.percentile(_frames(a.stems["vocals"], a.bar_time(max(0, p.a_exit - 8)), t), 90)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], level < loud - 16, [False]]).astype(int)))
    pauses = [s for s, e in zip(edges[::2], edges[1::2]) if e - s >= 9]
    return 2 * (pauses[0] + 1) / len(level) if pauses else 1.0


def pickup_time(b: Song, bar: int) -> float:
    """When the first note of a riff that leads into this bar begins, at most one bar early."""
    d = b.downbeats[bar]
    if d < b.meter:
        return b.bar_time(bar)
    notes = b.stems["bass"] + b.stems["other"]
    here = float(b.beats[d])
    riff = np.median(_frames(notes, here, float(b.beats[d + b.meter])))
    lead_in = _frames(notes, float(b.beats[d - b.meter]), here) > riff - 12
    # Walk back from the bar line through the riff, allowing tiny gaps between notes.
    first, silent = len(lead_in), 0
    for i in range(len(lead_in) - 1, -1, -1):
        silent = 0 if lead_in[i] else silent + 1
        if silent > 4:
            break
        if lead_in[i]:
            first = i
    if first <= 4:      # already playing a full bar earlier, so this is not a pickup
        return here
    if first == len(lead_in):
        return here
    return here - (len(lead_in) - first) * 0.02 - 0.03      # keep the attack of the first note


def last_line_end(a: Song, bar: int):
    """For an echo: when A's singer finished their last line, if a new one has just begun.

    Returns None when the singer is not mid-line at this bar, or has not paused in the bar before it.
    """
    t = a.bar_time(bar)
    start = float(a.beats[max(0, a.downbeats[bar] - a.meter)])
    level = _frames(a.stems["vocals"], start, t + 0.2)
    loud = np.percentile(_frames(a.stems["vocals"], a.bar_time(max(0, bar - 8)), t), 90)
    quiet = level < loud - 16
    here = int(round((t - start) / 0.02))
    if quiet[here - 5:here + 10].mean() > 0.5:
        return None
    edges = np.flatnonzero(np.diff(np.concatenate([[False], quiet[:here], [False]]).astype(int)))
    pauses = [s for s, e in zip(edges[::2], edges[1::2]) if e - s >= 9]
    return start + pauses[-1] * 0.02 if pauses else None


def _automation(p: Plan, stop: float = None):
    """Per-stem gain points in output bars. A never loses its whole band at once."""
    land, end = p.lead, p.lead + p.tail
    stop = land if stop is None else stop
    on = [(0, 1), (end, 1)]
    if p.kind == HANDOVER:
        mid = land + p.tail / 2
        gain_a = dict(vocals=[(0, 1), (stop, 1), (stop + 0.04, 0), (end, 0)],
                      other=[(0, 1), (land / 2, 0), (end, 0)],
                      bass=[(0, 1), (land, 0.8), (mid - 0.05, 0.8), (mid, 0), (end, 0)],
                      drums=[(0, 1), (land / 2, CARRY), (land, CARRY), (mid, 1), (end, 0)])
        rise = [(0, 0), (land / 2, 0), (land - 0.25, 0.8), (land, 1), (end, 1)] if p.intro else \
               [(0, 0), (land - 0.5, 0), (land - 0.45, 1), (end, 1)]
        sing = max(land, stop)
        gain_b = dict(other=rise, vocals=[(0, 0), (sing - 0.05, 0), (sing, 1), (end, 1)],
                      bass=[(0, 0), (mid - 0.05, 0), (mid, 1), (end, 1)],
                      drums=[(0, 0), (land - 0.02, 0), (land, 0.5), (mid, 1), (end, 1)])
        if p.notes_clash:       # hand the bass line over the moment B's notes arrive
            gain_a["bass"] = [(0, 1), (land - 0.05, 0.9), (land, 0), (end, 0)]
            gain_b["bass"] = [(0, 0), (land - 0.05, 0), (land, 1), (end, 1)]
        return gain_a, gain_b
    if p.kind == SLIDE:
        # Only A's beat changes speed. B waits, then starts whole on its first beat.
        gain_a = dict(vocals=[(0, 1), (stop, 1), (stop + 0.04, 0), (end, 0)], other=[(0, 1), (land / 2, 0.7), (land - 0.05, 0.7), (land, 0), (end, 0)],
                      bass=[(0, 1), (land - 0.1, 0.9), (land, 0), (end, 0)],
                      drums=[(0, 1), (land - 0.01, 1), (land, 0.5), (land + 0.25, 0), (end, 0)])
        whole = [(0, 0), (land - 0.02, 0), (land - 0.005, 1), (end, 1)]
        return gain_a, dict.fromkeys(STEMS, whole)
    # Drum bridge: A's drums carry everything until B lands, then leave gradually.
    quarter = land / 4
    bass_out = [(0, 1), (land / 2, 0), (end, 0)] if p.notes_clash and p.intro else \
               [(0, 1), (land - 0.55, 0.7), (land - 0.5, 0), (end, 0)]
    gain_a = dict(vocals=[(0, 1), (quarter, 0), (end, 0)], other=[(0, 1), (land / 2, 0), (end, 0)],
                  bass=bass_out, drums=[(0, 1), (land / 2, CARRY), (land, CARRY), (end, 0)])
    melody = [(0, 0), (land / 2, 0.7), (land, 1), (end, 1)] if p.intro else \
             [(0, 0), (land - 0.5, 0), (land - 0.45, 1), (end, 1)]    # just the pickup notes
    gain_b = dict(other=melody, vocals=melody, bass=[(0, 0), (land - 0.5, 0), (land - 0.45, 1), (end, 1)],
                  drums=[(0, 0), (quarter, 0.8), (land, 1), (end, 1)])
    return gain_a, gain_b


def _decibels(x):
    return 10 * np.log10(float((x ** 2).mean()) + 1e-10)


def _lift(a: Song, b: Song, p: Plan, gain_a, gain_b) -> float:
    """Extra gain for B so the energy does not drop when it takes over. At most 6 dB."""
    before = a.mix[:, int(a.bar_time(max(0, p.a_exit - 8)) * SR):int(a.bar_time(p.a_exit) * SR)]
    after = b.mix[:, int(b.bar_time(p.b_land) * SR):int(b.bar_time(min(b.bars, p.b_land + 8)) * SR)]
    gap = _decibels(before) + 20 * np.log10(gain_a) - _decibels(after) - 20 * np.log10(gain_b)
    return 10 ** (np.clip(gap - 1, 0, 6) / 20)


def render(a: Song, b: Song, p: Plan) -> Mix:
    begin = 0 if p.a_in == 0 else int(round(a.bar_time(p.a_in) * SR))
    leave = int(round(a.bar_time(p.a_exit) * SR))
    natural_end = p.b_out == b.bars
    finish = b.mix.shape[1] if natural_end else int(round(b.bar_time(p.b_out) * SR))
    land = int(round(b.bar_time(p.b_land) * SR))
    fade = np.linspace(1, 0, EDGE, dtype=np.float32)

    # Match the loudness of the two excerpts by turning the louder one down.
    lufs_a, lufs_b = loudness(a.mix[:, begin:leave]), loudness(b.mix[:, land:finish])
    target = min(lufs_a, lufs_b)
    gain_a, gain_b = 10 ** ((target - lufs_a) / 20), 10 ** ((target - lufs_b) / 20)
    lift = _lift(a, b, p, gain_a, gain_b)

    head = a.mix[:, begin:leave] * gain_a
    if p.kind == ECHO and (stop := last_line_end(a, p.a_exit)) is not None:
        # Leave out the start of a line that will never finish, so the echo does not repeat it.
        at = max(int(stop * SR) - begin, 0)
        voice = a.stems["vocals"][:, begin + at:leave] * gain_a
        n = min(EDGE, voice.shape[1])
        voice[:, :n] *= fade[::-1][:n]
        head[:, at:] -= voice
    ringing = head.copy()
    head[:, -EDGE:] *= fade
    if begin:
        head[:, :EDGE] *= fade[::-1]
    size_a = head.shape[1]

    if p.kind == ECHO:
        d = a.downbeats[p.a_exit]
        beat = int(np.median(np.diff(a.beats[max(0, d - a.meter):d + 1])) * SR)
        resume, join = land, size_a + beat * a.meter
        pre = min(land, EDGE)
        layers, start = {}, size_a
    else:
        src_a, src_b, dst = _grids(a, b, p)
        dst = np.round(dst)
        size = int(dst[-1])
        resume, join, start = int(round(b.bar_time(p.b_land + p.tail) * SR)), size_a + size, size_a
        pre = EDGE
        stop = vocal_stop(a, b, p) if p.kind == HANDOVER else first_pause(a, p) if p.kind == SLIDE else None
        auto_a, auto_b = _automation(p, stop)
        layers = {k: np.zeros((2, size + EDGE), np.float32) for k in "ab"}
        for key, song, src, auto, gain in (("a", a, src_a, auto_a, gain_a),
                                           ("b", b, src_b, auto_b, gain_b * lift)):
            bars = np.interp(np.arange(size), dst, np.arange(len(dst)) * (p.lead + p.tail) / (len(dst) - 1))
            for stem in STEMS:
                fit = respace if p.kind == SLIDE and key == "a" and stem == "drums" else warp
                y = fit(song.stems[stem], src, dst)
                curve = np.interp(bars, *zip(*auto[stem]))
                layers[key] += y * np.concatenate([np.full(EDGE, curve[0]), curve]).astype(np.float32) * gain

    # B's lift lasts 8 bars after the transition, then eases away over 16 more.
    tail = b.mix[:, resume - pre:finish] * gain_b
    bar = np.diff(b.beats).mean() * b.meter * SR
    ride = np.interp(np.arange(tail.shape[1]), [8 * bar, 24 * bar], [lift, 1])
    tail *= ride.astype(np.float32)
    n = min(EDGE, tail.shape[1])
    tail[:, :n] *= fade[::-1][:n]
    if not natural_end:
        n = min(int(4 * bar), tail.shape[1] // 2)
        tail[:, -n:] *= (np.cos(np.linspace(0, np.pi, n)) / 2 + 0.5).astype(np.float32)

    out = np.zeros((2, join + finish - resume), np.float32)
    _add(out, head, 0)
    _add(out, tail, join - pre)
    if p.kind == ECHO:
        _add(out, _echo(ringing[:, -beat:], beat), size_a)
        # The riff's first notes come in alone. A drum hit there would sound like a hard cut.
        lead_in = land - int(pickup_time(b, p.b_land) * SR)
        if lead_in > EDGE:
            notes = _take(b.stems["bass"] + b.stems["other"], land - lead_in - EDGE, land) * gain_b * lift
            notes[:, :EDGE] *= fade[::-1]
            notes[:, -EDGE:] *= fade
            _add(out, notes, join - lead_in - EDGE)
    else:
        _add(out, layers["a"], size_a - EDGE)
        _add(out, layers["b"], size_a - EDGE)
    peak = float(np.abs(out).max())
    if peak > CEILING:
        out *= CEILING / peak
    return Mix(out, start / SR, join / SR, layers)
