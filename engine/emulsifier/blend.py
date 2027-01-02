"""Finds melodic blends: where one song's music can rise through a pause in the other's singing.

Everything is decided from the audio. The rules copy how the first approved blends were picked:
1. Song A's singer finishes a line and then pauses for a bar or more.
2. Song B has a moment worth arriving at: its band landing, or its singer coming in.
3. B's singer can enter soon after A's has stopped, without either being cut off.
4. The music never gets thin in between, and a beat from either song carries the landing.
"""

import numpy as np

from .analysis import STEMS, Song
from .audio import SR
from .planner import (BLEND, MAX_DETUNE, MAX_STRETCH, MAX_TOTAL, Plan, _full_peak, _inside_peak, _keys_agree,
                      _length_score, tempo_match)
from .render import _automation, _pauses, blend_voices

BIAS = 0.35
LENGTH = (50, 85, 112)      # seconds of each song. Voice-led songs take longer to reach their peak.
THINNEST = 4.5              # dB the music may fall during a blend. Approved blends fell 2 to 3.
SILENCE = (1.0, 2.5)        # bars of music between the two singers. Approved blends all leave at least one.


class Voice:
    """Where a song is sung, in bars."""

    def __init__(self, song: Song):
        self.pauses = _pauses(song, 0, song.bars)
        gaps = [(0.0, 0.0)] + self.pauses + [(float(song.bars), float(song.bars))]
        self.lines = [(u, v) for (_, u), (v, _) in zip(gaps, gaps[1:]) if v - u > 0.15]

    def mid_line(self, bar: float) -> bool:
        return any(u + 0.08 < bar < v - 0.08 for u, v in self.lines)

    def next_line(self, bar: float):
        return min((u for u, _ in self.lines if u >= bar - 0.08), default=None)

    def rest_at(self, bar: float) -> float:
        """Length of the pause around this bar, 0 if someone is singing."""
        return max((v - u for u, v in self.pauses if u - 0.08 <= bar <= v + 0.08), default=0.0)


def _half_bars(song: Song) -> dict:
    """Power of each stem per half bar, at a common loudness."""
    grid = song.beats[song.downbeats]
    times = np.interp(np.arange(2 * song.bars + 1) / 2, np.arange(len(grid)), grid)
    at = np.clip((times * SR).astype(int), 0, song.mix.shape[1])
    scale = 10 ** (-song.lufs / 10)
    out = {}
    for stem in STEMS:
        total = np.concatenate([[0.0], np.cumsum((song.stems[stem].astype(np.float64) ** 2).mean(0))])
        out[stem] = scale * (total[at[1:]] - total[at[:-1]]) / np.maximum(1, np.diff(at))
    return out


def _starts(a: Song, voice: Voice, leave: int, top) -> tuple:
    """(score, bar): open with a little music before a line, not mid-line, and hear a full peak."""
    options = []
    for k in range(leave):
        if top is not None and (k > 0 if top else a.bar_time(k) < a.duration / 8):
            continue
        length = _length_score(a.bar_time(leave) - (a.bar_time(k) if k else 0.0), LENGTH)
        peak = _full_peak(a, k, leave)
        line = voice.next_line(k)
        if length is None or peak is None or line is None or (k and voice.mid_line(k)):
            continue
        wait = line - k
        # Up to two bars of music and then the singer is the best way in.
        run_up = 0.35 if wait <= 2.5 else 0.35 - 0.15 * (wait - 2.5)
        fresh = 0.2 if k == 0 else 0.15 * a.novelty[k] + 0.15 * min(1, voice.rest_at(k)) + 0.1 * a.arrival[k]
        options.append((length + 0.3 * peak + max(-0.3, run_up) + fresh, k))
    return max(options) if options else None


def _ends(b: Song, voice: Voice, land: int) -> tuple:
    """(score, bar): stop where the singer rests, after a full peak."""
    options = []
    for e in range(land + 1, b.bars + 1):
        length = _length_score(b.bar_time(e) - b.bar_time(land), LENGTH)
        peak = _full_peak(b, land, e)
        if length is None or peak is None:
            continue
        close = 0.3 if e == b.bars else 0.2 * min(1, voice.rest_at(e)) + 0.15 * b.novelty[e] - 0.3 * voice.mid_line(e)
        # Stopping just before the song's big moment is an anticlimax.
        tease = b.arrival[e:e + 3].max() if e < b.bars else 0.0
        options.append((length + 0.3 * peak + close - 0.3 * _inside_peak(b, e) - 0.5 * (tease > 0.3), e))
    return max(options) if options else None


def _landings(b: Song, voice: Voice) -> dict:
    """{bar: value}: the band landing, or a singer coming in after a rest."""
    out = {}
    for j in range(1, b.bars - 8):
        value = 0.6 * b.arrival[j] if b.arrival[j] > 0.15 else 0.0
        line = voice.next_line(j)
        if line is not None and line - j <= 1:
            before = max((v - u for u, v in voice.pauses if abs(v - line) < 0.1), default=0.0)
            if before >= 1.5:       # a real entrance, not a breath between lines
                value += 0.25
        if value:
            out[j] = value + 0.1 * any(abs(j - first) <= 1 for first, _, _ in b.peaks) \
                - 0.15 * b.bar_time(j) / b.duration
    return out


def _body(pa: dict, pb: dict, p: Plan, stop: float, enter: float) -> tuple:
    """What the blend will sound like, predicted without rendering it:
    (dB that its quietest bar falls below the two songs, share of the landing that has a beat under it).
    """
    gain_a, gain_b = _automation(p, stop, enter)
    n = 2 * (p.lead + p.tail)
    t = (np.arange(n) + 0.5) / 2
    power, beat = np.zeros(n), np.zeros(n, bool)
    for song, gains, first in ((pa, gain_a, p.a_exit), (pb, gain_b, p.b_land - p.lead)):
        idx = 2 * first + np.arange(n)
        ok = (idx >= 0) & (idx < len(song["drums"]))
        for stem in STEMS:
            part = np.zeros(n)
            part[ok] = song[stem][idx[ok]] * np.interp(t[ok], *zip(*gains[stem])) ** 2
            power += part
            if stem == "drums":
                beat |= part > 0.06 * np.percentile(song["drums"], 85)
    whole = lambda s, lo, hi: np.mean(sum(s[k][2 * max(0, lo):2 * hi] for k in STEMS))
    around = (whole(pa, p.a_in, p.a_exit) * whole(pb, p.b_land, p.b_out)) ** 0.5
    bars = (power[:-1] + power[1:]) / 2
    after = beat[2 * p.lead:]           # a drum hit in either half keeps the bar moving
    carried = (after[::2] | after[1::2]).mean()
    return float(max(0.0, 10 * np.log10(around / (bars.min() + 1e-12)))), float(carried)


def blends(a: Song, b: Song, top=None) -> list:
    """Melodic blends, best first. `top` as in planner.candidates. Empty if the pair does not suit it."""
    if a.meter != b.meter or abs(a.tuning - b.tuning) > MAX_DETUNE:
        return []
    bar_a, bar_b = (float(np.median(np.diff(s.beats))) * s.meter for s in (a, b))
    ratio, stretch = tempo_match(bar_a, bar_b)
    if ratio != 1 or abs(stretch) > MAX_STRETCH:
        return []
    va, vb, pa, pb = Voice(a), Voice(b), _half_bars(a), _half_bars(b)
    landings = _landings(b, vb)
    ends = {j: e for j in landings if (e := _ends(b, vb, j))}
    drums_b = pb["drums"]
    own_beat = {j: drums_b[2 * j:2 * j + 4].mean() > 0.3 * np.percentile(drums_b, 80) for j in ends}
    leads = sorted({max(2, round(s / bar_b)) for s in (8, 10.7)})
    found, starts, heard = [], {}, {}

    def pauses(song, first, last):
        key = (song is a, first, last)
        if key not in heard:
            heard[key] = _pauses(song, first, last)
        return heard[key]

    for rest, until in va.pauses:
        if until - rest < 1 or (until - rest) * bar_a < 2.4 or not any(abs(v - rest) < 0.05 for _, v in va.lines):
            continue
        for meet in range(int(np.ceil(rest - 0.15)), int(np.floor(until + 0.5)) + 1):
            for lead in leads:
                i = meet - lead
                if i < 1 or not a.regular[max(0, i):meet].all():
                    continue
                if i not in starts:
                    starts[i] = _starts(a, va, i, top)
                if starts[i] is None:
                    continue
                for j, end in ends.items():
                    tail = max(2, round((5.3 if own_beat[j] else 9) / bar_b))
                    if meet + tail > a.bars or j + tail >= end[1] or not b.regular[max(0, j - lead):j + tail].all():
                        continue
                    begin = a.bar_time(starts[i][1]) if starts[i][1] else 0.0
                    total = a.bar_time(meet) - begin + b.bar_time(end[1]) - b.bar_time(j)
                    if total > MAX_TOTAL - 1:
                        continue
                    p = Plan(BLEND, starts[i][1], i, lead, tail, j, end[1], ratio, stretch,
                             not _keys_agree(a, i, b, j), True)
                    try:
                        stop, enter = blend_voices(a, b, p, pauses)
                    except ValueError:
                        continue
                    # The first line B's singer actually sings, seen from the blend's first bar.
                    line = vb.next_line(j - lead + enter)
                    quiet = (line - (j - lead) if line is not None else 99) - stop
                    if quiet > 6:
                        continue
                    awkward = max(0, SILENCE[0] - quiet) + 0.25 * max(0, quiet - SILENCE[1])
                    # B's singing that has to be muted because A is still on.
                    muted = sum(max(0, min(v, j - lead + enter) - max(u, j - 0.5)) for u, v in vb.lines)
                    thin, carried = _body(pa, pb, p, stop, enter)
                    if thin > THINNEST:
                        continue
                    p.score = float(BIAS + starts[i][0] + end[0] + landings[j] - awkward - 0.15 * muted
                                    - 0.1 * max(0, thin - 3) + 0.4 * (carried - 1)
                                    - 0.01 * max(0, total - 195) - 2 * abs(stretch) - 0.1 * p.notes_clash
                                    + 0.15 * any(abs(rest - last) <= 2 for _, last, _ in a.peaks))
                    found.append(p)
    return sorted(found, key=lambda p: -p.score)
