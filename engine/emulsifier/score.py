"""Hears music without a steady beat: its notes, phrases, held chords, swells and silences.

Used for film scores, solo piano and other music where bars and drums mean nothing. All times are seconds.
"""

from dataclasses import dataclass, field

import numpy as np

from .analysis import STEMS, Song
from .audio import SR

BASS_STEP = 0.25           # seconds between measurements of the bass
HOP = 441                   # 10 ms between measurements
PITCHES = np.arange(36, 97)


def power(x):
    return float((x.astype(np.float64) ** 2).mean()) if x.size else 0.0


def has_steady_drums(song: Song) -> bool:
    """Drums that are heard on most beats, not a drum roll here and there."""
    grid = np.append(song.beats, song.duration)
    at = (grid * SR).astype(int)
    drums, whole = (np.array([power(x[:, i:j]) for i, j in zip(at, at[1:])]) for x in (song.stems["drums"], song.mix))
    loud = whole > whole.mean() / 30
    return bool((drums[loud] > whole[loud] * 10 ** -1.3).mean() > 0.5)


def has_singer(song: Song) -> bool:
    parts = {k: power(song.stems[k]) for k in STEMS}
    return parts["vocals"] > 0.05 * sum(parts.values())


def is_cinematic(song: Song) -> bool:
    return song.beatless or not (has_steady_drums(song) or has_singer(song))


@dataclass
class Ending:
    """A place where a phrase comes to rest."""
    chord: float            # the last note or chord starts
    cut: float              # the next note would start here, or the sound is gone
    held: float             # the last harmony has been standing since this time
    loud: float             # dB against the song's average
    figure: bool = False    # a small repeating figure, heard once and stopped on its home note
    pulse: float = 0.0      # length of one round of the figure


@dataclass
class Entry:
    """A place where a phrase begins."""
    time: float
    jump: float             # dB louder than the second before
    loud: float             # dB against the song's average, over its first seconds
    flows: bool             # keeps going, without a pause in its first 12 seconds
    grows: float            # dB by which the music rises later


@dataclass
class Hit:
    """A great stroke after which the music falls away."""
    time: float
    fall: float             # dB
    loud: float             # dB against the song's average


@dataclass
class Build:
    """A build-up: one low note stands for some seconds, then moves as something big lands."""
    time: float
    lands: float
    rise: float             # dB by which the landing is louder
    new: float              # 0..2, how much the bass changes as it begins
    loud: float


@dataclass
class Score:
    song: Song
    level: np.ndarray = None            # dB against the song's average, every 10 ms
    notes: np.ndarray = None            # (time, strength) of every note start
    chroma: np.ndarray = None           # 12 pitch classes, every 10 ms, summed up over time
    endings: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    gaps: list = field(default_factory=list)        # (fades from, next note): near silence in the recording
    pauses: list = field(default_factory=list)      # the same, but also short or shallow ones
    swells: list = field(default_factory=list)      # (start, end) of the big moments
    hits: list = field(default_factory=list)
    builds: list = field(default_factory=list)
    low: np.ndarray = None              # 12 pitch classes of the bass, every BASS_STEP
    over: float = 0.0                   # the last sound has died away

    def at(self, t):
        return int(np.clip(round(t * SR / HOP), 0, len(self.level) - 1))

    def loudness(self, t0, t1):
        x = self.level[self.at(t0):max(self.at(t0) + 1, self.at(t1))]
        return float(10 * np.log10((10 ** (x / 10)).mean()))

    def harmony(self, t0, t1):
        c = np.sqrt(np.maximum(0, self.chroma[:, self.at(t1)] - self.chroma[:, self.at(t0)]))
        return c / (np.linalg.norm(c) + 1e-12)


    def bass(self, t0, t1):
        i = int(np.clip(round(t0 / BASS_STEP), 0, len(self.low) - 1))
        v = self.low[i:max(i + 1, int(round(t1 / BASS_STEP)))].mean(0)
        return v / (np.linalg.norm(v) + 1e-9)


def listen(song: Song) -> Score:
    """Listening takes a few seconds, so it is done once per song."""
    if "_score" not in song.__dict__:
        song._score = _listen(song)
    return song._score


def _listen(song: Song) -> Score:
    s = Score(song)
    x = song.mix.mean(0)
    size = 4096
    frames = max(1, (len(x) - size) // HOP)
    window = np.hanning(size).astype(np.float32)
    hz = np.fft.rfftfreq(size, 1 / SR)
    nearest = np.round(69 + 12 * np.log2(np.maximum(hz, 1) / 440)).astype(int)
    bank = np.stack([(nearest == p) for p in PITCHES]).astype(np.float32)
    used = np.flatnonzero(bank.sum(0))
    bank = bank[:, used]
    notes = np.zeros((len(PITCHES), frames), np.float32)
    lines = np.lib.stride_tricks.sliding_window_view(x, size)[::HOP][:frames]
    for i in range(0, frames, 2000):
        f = np.abs(np.fft.rfft(lines[i:i + 2000] * window, axis=1)).astype(np.float32)[:, used]
        notes[:, i:i + 2000] = (f ** 2 @ bank.T).T

    # Loudness in 60 ms steps, centred, so a note's attack is not smeared over the silence before it.
    total = np.concatenate([[0.0], np.cumsum((song.mix.astype(np.float64) ** 2).mean(0))])
    mid = np.arange(song.mix.shape[1] // HOP) * HOP
    lo, hi = np.maximum(0, mid - 1323), np.minimum(len(total) - 1, mid + 1323)
    level = (total[hi] - total[lo]) / (hi - lo)
    s.level = 10 * np.log10(level / (total[-1] / (len(total) - 1)) + 1e-9)

    pitch_class = np.stack([notes[PITCHES % 12 == c].sum(0) for c in range(12)])
    pad = np.zeros((12, len(s.level) + 1))
    shift = size // 2 // HOP                            # a frame describes the sound at its middle
    k = min(frames, pad.shape[1] - shift - 1)
    pad[:, shift + 1:shift + 1 + k] = pitch_class[:, :k]
    s.chroma = np.cumsum(pad, 1)

    # A note starts where pitches suddenly grow.
    db = 10 * np.log10(notes + 1e-6)
    db = np.maximum(db, db.max() - 55)
    rise = np.maximum(0, db[:, 5:] - db[:, :-5]).sum(0)
    usual = np.percentile(rise, 90)
    peaks = [i for i in range(len(rise)) if rise[i] > 0.35 * usual and rise[i] == rise[max(0, i - 8):i + 9].max()]
    # The window sees a note half its length early; the rise is steepest when the note reaches its middle.
    s.notes = np.array([((i + 2.5) * HOP / SR + size / 2 / SR, rise[i] / usual) for i in peaks]).reshape(-1, 2)

    if s.level[:20].max() > -25 and not (len(s.notes) and s.notes[0, 0] < .15):     # the song starts at once
        s.notes = np.vstack([[0.0, 1.0], s.notes])

    _find_gaps(s)
    _find_swells(s)
    _find_entries(s)
    _find_endings(s)
    _find_bass(s)
    _find_hits(s)
    _find_builds(s)
    s.over = song.duration
    if s.gaps and song.duration - s.gaps[-1][1] < 3:        # only noise follows
        s.over = min(song.duration, s.gaps[-1][0] + 1)
    return s


def _find_bass(s: Score):
    x = s.song.mix.mean(0)
    size, length = int(.6 * SR), 32768
    hz = np.fft.rfftfreq(length, 1 / SR)
    pitch = 69 + 12 * np.log2(np.maximum(hz, 1) / 440) - s.song.tuning
    low = np.arange(36, 60)
    bank = np.stack([np.abs(pitch - p) < .4 for p in low]).astype(np.float32)
    used = np.flatnonzero(bank.sum(0))
    bank = bank[:, used]
    window = np.hanning(size)
    rows = []
    for t in np.arange(0, s.song.duration - .6, BASS_STEP):
        i = int(t * SR)
        p = bank @ (np.abs(np.fft.rfft(x[i:i + size] * window, length)[used]) ** 2)
        v = np.sqrt(p[:12] + p[12:])
        rows.append(v / (np.linalg.norm(v) + 1e-9))
    s.low = np.array(rows)


def _find_hits(s: Score):
    end = s.song.duration
    for t, strength in s.notes:
        if strength < 1 or t < 40 or t > end - .5:
            continue
        loud = s.loudness(t, t + .35)
        fall = loud - s.loudness(t + .6, min(t + 1.6, end - .02))
        if loud < 1 or fall < 7:
            continue
        hit = Hit(float(t), fall, loud)
        if s.hits and t - s.hits[-1].time < 1.5:
            if fall > s.hits[-1].fall:
                s.hits[-1] = hit
        else:
            s.hits.append(hit)


def _shape(v):
    """Without the floor that all bass notes share, so that two different notes do not look alike."""
    v = v - v.mean(-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _find_builds(s: Score):
    shapes = _shape(s.low)
    for t, strength in s.notes:
        if strength < 1.1 or not 1 < t < s.song.duration - 45:
            continue
        i = int(round((t + .05) / BASS_STEP))
        root = _shape(s.bass(t + .05, t + 1.3))
        # Drum rolls blur the bass for a moment, so it is followed over more than a second.
        moved = np.flatnonzero(np.convolve(shapes[i:i + 36] @ root, np.ones(5) / 5, "valid") < .5)
        new = 1 - float(_shape(s.bass(t - .9, t - .5)) @ root)
        if new < .5 or not len(moved) or not 1.75 <= moved[0] * BASS_STEP <= 7.5:
            continue
        stands = moved[0] * BASS_STEP
        landings = [(s.loudness(u, u + 4) - s.loudness(t, u - .1), u) for u, q in s.notes
                    if q > 1 and t + stands + .3 < u < t + stands + 3.1]
        if landings and max(landings)[0] > -1:
            rise, lands = max(landings)
            s.builds.append(Build(float(t), float(lands), rise, new, s.loudness(t, t + 3)))


def _find_gaps(s: Score):
    """Silences in the recording. They are fine in a concert, but in a mix they sound like it stopped."""
    step = SR // HOP
    v = s.level
    before = np.array([v[max(0, i - 6 * step):i + 1].max() for i in range(0, len(v), 5)]).repeat(5)[:len(v)]
    for quiet, shortest, out in ((v < np.minimum(-26, before - 24), 0.5, s.gaps), (v < before - 17, 0.6, s.pauses)):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], quiet.astype(int), [0]])))
        for i, j in zip(edge[::2], edge[1::2]):
            if (j - i) * HOP / SR < shortest:
                continue
            top = before[i]
            while i > 0 and v[i] < top - 11:            # back to where the last chord was still clearly heard
                i -= 1
            i, j = i * HOP / SR, j * HOP / SR
            if out and i <= out[-1][1] + 0.3:
                out[-1] = (out[-1][0], j)
            else:
                out.append((i, j))


def _find_swells(s: Score):
    step = SR // HOP
    p = 10 ** (s.level / 10)
    wide = 4 * step
    c = np.concatenate([[0], np.cumsum(p)])
    i = np.arange(len(p))
    lo, hi = np.maximum(0, i - wide // 2), np.minimum(len(p), i + wide // 2)
    smooth = 10 * np.log10((c[hi] - c[lo]) / (hi - lo) + 1e-9)
    edge = np.flatnonzero(np.diff(np.concatenate([[0], (smooth > np.percentile(smooth, 97) - 6).astype(int), [0]])))
    spans = []
    for i, j in zip(edge[::2], edge[1::2]):
        i, j = i * HOP / SR, j * HOP / SR
        if spans and i - spans[-1][1] < 3:
            spans[-1] = (spans[-1][0], j)
        else:
            spans.append((i, j))
    s.swells = [(i, j) for i, j in spans if j - i >= 6]


def _find_entries(s: Score):
    end = s.song.duration
    for t, strength in s.notes:
        if t > end - 15 or (s.entries and t - s.entries[-1].time < 0.8):
            continue
        before = s.level[s.at(t - 4):s.at(t - .05) + 1]
        rest = s.level[s.at(t - .25):s.at(t - .05) + 1].mean() if t > .3 else -60
        jump = s.loudness(t, t + 1) - s.loudness(max(0, t - 1), max(.02, t - .05))
        if not (t < 2 or before.max() - rest > 11 and s.level[s.at(t):s.at(t + .3)].max() - rest > 5 or jump > 7):
            continue
        flows = not any(t - .2 < a < t + 12 and b - a > .9 for a, b in s.pauses)
        later = max((s.loudness(u, u + 6) for u in np.arange(t + 8, min(t + 70, end - 6), 3)), default=-60)
        s.entries.append(Entry(float(t), jump, s.loudness(t, t + 5), flows, later - s.loudness(t, t + 6)))


def _find_endings(s: Score):
    t, strength = s.notes.T if len(s.notes) else (np.zeros(0), np.zeros(0))
    end = s.song.duration
    for i in range(1, len(t)):
        after = t[i + 1] if i + 1 < len(t) else end
        v = s.level[s.at(t[i]):s.at(after - .04) + 1]
        top = s.level[s.at(t[i] - 3):s.at(t[i] + .4)].max()
        if top < -22 or after - t[i] < .35 or t[i] < 10:
            continue
        gone = np.flatnonzero(v < top - 24)             # the sound dies before the next note
        cut = t[i] + gone[0] * HOP / SR if len(gone) else after
        fell = v.max() - v[:max(1, int((cut - t[i]) * SR / HOP))][-5:].mean() if len(v) else 0
        if fell < 7 and after - t[i] < 1.6:
            continue
        held = t[i]
        while held > .5 and s.harmony(held - .5, held) @ s.harmony(held, min(cut, held + 3)) > .84:
            held -= .5
        s.endings.append(Ending(float(t[i]), float(cut), float(held), s.loudness(t[i] - 3, t[i] + .5)))
    # A swell that leaves a small repeating figure behind: one round of it, ending on its first note.
    for a, b in s.gaps + s.pauses:
        k = int(np.searchsorted(t, b - .3))
        if len(t) - k < 13:
            continue
        k = k + np.flatnonzero(strength[k:k + 20] > .4 * np.median(strength[k:k + 20]))[:13]    # not the faint ones
        seg = t[k]
        if len(seg) < 13:
            continue
        step = np.diff(seg)
        pulse = float(np.median(step))
        if not .15 < pulse < .6 or np.abs(step - pulse).max() > .2 * pulse:
            continue
        sound = np.stack([s.harmony(u, u + pulse) for u in seg[:12]])
        like = {n: float(np.mean([sound[q] @ sound[q + n] for q in range(12 - n)])) for n in (2, 3, 4)}
        attack = strength[k[:12]] - strength[k[:12]].mean()
        accent = {n: float(np.mean([attack[q] * attack[q + n] for q in range(12 - n)])) for n in (2, 3, 4)}
        n = max(like, key=lambda q: 10 * like[q] + accent[q] / (attack.var() + 1e-9))
        # Small means short rounds, much softer than the swell. Anything else is the music itself.
        soft = s.loudness(max(0, a - 4), a) - s.loudness(seg[0], seg[12])
        if like[n] < .8 or n * pulse > 1.5 or soft < 6 or any(e.figure and 0 <= seg[0] - e.chord < 15 for e in s.endings):
            continue
        s.endings.append(Ending(float(seg[n]), float(seg[n + 1]), float(seg[n]), s.loudness(seg[0], seg[n]), True, n * pulse))
    s.endings.sort(key=lambda e: e.chord)
