"""Chooses where song A leaves, where song B enters, and which transition joins them."""

from dataclasses import dataclass

import numpy as np

from .analysis import Song, key_scores

ACAPELLA, BLEND, BRIDGE, ECHO = "acapella blend", "beatmatched blend", "drum bridge", "echo out"

# Listening-tuned values. See docs/PLAN.md, "Starting rules".
FULL_STRETCH = 0.08     # whole song may be stretched this far
VOCAL_STRETCH = 0.15    # isolated vocals may be stretched this far
KEY_OK = 0.45           # key similarity (-1..1) needed before melodies may overlap
MAX_SHIFT = 2.0         # semitones, vocals only
MAX_DETUNE = 0.25       # semitones apart before two bands sound sour together
BIAS = {ACAPELLA: -0.1, BLEND: 0.15, BRIDGE: 0.0, ECHO: -0.45}


@dataclass
class Plan:
    kind: str
    a_start: int          # bar of A where the transition starts (for echo out: where A stops)
    a_bars: int
    b_start: int          # bar of B where the transition starts
    b_bars: int
    ratio: float          # bars of A per bar of B: 0.5, 1 or 2
    stretch: float        # speed change applied to A to match B; 0.05 = 5% faster
    semitones: float      # includes the fine tuning difference between the recordings
    key_match: float
    score: float


def tempo_match(bar_a: float, bar_b: float):
    """Best of half, normal and double time. Returns (A bars per B bar, speed change - 1)."""
    ratio = min((1.0, 0.5, 2.0), key=lambda k: abs(np.log(k * bar_a / bar_b)))
    return ratio, ratio * bar_a / bar_b - 1


def _windows(v: np.ndarray, n: int) -> np.ndarray:
    """Mean of v over n bars, for every start bar."""
    total = np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, 0, dtype=float)])
    return (total[n:] - total[:-n]) / n


def _key_table(a_chroma, b_chroma, shifts, detune=0.0):
    """Best key similarity and whole-semitone shift for every pair of windows."""
    ka, kb = key_scores(a_chroma), key_scores(b_chroma)
    norm = lambda k: k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-9)
    kb = norm(kb)
    best, chosen = None, None
    for s in shifts:
        moved = np.concatenate([np.roll(ka[:, :12], s, 1), np.roll(ka[:, 12:], s, 1)], 1)
        sim = norm(moved) @ kb.T - 0.06 * abs(s + detune)
        if best is None:
            best, chosen = sim, np.zeros(sim.shape, int)
        else:
            better = sim > best
            best, chosen = np.where(better, sim, best), np.where(better, s, chosen)
    return best, chosen


def candidates(a: Song, b: Song) -> list:
    found = []
    times_a, times_b = a.beats[a.downbeats], b.beats[b.downbeats]
    detune = b.tuning - a.tuning
    shifts = [s for s in range(-3, 4) if abs(s + detune) <= MAX_SHIFT]
    exit_from = a.peak[1]           # A must have finished its peak
    enter_by = b.peak[0]            # B must be fully in before its peak

    def place(end_a, start_b):
        """Reward hearing most of A and not skipping much of B."""
        return 0.6 * times_a[end_a] / times_a[-1] - 0.8 * times_b[start_b] / times_b[-1]

    def add(kind, i, na, j, nb, ratio, stretch, shift, key, quality):
        edge_a = a.novelty[i] if i < a.bars else 1.0
        edge_b = b.novelty[j + nb] if j + nb < b.bars else 0.0
        score = BIAS[kind] + quality + place(i + na, j) + 0.2 * edge_a + 0.2 * edge_b
        found.append(Plan(kind, i, na, j, nb, ratio, stretch, shift, key, float(score)))

    if a.meter == b.meter:
        for nb in (16, 8, 4):
            if nb > enter_by:
                continue
            for ratio in (0.5, 1.0, 2.0):
                na = int(nb * ratio)
                if na < 2 or exit_from + na > a.bars:
                    continue
                starts_a = np.arange(exit_from, a.bars - na + 1)
                starts_b = np.arange(0, enter_by - nb + 1)
                reg_a = _windows(a.regular, na)[starts_a] == 1
                reg_b = _windows(b.regular, nb)[starts_b] == 1
                len_a = (times_a[starts_a + na] - times_a[starts_a]) / na
                len_b = (times_b[starts_b + nb] - times_b[starts_b]) / nb
                voc_a, voc_b = _windows(a.vocal, na)[starts_a], _windows(b.vocal, nb)[starts_b]
                opening = _windows(a.vocal, 2)[starts_a]
                drive_a, drive_b = _windows(a.drive, na)[starts_a], _windows(b.drive, nb)[starts_b]
                harm_b = _windows(b.harmony, nb)[starts_b]
                sung, sung_shift = _key_table(_windows(a.melody, na)[starts_a], harm_b, shifts, detune)
                played, _ = _key_table(_windows(a.harmony, na)[starts_a], harm_b, (0,))
                length = {16: 0.05, 8: 0.1, 4: -0.1}[nb]
                for x in np.flatnonzero(reg_a):
                    for y in np.flatnonzero(reg_b):
                        best, stretch = tempo_match(len_a[x], len_b[y])
                        if best != ratio:
                            continue
                        i, j, off = int(starts_a[x]), int(starts_b[y]), abs(stretch)
                        if (off <= VOCAL_STRETCH and sung[x, y] >= KEY_OK and voc_a[x] >= 0.5 and opening[x] >= 0.5
                                and voc_b[y] <= 0.15 and drive_b[y] >= 0.75):
                            quality = (0.8 * voc_a[x] + 0.3 * sung[x, y] - 1.5 * off
                                       - voc_b[y] + length)
                            add(ACAPELLA, i, na, j, nb, ratio, stretch,
                                float(sung_shift[x, y] + detune), float(sung[x, y]), quality)
                        if off <= FULL_STRETCH and drive_a[x] >= 0.75 and drive_b[y] >= 0.5:
                            clash = min(voc_a[x], voc_b[y])
                            if played[x, y] >= KEY_OK and abs(detune) <= MAX_DETUNE:
                                add(BLEND, i, na, j, nb, ratio, stretch, 0, float(played[x, y]),
                                    0.4 * played[x, y] - 2 * off - 0.5 * clash + length)
                            if nb <= 8:
                                add(BRIDGE, i, na, j, nb, ratio, stretch, 0, float(played[x, y]),
                                    0.2 - 2 * off - 0.3 * (voc_a[x] + voc_b[y]) + length)

    # Always possible, whatever the pair.
    # Leave while A still has energy: waiting for its very end is a playlist, not a mix.
    alive = a.level > np.median(a.level) - 6
    exits = [i for i in range(exit_from, a.bars) if alive[i - 1]] or [a.bars]
    for i in exits:
        last = a.downbeats[i]
        cut_voice = 0.3 * (i < a.bars and a.vocal_beat[last - 1:last + 1].all())
        for j in range(0, enter_by + 1):
            add(ECHO, i, 0, j, 0, 1.0, 0.0, 0, 0.0, 0.2 * b.drive[j] - cut_voice)
    return found


def choose(a: Song, b: Song, versions: int = 1) -> list:
    """The best plans, each clearly different from the ones before it."""
    picked = []
    ranked = sorted(candidates(a, b), key=lambda p: -p.score)
    for new_kind_only in (True, False):
        for p in ranked:
            if len(picked) >= versions:
                return picked
            different = all(p.kind != q.kind or (not new_kind_only and
                            abs(p.a_start - q.a_start) + abs(p.b_start - q.b_start) >= 8)
                            for q in picked)
            if different:
                picked.append(p)
    return picked
