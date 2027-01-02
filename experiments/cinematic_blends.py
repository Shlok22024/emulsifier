"""Hand-made blends of two piano pieces without singers or drums. NOT part of the engine.

Every time below was chosen by Claude from the notes of both recordings. The blends show how such music
can be joined. What Shlok approves becomes engine rules; the rest is thrown away.

Run from the engine folder:  .venv/Scripts/python ../experiments/cinematic_blends.py [--save]
"""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from emulsifier.audio import SR, load, loudness  # noqa: E402

POOL = next((ROOT / "songs").glob("*in the pool*"))
MIA = next((ROOT / "songs").glob("*Mia and Sebastian*"))


def piece(x, start, end, gains, fade_in=0.01, fade_out=0.05):
    """A stretch of a song. gains: [(song time, dB)], a straight line in between."""
    i, j = int(start * SR), min(x.shape[1], int(end * SR))
    t = np.arange(i, j) / SR
    y = x[:, i:j] * 10 ** (np.interp(t, *zip(*gains)) / 20)
    n, m = int(fade_in * SR), int(fade_out * SR)
    if n:
        y[:, :n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    if m:
        y[:, -m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
    return y


def ring(y, seconds, db, take=1.2, seed=3):
    """The last chord of y left to ring out, as if the pedal stayed down. No repeats, so no echo."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 1.5 * SR)
    room = rng.standard_normal((2, n)) * 10 ** (-3 * np.arange(n) / (seconds * SR))
    room[:, :int(.02 * SR)] *= np.linspace(0, 1, int(.02 * SR))
    room = sosfilt(butter(2, [120, 3500], "band", fs=SR, output="sos"), room)
    k = int(take * SR)
    last = y[:, -k:] * np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    wet = np.stack([fftconvolve(last[c], room[c]) for c in (0, 1)])
    level = np.sqrt((last[:, -k // 3:] ** 2).mean() / (wet[:, k:k + SR // 4] ** 2).mean())
    return wet * level * 10 ** (db / 20), k       # add so that it begins k samples before y ends


def lay(parts):
    """parts: [(second in the mix, audio)]"""
    out = np.zeros((2, max(int(at * SR) + y.shape[1] for at, y in parts)))
    for at, y in parts:
        i = int(at * SR)
        out[:, i:i + y.shape[1]] += y
    return out


def with_ring(at, y, seconds, db, take=1.2):
    wet, k = ring(y, seconds, db, take)
    return [(at, y), (at + (y.shape[1] - k) / SR, wet)]


E = 0.03        # cut this long before a note starts

# Notes that start a phrase, in seconds.
P_MELODY, P_BUILD, P_PEDAL, P_CSHARP, P_PEAK = 16.46, 46.17, 83.73, 94.35, 124.25
P_TURN, P_A_CHORD, P_CLOSING = 184.29, 189.87, 207.72
M_THIRD, M_THEME, M_TENSE, M_LAST = 10.8, 20.86, 81.53, 85.37
MIA_LEVEL = [(0, 8), (20, 8), (45, 4), (60, 0)]          # Mia begins 20 dB quieter than it ends


def chain(at, pieces):
    """Pieces of one song after each other. Each rings into the next, so the record's own gaps close.

    pieces: [(audio, ring seconds, ring dB)]. Returns the parts and where the last piece starts and ends.
    """
    parts, start = [], at
    for y, seconds, db in pieces:
        start = at
        parts += with_ring(at, y, seconds, db) if seconds else [(at, y)]
        at += y.shape[1] / SR
    return parts, start, at


def pool_mia_shared_notes(p, m):
    """In The Pool's swell dies away into a three-note figure. The figure is heard once, lands on its G# and that
    note is held. Mia's theme, which also uses the G#, enters in time with the figure's pulse."""
    pulse = .297                    # seconds between the figure's notes
    home = P_PEDAL + 3 * pulse      # where the figure would start again
    up = [(0, 4), (55, 4), (63, 2)]
    parts, pedal_at, _ = chain(0, [
        (piece(p, P_MELODY - E, 44.75, up, fade_out=.15), 3, -3),
        (piece(p, P_BUILD - E, 81.3, up, fade_out=.15), 3.5, -3),
        (piece(p, P_PEDAL - E, home + pulse - E, [(0, 7)], fade_out=.06), 0, 0)])
    at, figure = parts.pop()
    parts += with_ring(at, figure, 8.0, 3, take=.27)
    mia_at = pedal_at + 6 * pulse
    return lay(parts + [(mia_at, piece(m, M_THEME - E, 87.5, [(t, g + 2) for t, g in MIA_LEVEL], fade_out=1))]), \
        mia_at, mia_at + 1


def pool_mia_answer(p, m):
    """In The Pool calms down after its peak and ends on an A chord. Mia's theme, which starts on the same
    chord, answers while that chord still rings."""
    parts, last, end = chain(0, [
        (piece(p, P_CSHARP - E, 115.4, [(0, 7), (104, 6), (115, 5)], fade_in=.4, fade_out=.4), 3, -2),
        (piece(p, P_PEAK - E, 176.6, [(0, 0), (172, 0), (176, 2)], fade_out=.4), 4, -2),
        (piece(p, P_TURN - E, 187.6, [(0, 0)], fade_out=.3), 3.5, -2),
        (piece(p, P_A_CHORD - E, 193.4, [(0, 2)], fade_out=1.5), 0, 0)])
    mia_at = last + 1.3
    return lay(parts + [(mia_at, piece(m, M_THEME - E, 87.5, MIA_LEVEL, fade_out=1))]), mia_at, end


def closing(p, entry=0, later=0):
    """In The Pool from its peak to its end. entry: dB when it comes in. later: dB from 25 s on."""
    return [(piece(p, P_PEAK - E, 176.6, [(P_PEAK + 4, entry), (P_PEAK + 25, later), (172, later), (176, later + 3)],
                   fade_out=.4), 4, -2),
            (piece(p, P_CLOSING - E, 241.5, [(0, later + 4)], fade_out=2), 0, 0)]


def mia_pool_resolve(p, m):
    """Mia stops on a tense C# chord. In The Pool's great chord arrives exactly where Mia's last note falls,
    as loud as Mia was, not louder."""
    first = piece(m, 0.3, M_LAST - E, MIA_LEVEL, fade_out=.05)
    at = first.shape[1] / SR
    parts, _, _ = chain(at, closing(p, entry=-5.5, later=-4))
    return lay(with_ring(0, first, 2.0, -6) + parts), at, at + 2


def mia_pool_underneath(p, m):
    """In The Pool's C# and G# start underneath Mia's last, tense C# chord and stay when it fades.
    In The Pool then grows into its peak."""
    first = piece(m, M_THEME - E, 86.3, MIA_LEVEL + [(84.5, 0), (86, -4)], fade_out=.25)
    at = M_TENSE - M_THEME
    parts, _, _ = chain(at, [(piece(p, P_CSHARP - E, 115.4, [(0, 8), (104, 6), (115, 5)], fade_in=.6, fade_out=.4), 3, -2)]
                        + closing(p))
    return lay(with_ring(0, first, 5.0, -5) + parts), at, at + 9


A, B = "In The Pool x Mia And Sebastian's Theme", "Mia And Sebastian's Theme x In The Pool"
BLENDS = [(A, "shared notes", pool_mia_shared_notes), (A, "answered chord", pool_mia_answer),
          (B, "resolved chord", mia_pool_resolve), (B, "rising underneath", mia_pool_underneath)]


def finish(x):
    return (x * 10 ** (-1 / 20) / np.abs(x).max()).astype(np.float32)


if __name__ == "__main__":
    pool, mia = load(POOL), load(MIA)
    for name, style, make in BLENDS:
        x, start, end = make(pool, mia)
        raw = 20 * np.log10(np.abs(x).max())
        x = finish(x)
        sec = lambda i: 10 * np.log10((x[:, int(i * SR):int((i + 1) * SR)] ** 2).mean() + 1e-12)
        n = x.shape[1] / SR
        print(f"\n{name} | {style} | {int(n // 60)}:{n % 60:04.1f} | B enters {start:.1f}, A gone {end:.1f} | "
              f"peak before level {raw:.1f} | {loudness(x):.1f} LUFS")
        for i in range(0, int(n), 30):
            print(f"  {i:3d}:", *(f"{sec(j):.0f}{'*' if start <= j <= end else ''}" for j in range(i, min(i + 30, int(n)))))
        if "--save" in sys.argv:
            from emulsifier.library import add_mix
            add_mix(ROOT / "output", name, x, style, f"{int(n // 60)}:{int(n % 60):02d}",
                    f"MADE BY HAND by Claude, not by the engine.\n{make.__doc__}\n"
                    f"Transition at {int(start // 60)}:{int(start % 60):02d}-{int(end // 60)}:{int(end % 60):02d}")
