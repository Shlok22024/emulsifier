"""Hand-made blends of two full-orchestra pieces. NOT part of the engine.

Every time below was chosen by Claude from the notes of both recordings. What Shlok approves becomes engine
rules; the rest is thrown away.

Run from the engine folder:  .venv/Scripts/python ../experiments/orchestral_blends.py [--save NAME_OF_BLEND]
"""

import sys

import numpy as np
from scipy.signal import istft, stft

from cinematic_blends import E, ROOT, SR, chain, finish, lay, load, loudness, piece, ring, with_ring

HEDWIG = next((ROOT / "songs").glob("*Hedwig*"))
MARCH = next((ROOT / "songs").glob("*Imperial March*"))

# Exact note starts, in seconds.
H_HORNS, H_HUSH, H_REST, H_NEXT = 62.32, 125.52, 131.42, 132.21
H_PLUCK, H_SWELL, H_BUILD, H_RESOLVE, H_STAB = 139.50, 150.24, 186.65, 205.82, 238.03
M_FIRST, M_THEME, M_REPRISE, M_QUIET, M_REST, M_FINAL = 0.16, 9.36, 106.70, 64.61, 76.19, 180.28
M_BEAT = .575
H_GRAND, M_BUILD = 287.28, 102.16
RING, LEVEL = 12, 7
HOLD_RING, HOLD_LEVEL, MARCH_LIFT = 12, 7, 6


def march_opening(m, gain, stop, fade_out):
    """The famous rhythm, then straight into the theme's bigger return: same key, same tempo, on the first beat."""
    return [(piece(m, M_FIRST - E, M_THEME - E, gain, fade_out=.02), 0, 0),
            (piece(m, M_REPRISE - E, stop, [(0, 0)], fade_out=fade_out), 0, 0)]


def without_pitch(x, pitches, start, stop):
    """x without the given pitches (Hz) between two times, for the tail of a note that was cut off."""
    i, j, pad = int(start * SR), int(stop * SR), SR
    f, t, z = stft(x[:, i - pad:j + pad], SR, nperseg=8192, noverlap=8192 - 1024)
    when = np.clip(np.minimum(t - 1 + .05, (stop - start) + 1.1 - t) / .1, 0, 1)
    for hz in pitches:
        near = np.abs(12 * np.log2(np.maximum(f, 1) / hz)) < .6
        around = (np.abs(12 * np.log2(np.maximum(f, 1) / hz)) < 1.6) & ~near
        floor = np.median(np.abs(z[:, around]), axis=1, keepdims=True)
        keep = np.minimum(1, floor / (np.abs(z[:, near]) + 1e-12))
        z[:, near] *= 1 - when * (1 - keep)
    clean = istft(z, SR, nperseg=8192, noverlap=8192 - 1024)[1]
    out = x.copy()
    out[:, i - pad // 2:j + pad // 2] = clean[:, pad // 2:pad // 2 + (j - i) + 2 * (pad // 2)]
    return out


def hedwig_march_resolve(h, m):
    """Hedwig's Theme builds a tense D chord that wants to go to G minor. The Imperial March starts in G minor,
    exactly on the beat where that chord would resolve. Loud into loud."""
    first = piece(h, H_HUSH - E, H_RESOLVE - E, [(0, 11), (H_SWELL - 6, 9), (H_SWELL, 0)], fade_out=.04)
    at = first.shape[1] / SR
    parts, _, _ = chain(at, march_opening(m, [(0, 4), (2, 3), (5, 0)], 183.3, .3))
    return lay(with_ring(0, first, 1.5, -9, take=.5) + parts), at, at + .8


def hedwig_march_hush(h, m):
    """Both pieces have a hushed passage in A minor. Hedwig rests on its chord, which rings a little longer,
    and the March's quiet passage answers on the same chord and grows."""
    first = piece(h, H_HORNS - E, H_NEXT - E, [(0, 0), (92, 0), (95, 6), (107, 5), (117, 4), (121, 10), (140, 10)], fade_out=.1)
    at = H_REST - H_HORNS + 1.25
    march = piece(m, M_QUIET - E, 183.3, [(0, 6), (76, 5), (84, 0)], fade_out=.3)
    return lay(with_ring(0, first, 5, 0, take=.75) + [(at, march)]), at, at + 1


def march_hedwig_hush(m, h):
    """The March's quiet middle comes to rest on A minor. The chord rings, and Hedwig's soft A minor theme answers
    on the March's beat. Ten seconds later the whole orchestra arrives."""
    first = piece(m, M_FIRST - E, M_REST + .55, [(0, 0), (46.4, 0), (47.5, 13), (60, 11), (65, 4), (77, 1)], fade_out=.1)
    at = M_REST - M_FIRST + 2 * M_BEAT
    # A high bell note (E flat) from before the cut would still be ringing, and it clashes with A minor.
    flat = 1244.5 * 2 ** (.05 / 12)
    h = without_pitch(h, (flat, 2 * flat, 3 * flat, 4 * flat), H_PLUCK - .1, H_PLUCK + .85)
    second = piece(h, H_PLUCK - E, H_STAB + .75, [(0, 13), (H_SWELL - 4, 9), (H_SWELL, 0)], fade_out=.2)
    return lay(with_ring(0, first, 8, 2, take=.5) + with_ring(at, second, 3.5, -3)), at, at + 1


def march_hedwig_build(m, h):
    """The March ends on its last great G. It rings for two beats, and Hedwig's rising build-up starts on the same
    low G and climbs into its own climax."""
    parts, start, _ = chain(0, march_opening(m, [(0, 0)], M_FINAL + .42, .1))
    end = start + M_FINAL - M_REPRISE + E
    last = parts.pop()
    at = end + 2 * M_BEAT
    second = piece(h, H_BUILD - E, 304, [(0, 2), (190, 1), (192, 0)], fade_in=.15, fade_out=1)
    # The hit has to stay as loud as what follows, until Hedwig's Theme is there. Then it goes.
    hold, k = ring(last[1], RING, LEVEL, .4)
    begin = last[0] + (last[1].shape[1] - k) / SR
    t = begin + np.arange(hold.shape[1]) / SR
    hold *= np.interp(t, [at, at + 2.5], [1, 0]) ** 2
    return lay(parts + [last, (begin, hold), (at, second)]), at, at + 1


def hedwig_march_build(h, m):
    """Hedwig's Theme lands on its great C chord. It rings for two beats at full strength, and the March's build-up,
    which stands on the same C, grows out of it into the March's theme. The mirror image of the
    approved blend the other way round."""
    first = piece(h, H_BUILD - E, H_GRAND + .30, [(0, 2), (190, 1), (192, 0)], fade_in=.3, fade_out=.1)
    at = H_GRAND - H_BUILD + 2 * M_BEAT
    hold, k = ring(first, HOLD_RING, HOLD_LEVEL, .5)
    begin = (first.shape[1] - k) / SR
    t = begin + np.arange(hold.shape[1]) / SR
    hold *= np.interp(t, [at, at + 2.5], [1, 0]) ** 2
    march = piece(m, M_BUILD - E, 183.3, [(0, MARCH_LIFT), (103.5, MARCH_LIFT), (106.5, 0)], fade_in=.03, fade_out=.3)
    return lay([(0, first), (begin, hold), (at, march)]), at, at + 1


HM, MH = "Hedwig's Theme x The Imperial March", "The Imperial March x Hedwig's Theme"
BLENDS = [(HM, "resolved chord", hedwig_march_resolve), (HM, "answered chord", hedwig_march_hush),
          (HM, "rising build-up", hedwig_march_build),
          (MH, "answered chord", march_hedwig_hush), (MH, "rising build-up", march_hedwig_build)]

if __name__ == "__main__":
    hedwig, march = load(HEDWIG), load(MARCH)
    for name, style, make in BLENDS:
        x, start, end = make(*((hedwig, march) if name == HM else (march, hedwig)))
        x = finish(x)
        n = x.shape[1] / SR
        loud = lambda a, b: loudness(x[:, int(max(0, a) * SR):int(b * SR)])
        sec = [10 * np.log10((x[:, int(i * SR / 2):int((i + 1) * SR / 2)] ** 2).mean() + 1e-12) for i in range(int(2 * n))]
        print(f"\n{name} | {style} | {int(n // 60)}:{n % 60:04.1f} | B enters {start:.1f} | {loudness(x):.1f} LUFS | before "
              f"20s {loud(start - 20, start):.1f}, 5s {loud(start - 5, start):.1f}; after 5s {loud(start, start + 5):.1f}, "
              f"20s {loud(start, start + 20):.1f}")
        k = int(2 * start)
        print("  each half second around it:", *(f"{v:.0f}{'*' if i == k else ''}" for i, v in enumerate(sec) if k - 12 <= i < k + 24))
        print("  whole mix, each 4 s:", *(f"{10 * np.log10(np.mean(10 ** (np.array(sec[i:i + 8]) / 10))):.0f}" for i in range(0, len(sec), 8)))
        if "--save" in sys.argv and make.__name__ in sys.argv:
            from emulsifier.library import add_mix
            add_mix(ROOT / "output", name, x, style, f"{int(n // 60)}:{int(n % 60):02d}",
                    f"MADE BY HAND by Claude, not by the engine.\n{' '.join(make.__doc__.split())}\n"
                    f"Transition at {int(start // 60)}:{int(start % 60):02d}")
