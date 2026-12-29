"""Generated songs with a known beat, key, vocal and chorus."""

import numpy as np

from emulsifier.analysis import describe
from emulsifier.audio import SR

SCALE = {"major": (0, 4, 7), "minor": (0, 3, 7)}


def make(bpm=120.0, root=0, mode="major", bars=64, chorus=((16, 24), (40, 48)), vocals=((8, 56),),
         lead=0.2, drift=0.0, meter=4, seed=0, drop=0):
    """Return stems, beat times and downbeat indices. drift is the tempo swing, e.g. 0.01.
    Before bar `drop` only a soft chord plays."""
    rng = np.random.default_rng(seed)
    count = bars * meter + 1
    steps = 60 / bpm * (1 + drift * np.sin(np.arange(count - 1) / 9))
    beats = lead + np.concatenate([[0], np.cumsum(steps)])
    n = int((beats[-1] + 0.5) * SR)
    stems = {k: np.zeros((2, n), np.float32) for k in ("drums", "bass", "other", "vocals")}

    def add(stem, start, sound):
        a = int(round(start * SR))
        sound = sound[:max(0, n - a)]
        stems[stem][:, a:a + len(sound)] += sound.astype(np.float32)

    def tone(freqs, length, amp):
        t = np.arange(int(length * SR)) / SR
        fade = np.minimum(1, np.minimum(t, length - t) / 0.01)
        return amp * fade * sum(np.sin(2 * np.pi * f * t * h) / h for f in freqs for h in (1, 2, 3))

    t = np.arange(int(0.12 * SR)) / SR
    kick = 0.5 * np.sin(2 * np.pi * (50 * t + 4 * (1 - np.exp(-t * 40)))) * np.exp(-t * 30)
    kick[:60] += 0.3 * rng.standard_normal(60)
    snare = 0.25 * rng.standard_normal(len(t)) * np.exp(-t * 45)
    chord = [261.63 * 2 ** ((root + k) / 12) for k in SCALE[mode]]
    for i in range(count - 1):
        bar, length = i // meter, steps[i]
        gain = 1.0 if any(a <= bar < b for a, b in chorus) else 0.55
        if bar >= drop:
            add("drums", beats[i], gain * (snare if i % meter in (1, 3) else kick))
            add("bass", beats[i], tone([chord[0] / 4], length * 0.9, 0.12 * gain))
        shift = (0, 5, 7, 0)[bar % 4]
        add("other", beats[i], tone([f * 2 ** (shift / 12) for f in chord], length, 0.03 * gain))
        if any(a <= bar < b for a, b in vocals):
            add("vocals", beats[i], tone([chord[i % 3] * 2], length * 0.8, 0.09 * gain))
    return stems, beats, np.arange(0, count, meter)


def song(name="song", meter=4, **kw):
    stems, beats, downbeats = make(meter=meter, **kw)
    return describe(name, sum(stems.values()), stems, beats, downbeats, meter)
