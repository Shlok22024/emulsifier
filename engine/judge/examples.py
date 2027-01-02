"""Makes training examples out of one song at a time: passages that are fine, and passages damaged on purpose.

An example is a list of layers (one stem each) with its own timing, pitch and loudness, so the same recipe
can become training features at once, or real audio for the test.
"""

from dataclasses import dataclass, field

import numpy as np

from .features import FLOOR, FPS, PAD, ROWS, SPAN, STEMS

T = 512                                   # frames in an example
LENGTH = T / FPS                          # about 11.9 s
TIMES = np.arange(T) / FPS
FAULTS = ("cut word", "tempo jump", "key clash", "gap", "loudness jump", "two singers")
DRUMS, BASS, OTHER, VOCALS = range(4)
SILENT = -90.0


@dataclass
class Heard:
    name: str
    bytes: np.ndarray                     # (4, rows, frames)
    beats: np.ndarray
    down: np.ndarray
    level: np.ndarray = None              # (4, frames) dB
    sung: np.ndarray = None               # per frame: the singer is singing
    active: np.ndarray = None             # (4, frames): stem clearly present within a second
    chroma: np.ndarray = None             # (12, frames) of bass + other
    start: float = 2.0
    end: float = 0.0

    def __post_init__(self):
        self.level = np.empty((4, self.bytes.shape[2]), np.float32)
        for s in range(4):
            db = self.bytes[s, PAD:PAD + ROWS].astype(np.float32) * SPAN / 255 + FLOOR
            self.level[s] = 10 * np.log10((10 ** (db / 10)).mean(0) + 1e-12)
        v = self.level[VOCALS]
        loud = np.percentile(v, 95)
        self.sung = v > max(loud - 20, -38)
        kernel = np.ones(43) / 43
        whole = 10 * np.log10((10 ** (self.level / 10)).sum(0))
        self.active = np.stack([np.convolve(l > max(np.percentile(l, 95) - 20, -38), kernel, "same") > .25
                                for l in self.level])
        tonal = sum(10 ** ((self.bytes[s, PAD:PAD + 120].astype(np.float32) * SPAN / 255 + FLOOR) / 20)
                    for s in (BASS, OTHER))
        half = (np.arange(120) + 1) // 2 % 12
        c = np.stack([tonal[half == k].sum(0) for k in range(12)])
        pool = np.ones(20) / 20
        self.chroma = np.stack([np.convolve(r, pool, "same") for r in c])
        # Leave out silence at the ends, and the last seconds, where videos carry a label's jingle.
        there = np.flatnonzero(np.convolve(whole > -30, kernel, "same") > .5)
        tail = 16.0 if "1080pp" in self.name or "720p" in self.name else 4.0
        if len(there):
            self.start, self.end = there[0] / FPS + 1, there[-1] / FPS - tail

    def at(self, t):
        return np.clip((np.asarray(t) * FPS).round().astype(int), 0, self.bytes.shape[2] - 1)


@dataclass
class Layer:
    stem: int
    parts: list                           # (time in the example, time in the song, speed)
    pitch: int = 0                        # half semitones
    gain: np.ndarray = field(default_factory=lambda: np.zeros(T, np.float32))

    def source(self) -> np.ndarray:
        """Time in the song for every frame of the example."""
        out = np.empty(T)
        for i, (t, s, rate) in enumerate(self.parts):
            stop = self.parts[i + 1][0] if i + 1 < len(self.parts) else LENGTH + 1
            k = (TIMES >= t - 1e-9) & (TIMES < stop - 1e-9)
            out[k] = s + (TIMES[k] - t) * rate
        return out


@dataclass
class Example:
    song: Heard
    layers: list
    side: list                            # for a fit example: 0 or 1 for each layer
    faults: np.ndarray = field(default_factory=lambda: np.zeros((len(FAULTS), T), np.float32))
    timing: float = np.nan                # 1 = the two sides are out of time; nan = cannot be said
    harmony: float = np.nan               # 1 = their notes clash
    kind: str = ""


def _near(points, t):
    return points[np.argmin(abs(points - t))]


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edges[::2], edges[1::2]


def _base(song, rng, tries=40):
    """A random passage in which the band plays, at a slightly changed speed and pitch."""
    rate = rng.uniform(.94, 1.06)
    pitch = int(rng.integers(-4, 5))
    for _ in range(tries):
        t = rng.uniform(song.start, max(song.start + .1, song.end - LENGTH * 1.25 - 1))
        if song.active[:, song.at(t):song.at(t + LENGTH)].any(0).mean() > .8:
            break
    return [Layer(s, [(0.0, t, rate)], pitch) for s in range(4)]


def _word_times(song, src, singing: bool):
    """Moments in the middle of singing, or in a rest of the singer, away from the ends."""
    m = song.sung[song.at(src)]
    w = 11 if singing else 8                                    # about a quarter of a second each side
    m = m if singing else ~m
    full = np.convolve(m, np.ones(2 * w + 1), "same") >= 2 * w + 1
    full[:60] = full[-60:] = False
    return np.flatnonzero(full)


def _beat_times(song, layers, downbeats=False):
    """Beats of the passage, in example time, away from the ends."""
    _, s, r = layers[0].parts[0]
    b = ((song.down if downbeats else song.beats) - s) / r
    return b[(b > 1.5) & (b < LENGTH - 1.5)]


def _elsewhere(song, rng, t, room):
    """The same point of another bar, at least 10 s away."""
    if len(song.down) < 8:
        return None
    here = _near(song.down, t)
    there = song.down[(abs(song.down - here) > 10) & (song.down > song.start + 1) & (song.down < song.end - room)]
    return None if not len(there) else float(rng.choice(there) + t - here)


def _chords(song, src_a, src_b) -> float:
    a, b = song.chroma[:, song.at(src_a[::20])], song.chroma[:, song.at(src_b[::20])]
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.mean((a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-9)))


def _like(song, rng, src, t, room, most=40):
    """Like _elsewhere, but the bar whose chords match the passage `src` best."""
    spots = {_elsewhere(song, rng, t, room) for _ in range(most)} - {None}
    return max(spots, key=lambda u: _chords(song, src, u + src - src[0]), default=None)


# ---------- things a good mix may do ----------

def _edit(song, layers, rng):
    """A change that is not a fault, so the judge cannot simply report every change."""
    kind = str(rng.choice(["singer rests", "fewer instruments", "slow fade", "slow lift", "join", "ease"]))
    if kind == "singer rests":
        k = _word_times(song, layers[VOCALS].source(), False)
        if not len(k):
            return ""
        k = rng.choice(k)
        layers[VOCALS].gain[slice(k, None) if rng.random() < .5 else slice(0, k)] += SILENT
    elif kind == "fewer instruments":
        b = _beat_times(song, layers, True)
        if not len(b):
            return ""
        k = int(rng.choice(b) * FPS)
        for s in rng.choice(3, rng.integers(1, 3), replace=False):
            layers[s].gain[slice(k, None) if rng.random() < .5 else slice(0, k)] += SILENT
    elif kind in ("slow fade", "slow lift"):
        t, n = rng.uniform(0, LENGTH - 4), rng.uniform(3, 7)
        ramp = np.clip((TIMES - t) / n, 0, 1)
        if kind == "slow fade":
            out = rng.random() < .5
            for s in rng.choice(4, rng.integers(1, 3), replace=False):
                layers[s].gain += 20 * np.log10(np.clip(1 - ramp if out else ramp, 1e-4, 1)).astype(np.float32)
        else:
            d = (ramp * rng.choice([-1, 1]) * rng.uniform(2, 5)).astype(np.float32)
            for l in layers:
                l.gain = l.gain + d
    elif kind == "join":
        return kind if _join(song, layers, rng, sung=False) is not None else ""
    else:                                                       # the speed changes little by little
        _, s, r = layers[0].parts[0]
        total, n = rng.choice([-1, 1]) * rng.uniform(.03, .08), 24
        t0, t1 = 1.0, LENGTH - 1.0
        parts, at, speed = [(0.0, s, r)], s + t0 * r, r
        for i in range(n):
            speed = r * (1 + total * (i + 1) / n)
            parts.append((t0 + (t1 - t0) * i / n, at, speed))
            at += (t1 - t0) / n * speed
        for l in layers:
            l.parts = list(parts)
    return kind


def _join(song, layers, rng, sung):
    """Jumps to another bar with the same chords. With `sung`, words are cut on both or either side."""
    if len(layers[0].parts) > 1:
        return None
    _, s, r = layers[0].parts[0]
    beats = _beat_times(song, layers)
    rng.shuffle(beats)
    m = song.sung
    around = np.arange(0, 3, 1 / FPS)
    for t in beats[:10]:
        for _ in range(3):
            there = _like(song, rng, s + t * r + around, s + t * r, LENGTH * 1.2, 8)
            if there is None:
                return None
            before, after = m[song.at(s + t * r) - 8:song.at(s + t * r) + 9], m[song.at(there) - 8:song.at(there) + 9]
            if sung != bool(before.all() or after.all()) or (not sung and (before.any() or after.any())):
                continue
            if _chords(song, s + t * r + around, there + around) < .5:
                continue
            for l in layers:
                l.parts = [(0.0, s, r), (float(t), there, r)]
            return t
    return None


# ---------- faults ----------

def _mark(x, fault, a, b):
    i, j = int(max(a, 0) * FPS), int(min(b, LENGTH) * FPS) + 1
    x.faults[FAULTS.index(fault), i:j] = 1


def _damage(x, rng, fault) -> bool:
    song, layers = x.song, x.layers
    beats = _beat_times(song, layers)
    e = float(rng.choice(beats)) if len(beats) and rng.random() < .7 else float(rng.uniform(1.5, LENGTH - 1.5))
    k = int(e * FPS)
    if fault == "cut word":
        if rng.random() < .35:
            t = _join(song, layers, rng, sung=True)
            if t is not None:
                _mark(x, fault, t - .3, t + .3)
                return True
        words = _word_times(song, layers[VOCALS].source(), True)
        words = words[layers[VOCALS].gain[words] > -6]
        if not len(words):
            return False
        k = int(rng.choice(words))
        layers[VOCALS].gain[slice(k, None) if rng.random() < .5 else slice(0, k)] += SILENT
        _mark(x, fault, k / FPS - .3, k / FPS + .3)
    elif fault == "tempo jump":
        if len(layers[0].parts) > 1:
            return False
        _, s, r = layers[0].parts[0]
        new = r * (1 + rng.choice([-1, 1]) * rng.uniform(.06, .22))
        for l in layers:
            l.parts = [(0.0, s, r), (e, s + e * r, new)]
        _mark(x, fault, e - .5, e + 1.5)
    elif fault == "key clash":
        src = layers[0].source()
        tonal = [s for s in (BASS, OTHER, VOCALS) if song.active[s, song.at(src)].mean() > .6 and layers[s].gain.min() > -20]
        if len(tonal) < 2:
            return False
        moved = rng.choice(tonal, rng.integers(1, len(tonal)), replace=False)
        step = int(rng.choice([-1, 1]) * rng.choice([1, 2, 3, 4, 6]) * 2)
        a = 0 if rng.random() < .4 else min(k, T - 150)
        for s in moved:                                          # the moved part plays from `a` on
            old = layers[s]
            new = Layer(s, list(old.parts), old.pitch + step, old.gain.copy())
            new.gain[:a] += SILENT
            old.gain[a:] += SILENT
            layers.append(new)
        _mark(x, fault, a / FPS, LENGTH)
    elif fault == "gap":
        n = rng.uniform(.35, 1.8)
        for l in layers:
            l.gain[k:k + int(n * FPS)] += SILENT
        _mark(x, fault, e, e + n)
    elif fault == "loudness jump":
        step = rng.choice([-1, 1]) * rng.uniform(7, 14)
        for l in layers:
            l.gain[k:] += np.float32(step)
        _mark(x, fault, e - .5, e + 1.0)
    else:
        src = layers[VOCALS].source()
        if len(layers[VOCALS].parts) > 1 or song.sung[song.at(src)].mean() < .4 or layers[VOCALS].gain.min() < -20:
            return False
        _, s, r = layers[VOCALS].parts[0]
        for _ in range(12):
            there = _elsewhere(song, rng, s, LENGTH * 1.3)
            if there is None:
                return False
            if rng.random() < .4:
                there = there + rng.uniform(-1, 1)
            both = song.sung[song.at(src)] & song.sung[song.at(there + TIMES * r)]
            same = np.corrcoef(song.level[VOCALS, song.at(src)], song.level[VOCALS, song.at(there + TIMES * r)])[0, 1]
            if both.mean() > .3 and same < .5:                   # a repeated line would only double itself
                layers.append(Layer(VOCALS, [(0.0, there, r)], layers[VOCALS].pitch))
                x.faults[FAULTS.index(fault)] = np.convolve(both, np.ones(21), "same") > 10
                return True
        return False
    return True


def fault_example(song, rng, fault=None, edit=None) -> Example:
    """fault: a name, "" for none, or None to draw one."""
    if fault is None:
        fault = "" if rng.random() < .3 else str(rng.choice(FAULTS))
    for _ in range(30):
        x = Example(song, _base(song, rng), [])
        done = _edit(song, x.layers, rng) if (rng.random() < .6 if edit is None else edit) else ""
        if edit and not done:
            continue
        if not fault or _damage(x, rng, fault):
            x.kind = fault or ("clean, " + done if done else "clean")
            return x
    return fault_example(song, rng, "", False)


def fit_example(song, rng, kind=None) -> Example:
    """Two groups of stems of one song that belong together, or do not."""
    kind = kind or str(rng.choice(["same", "bars", "late", "speed", "pitch", "bars, pitch"],
                                  p=[.15, .4, .15, .08, .12, .1]))
    for _ in range(60):
        layers = _base(song, rng)
        src = layers[0].source()
        on = [s for s in range(4) if song.active[s, song.at(src)].mean() > .6]
        if len(on) < 2:
            continue
        rng.shuffle(on)
        n = int(rng.integers(1, len(on)))
        here, moved = on[:n], on[n:]
        x = Example(song, [layers[s] for s in here + moved], [0] * n + [1] * len(moved), kind=kind)
        _, s, r = layers[0].parts[0]
        at, rate, step = s, r, 0
        rhythm = DRUMS in on and len(on) > 1
        tonal = any(i != DRUMS for i in here) and any(i != DRUMS for i in moved)
        x.timing = 0.0 if rhythm else np.nan
        x.harmony = 0.0 if tonal else np.nan
        if "bars" in kind:
            match = rng.random() < (.65 if kind == "bars" else 0)
            at = _like(song, rng, src, s, LENGTH * 1.25) if match else _elsewhere(song, rng, s, LENGTH * 1.25)
            if at is None or any(song.active[i, song.at(at + TIMES * r)].mean() < .6 for i in moved):
                continue
            a = song.beats[(song.beats > s) & (song.beats < s + LENGTH * r)] - s
            b = song.beats[(song.beats > at - 1) & (song.beats < at + LENGTH * r + 1)] - at
            if len(a) < 8 or len(b) < 8 or np.percentile([abs(b - t).min() for t in a], 80) > .045:
                continue
            like = _chords(song, src, at + TIMES * r)
            if tonal:
                x.harmony = 0.0 if like > .75 else 1.0 if like < .3 else np.nan
        if kind == "late":
            beat = float(np.median(np.diff(song.beats))) if len(song.beats) > 8 else .5
            at = s + rng.choice([-1, 1]) * rng.uniform(.18, .5) * beat
            x.timing, x.harmony = (1.0 if rhythm else np.nan), np.nan
        if kind == "speed":
            rate = r * (1 + rng.choice([-1, 1]) * rng.uniform(.04, .12))
            x.timing, x.harmony = (1.0 if rhythm else np.nan), np.nan
        if "pitch" in kind:
            if not tonal:
                continue
            step = int(rng.choice([-1, 1]) * rng.choice([1, 2, 3, 4, 6]) * 2)
            x.harmony = 1.0
        if np.isnan(x.timing) and np.isnan(x.harmony):
            continue
        for l in x.layers[n:]:
            l.parts, l.pitch = [(0.0, at, rate)], l.pitch + step
        return x
    return fit_example(song, rng, "same") if kind != "same" else x


# ---------- into features ----------

def gather(x: Example, most: int = 8):
    """Bytes to send to the graphics card: two neighbouring frames, their weight, and the gain."""
    a = np.zeros((most, ROWS, T), np.uint8)
    b = np.zeros_like(a)
    w = np.zeros((most, T), np.float32)
    g = np.full((most, T), -200, np.float32)
    for i, l in enumerate(x.layers[:most]):
        f = np.clip(l.source() * FPS, 0, x.song.bytes.shape[2] - 2)
        k = f.astype(int)
        rows = x.song.bytes[l.stem, PAD - l.pitch:PAD - l.pitch + ROWS]
        a[i], b[i], w[i], g[i] = rows[:, k], rows[:, k + 1], f - k, l.gain
    return a, b, w, g
