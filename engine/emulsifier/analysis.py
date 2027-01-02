"""Turns an audio file into a Song: stems, beat grid, key, vocals, energy and its peak."""

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import SR, load, loudness

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
CACHE = ROOT / "engine" / ".cache"
PEAK_MARGIN = -0.55      # how close to the best section another must score to count as a peak
MAX_BPM = 165            # faster than this is counted at half speed
COUNT_SHIFT = 16         # evidence, in downbeats, needed to believe a bar was cut short
STEMS = ("drums", "bass", "other", "vocals")

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


@dataclass
class Song:
    name: str
    mix: np.ndarray
    stems: dict
    beats: np.ndarray                  # seconds
    downbeats: np.ndarray              # indices into beats; bar i runs downbeats[i]..downbeats[i+1]
    meter: int
    lufs: float = 0.0
    regular: np.ndarray = field(default=None)      # per bar: has exactly `meter` beats
    level: np.ndarray = field(default=None)        # per bar: loudness in dB
    vocal: np.ndarray = field(default=None)        # per bar: share of beats with vocals
    vocal_beat: np.ndarray = field(default=None)   # per beat: vocals present
    beat_level: np.ndarray = field(default=None)   # per beat: loudness in dB
    drive: np.ndarray = field(default=None)        # per bar: drums or bass clearly present
    harmony: np.ndarray = field(default=None)      # per bar: 12 pitch classes, bass + other
    novelty: np.ndarray = field(default=None)      # per bar: 0..1, a new section starts here
    tuning: float = 0.0                            # semitones above or below A = 440 Hz
    arrival: np.ndarray = field(default=None)      # per bar: 0..1, the band lands here
    onsets: np.ndarray = field(default=None)       # per bar: notes started by "other"
    phrase: int = 0                                # 8-bar phrases start at this bar, modulo 8
    peaks: list = field(default_factory=list)      # (first bar, end bar, strength <= 0)
    beatless: bool = False                         # no beat could be found; the bars are only a ruler

    @property
    def bars(self) -> int:
        return len(self.downbeats) - 1

    @property
    def duration(self) -> float:
        return self.mix.shape[1] / SR

    def bar_time(self, i: int) -> float:
        return float(self.beats[self.downbeats[i]])

    @property
    def bpm(self) -> float:
        return float(60 / np.median(np.diff(self.beats)))

    @property
    def key(self) -> str:
        k = int(np.argmax(key_scores(self.harmony.sum(0))))
        return f"{NOTES[k % 12]} {'major' if k < 12 else 'minor'}"


def key_scores(chroma: np.ndarray) -> np.ndarray:
    """Correlation of (..., 12) chroma with the 24 keys: 12 major, then 12 minor."""
    profiles = np.array([np.roll(p, k) for p in (MAJOR, MINOR) for k in range(12)])
    profiles = profiles - profiles.mean(1, keepdims=True)
    profiles /= np.linalg.norm(profiles, axis=1, keepdims=True)
    c = chroma - chroma.mean(-1, keepdims=True)
    return (c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-9)) @ profiles.T


# ---------- models ----------

def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def detect_beats(mix: np.ndarray):
    from beat_this.inference import Audio2Beats
    model = Audio2Beats(str(MODELS / "beat_this" / "final0.ckpt"), device=_device())
    beats, downbeats = model(mix.T, SR)
    return np.asarray(beats, float), np.asarray(downbeats, float)


def separate(mix: np.ndarray) -> dict:
    import torch
    from demucs.apply import apply_model
    from demucs.repo import LocalRepo
    model = LocalRepo(MODELS / "htdemucs").get_model("955717e8").eval()
    x = torch.from_numpy(mix)
    mean, std = x.mean(), x.std() + 1e-8
    with torch.inference_mode():
        y = apply_model(model, ((x - mean) / std)[None], device=_device(), split=True, overlap=0.25)[0]
    y = (y * std + mean).cpu().numpy()
    return {name: y[model.sources.index(name)] for name in STEMS}


# ---------- beat grid ----------

def fill_gaps(beats: np.ndarray) -> np.ndarray:
    """Insert beats where the tracker skipped some, e.g. in a quiet breakdown."""
    out = [beats[0]]
    for i in range(1, len(beats)):
        near = np.diff(beats[max(0, i - 9):i + 9])
        step = np.median(near)
        gap = beats[i] - out[-1]
        n = int(round(gap / step))
        if n >= 2 and abs(gap / n - step) < 0.12 * step:
            out.extend(out[-1] + gap * np.arange(1, n) / n)
        out.append(beats[i])
    return np.array(out)


def smooth_grid(beats: np.ndarray, half: int = 8) -> np.ndarray:
    """The tracker is quantised to 20 ms. A local line fit removes that but follows real drift."""
    out = beats.copy()
    for i in range(len(beats)):
        lo, hi = max(0, i - half), min(len(beats), i + half + 1)
        if hi - lo < 5:
            continue
        k = np.arange(lo, hi)
        fit = np.polyval(np.polyfit(k - i, beats[lo:hi], 1), 0)
        if abs(fit - beats[i]) < 0.025:
            out[i] = fit
    return out


def align_to_drums(beats: np.ndarray, drums: np.ndarray, reach: float = 0.035) -> np.ndarray:
    """Shift the grid locally so beats sit on the real drum hits."""
    hop = 64
    mono = drums.mean(0)
    n = len(mono) // hop
    if n < 10:
        return beats
    env = np.sqrt((mono[:n * hop].reshape(n, hop) ** 2).mean(1))
    rise = np.maximum(0, env[3:] - env[:-3])
    floor = 0.15 * np.percentile(rise, 99)
    w = int(reach * SR / hop)
    offsets = np.full(len(beats), np.nan)
    for i, b in enumerate(beats):
        c = int(b * SR / hop) - 2
        lo, hi = max(0, c - w), min(len(rise), c + w + 1)
        if hi - lo > 2 and rise[lo:hi].max() > floor:
            offsets[i] = (lo + int(np.argmax(rise[lo:hi])) - c) * hop / SR
    out = beats.copy()
    for i in range(len(beats)):
        near = offsets[max(0, i - 16):i + 17]
        near = near[~np.isnan(near)]
        if len(near) >= 6:
            out[i] += np.median(near)
    return out


def steady_tempo(beats: np.ndarray) -> np.ndarray:
    """Count the whole song one way. The tracker may switch between, say, 70 and 140 BPM."""
    steps = np.diff(beats)
    order = np.argsort(steps)
    main = steps[order][np.searchsorted(np.cumsum(steps[order]), steps.sum() / 2)]    # median by time
    is_fast, is_slow = np.abs(steps / main - 0.5) < 0.08, np.abs(steps / main - 2) < 0.2
    if not is_fast.any() and not is_slow.any():
        return beats
    fine = main / 2 if is_fast.any() else main
    parts = np.maximum(1, np.round(steps / fine).astype(int))
    grid = np.concatenate([b + step * np.arange(n) / n for b, step, n in zip(beats, steps, parts)] + [beats[-1:]])
    if 60 / fine <= MAX_BPM:
        return grid
    # Too fast to be the pulse: keep every second beat, on the side most original beats were on.
    at = np.concatenate([[0], np.cumsum(parts)])[:-1][~is_fast]
    return grid[int((at % 2).mean() > 0.5)::2]


def build_bars(beats: np.ndarray, downbeat_times: np.ndarray):
    """Return (downbeat indices, meter). Stray or missed downbeats do not break the count;
    it only shifts where the song really gains or drops beats."""
    if len(downbeat_times) < 2:
        return np.arange(0, len(beats), 4), 4
    idx = np.unique(np.abs(beats[None] - downbeat_times[:, None]).argmin(1))
    counts = Counter(int(d) for d in np.diff(idx) if 2 <= d <= 7)
    meter = max(counts, key=lambda d: d * counts[d]) if counts else 4
    # Best path through "which beat of the bar is this", where changing the count costs something.
    marked = np.zeros(len(beats), bool)
    marked[idx] = True
    score, back = np.zeros(meter), np.zeros((len(beats), meter), int)
    for i in range(len(beats)):
        if i:
            stay, jump = np.roll(score, 1), int(score.argmax())
            moved = score[jump] - COUNT_SHIFT > stay
            back[i] = np.where(moved, jump, np.arange(-1, meter - 1) % meter)
            score = np.where(moved, score[jump] - COUNT_SHIFT, stay)
        if marked[i]:
            score = score + np.where(np.arange(meter) == 0, 1.0, -1.0)
    place = np.zeros(len(beats), int)
    place[-1] = score.argmax()
    for i in range(len(beats) - 1, 0, -1):
        place[i - 1] = back[i][place[i]]
    return np.where(place == 0)[0], meter


def click_grid(beats: np.ndarray, raw: np.ndarray, duration: float, down=()) -> np.ndarray:
    """If the song was made to a fixed click, use the click wherever the tracker lost count.

    Only for songs whose grid is clearly uneven or misses the marked downbeats, and only if one
    constant tempo explains the beats.
    """
    steps = np.diff(beats)
    step = np.median(steps)
    down = np.asarray(down, float)
    astray = (np.abs(down[:, None] - beats[None]).min(1) > 0.2 * step).mean() if len(down) else 0
    if (np.abs(steps / step - 1) > 0.08).mean() < 0.05 and astray < 0.15:
        return beats
    raw = np.concatenate([raw, np.repeat(down, 4)])     # downbeats settle which half of the beat is the beat

    def fit(period):
        turn = np.exp(2j * np.pi * raw / period)
        return abs(turn.mean()), np.angle(turn.mean()) / (2 * np.pi) % 1 * period

    # Fine enough that the far end of the song moves by less than 5 ms between tries.
    tries = np.arange(step * 0.985, step * 1.015, 0.005 * step / duration)
    period = max(tries, key=lambda q: fit(q)[0])
    offset = fit(period)[1]
    miss = np.abs((raw - offset + period / 2) % period - period / 2)
    if (miss < 0.045).mean() < 0.75:
        return beats
    return np.arange(offset, duration - 0.01, period)


def recover_start(beats: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """Add beats the tracker missed at the very start, if the music is already playing there."""
    step = float(np.median(np.diff(beats[:17])))
    usual = np.median(_db(_spans(mix, beats)))
    early = []
    at = beats[0] - step
    while at > -0.03 and _db(_spans(mix, np.array([max(at, 0), at + step])))[0] > usual - 12:
        early.insert(0, max(at, 0.0))
        at -= step
    return np.concatenate([early, beats])


def settle_downbeat(beats, downbeats, meter, marked_times, stems) -> np.ndarray:
    """Move every bar line when the tracker was divided and the song's sections say it chose wrong.

    Sections start on a downbeat, so strong changes in the band show where bars begin.
    """
    phase = (np.abs(beats[None] - marked_times[:, None]).argmin(1) - downbeats[0]) % meter
    votes = np.bincount(phase, minlength=meter) / len(phase)
    span = 4 * meter
    if (np.diff(downbeats) != meter).any() or len(beats) < 4 * span or votes[1:].max() < 0.2:
        return downbeats
    band = stems["bass"] + stems["other"]
    chroma, colour = _spectra(band, beats)
    chroma = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    level = [_z(_db(_spans(stems[k], beats) + 1e-5))[:, None] for k in ("drums", "bass", "other")]
    f = np.concatenate(level + [3 * chroma, (colour - colour.mean(0)) / (colour.std(0) + 1e-6) / 3], axis=1)
    change = np.zeros(len(f))
    for i in range(span, len(f) - span):
        change[i] = np.linalg.norm(f[i - span:i].mean(0) - f[i:i + span].mean(0))
    near = [change[max(0, i - 6):i + 7].max() for i in range(len(f))]
    strong = np.flatnonzero((change == near) & (change > 2 * np.median(change[span:-span])))
    proof = np.bincount((strong - downbeats[0]) % meter, weights=change[strong], minlength=meter)
    best = int(proof.argmax())
    if best == 0 or votes[best] < 0.2 or len(strong) < 4 or proof[best] < 2 * proof[0]:
        return downbeats
    return np.arange((downbeats[0] + best) % meter, len(beats), meter)


# ---------- features ----------

def _spans(x: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Mean power of x between consecutive times."""
    total = np.concatenate([[0.0], np.cumsum((x.astype(np.float64) ** 2).mean(0))])
    s = np.clip((times * SR).astype(int), 0, len(total) - 1)
    return (total[s[1:]] - total[s[:-1]]) / np.maximum(1, np.diff(s))


def _db(p):
    return 10 * np.log10(np.asarray(p) + 1e-10)


def find_tuning(x: np.ndarray) -> float:
    """How far the recording sits from A = 440 Hz, in semitones (-0.5..0.5)."""
    size = 16384
    frames = np.lib.stride_tricks.sliding_window_view(x.mean(0), size)[::size]
    total = 0j
    for r in np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)):
        k = np.arange(int(110 * size / SR), int(2000 * size / SR))
        k = k[(r[k] > r[k - 1]) & (r[k] >= r[k + 1]) & (r[k] > 0.05 * r.max())]
        if len(k) == 0:
            continue
        lo, mid, hi = np.log(r[[k - 1, k, k + 1]] + 1e-9)
        exact = k + 0.5 * (lo - hi) / (lo - 2 * mid + hi - 1e-12)
        total += (r[k] * np.exp(2j * np.pi * 12 * np.log2(exact * SR / size / 440))).sum()
    return float(np.angle(total) / (2 * np.pi)) if total else 0.0


def _spectra(x: np.ndarray, times: np.ndarray, tuning: float = 0.0):
    """Per-bar pitch classes and coarse tone colour."""
    size, hop = 8192, 4096
    mono = np.pad(x.mean(0), (size // 2, size))
    frames = np.lib.stride_tricks.sliding_window_view(mono, size)[::hop]
    window = np.hanning(size).astype(np.float32)
    freq = np.fft.rfftfreq(size, 1 / SR)
    tonal = np.where((freq > 110) & (freq < 4000))[0]
    pitch = np.zeros((12, len(tonal)))
    pitch[np.round(12 * np.log2(freq[tonal] / 440) + 9 - tuning).astype(int) % 12, np.arange(len(tonal))] = 1
    edges = np.searchsorted(freq, np.geomspace(50, 14000, 21))
    chroma, colour = [], []
    for i in range(0, len(frames), 512):
        mag = np.abs(np.fft.rfft(frames[i:i + 512] * window, axis=1))
        chroma.append(np.sqrt(mag[:, tonal]) @ pitch.T)
        colour.append(np.log(np.add.reduceat(mag, edges[:-1], axis=1) + 1e-3))
    chroma, colour = np.concatenate(chroma), np.concatenate(colour)
    f = np.clip((times * SR / hop).round().astype(int), 0, len(chroma) - 1)
    pick = [slice(a, max(a + 1, b)) for a, b in zip(f[:-1], f[1:])]
    return np.array([chroma[p].mean(0) for p in pick]), np.array([colour[p].mean(0) for p in pick])


def _z(v):
    return (v - v.mean()) / (v.std() + 1e-6)


def find_peaks(level, vocal, features) -> list:
    """Choruses and drops as (first bar, end bar, strength): loud, sung and repeated. Best guesses."""
    n = len(level)
    w = max(1, min(8, n // 4))
    if n <= 2 * w:
        return [(0, n, 0.0)]
    unit = features - features.mean(0)
    windows = np.array([unit[i:i + w].ravel() for i in range(n - w + 1)])
    windows /= np.linalg.norm(windows, axis=1, keepdims=True) + 1e-9
    sim = windows @ windows.T
    far = np.abs(np.subtract.outer(np.arange(len(sim)), np.arange(len(sim)))) >= w
    repeat = np.array([np.sort(s[m])[-2:].mean() if m.sum() >= 2 else 0 for s, m in zip(sim, far)])
    mean = lambda v: np.convolve(v, np.ones(w) / w, "valid")
    score = _z(mean(level)) + 0.4 * _z(mean(vocal)) + 0.4 * _z(repeat)
    score -= score.max()
    peaks, i = [], 0
    while i < len(score):
        if score[i] < PEAK_MARGIN:
            i += 1
            continue
        j = i
        while j + 1 < len(score) and score[j + 1] >= PEAK_MARGIN:
            j += 1
        # Songs that stay at full energy give one very long run, so split it into 16-bar parts.
        start, end = i, j + w
        while end - start > 24:
            peaks.append((start, start + 16, float(score[start:start + 16 - w + 1].max())))
            start += 16
        peaks.append((start, end, float(score[start:end - w + 1].max())))
        i = j + w
    return peaks


def find_arrivals(stem_level, level) -> np.ndarray:
    """Per bar, 0..1: how much the band lands here, e.g. a beat drop or a riff coming in."""
    active = np.array([np.clip((v - np.percentile(v, 90) + 14) / 10, 0, 1) for v in stem_level]).sum(0)
    out = np.zeros(len(level))
    for i in range(len(level) - 3):
        after, before = active[i:i + 4].mean(), active[max(0, i - 4):i].mean() if i else 0.0
        jump = level[i:i + 4].mean() - level[max(0, i - 4):i].mean() if i else 10.0
        if active[i] >= 1.5 and after >= 1.5:
            size = 0.7 * max(0, after - before) / 3 + 0.3 * np.clip(jump / 8, 0, 1)
            out[i] = size * min(1, active[i] / after)       # a short pickup is not the landing
    # Keep only the bar where it happens, not its neighbours.
    return np.where([v >= out[max(0, i - 2):i + 3].max() for i, v in enumerate(out)], out, 0)


def add_drops(peaks, arrival, level) -> list:
    """Count the 8 bars after a clear bass drop as a peak too. Finds the hook in songs that are
    equally loud throughout. Drops in the first fifth are the song starting, not its hook."""
    usual = np.median(level)
    extra = [(int(i), int(i) + 8, -0.5) for i in np.flatnonzero(arrival >= 0.3)
             if len(level) / 5 <= i <= len(level) - 8 and level[i:i + 8].mean() > usual - 1
             and not any(i < end and first < i + 8 for first, end, _ in peaks)]
    return sorted(peaks + extra)


def count_onsets(x, times) -> np.ndarray:
    """Notes starting per bar. A lone ringing note scores near zero, a riff scores high."""
    hop = 512
    mono = x.mean(0)
    n = len(mono) // hop
    env = np.sqrt((mono[:n * hop].reshape(n, hop) ** 2).mean(1))
    hits = np.append(0, (np.diff(np.log(env + 1e-3)) > 0.25) & (env[1:] > 0.01))
    total = np.concatenate([[0], np.cumsum(hits)])
    f = np.clip((times * SR / hop).astype(int), 0, n)
    return total[f[1:]] - total[f[:-1]]


def describe(name, mix, stems, beats, downbeats, meter) -> Song:
    """Compute everything the planner needs from audio and a beat grid."""
    song = Song(name, mix, dict(stems), beats, downbeats, meter)
    # Put separation leftovers in "other" so the four stems add up to the mix exactly.
    song.stems["other"] = mix - stems["drums"] - stems["bass"] - stems["vocals"]
    song.lufs = loudness(mix)
    times = beats[downbeats]
    song.regular = np.diff(downbeats) == meter

    beat_times = np.append(beats, beats[-1] + np.median(np.diff(beats)))
    voice, whole = _db(_spans(stems["vocals"], beat_times)), _db(_spans(mix, beat_times))
    song.beat_level = whole
    loud_voice = np.percentile(voice, 95)
    song.vocal_beat = (voice > loud_voice - 20) & (voice > whole - 18) & (voice > -55)
    song.vocal = np.array([song.vocal_beat[a:b].mean() for a, b in zip(downbeats[:-1], downbeats[1:])])

    song.level = _db(_spans(mix, times))
    rhythm = _db(_spans(stems["drums"], times) + _spans(stems["bass"], times))
    song.drive = rhythm > max(np.percentile(rhythm, 90) - 14, -50)

    band = stems["bass"] + song.stems["other"]
    song.tuning = find_tuning(band)
    song.harmony, colour = _spectra(band, times, song.tuning)
    chroma = song.harmony / (np.linalg.norm(song.harmony, axis=1, keepdims=True) + 1e-9)
    features = np.concatenate([chroma * 2, (colour - colour.mean(0)) / (colour.std(0) + 1e-6) / 4,
                               _z(song.level)[:, None] / 2], axis=1)
    novelty = np.zeros(song.bars)
    for i in range(1, song.bars):
        novelty[i] = np.linalg.norm(features[max(0, i - 4):i].mean(0) - features[i:i + 4].mean(0))
    song.novelty = novelty / (novelty.max() + 1e-9)
    song.peaks = find_peaks(song.level, song.vocal, features)
    song.arrival = find_arrivals([_db(_spans(song.stems[k], times)) for k in ("drums", "bass", "other")],
                                 song.level)
    song.peaks = add_drops(song.peaks, song.arrival, song.level)
    song.phrase = int(np.argmax([(song.novelty + 2 * song.arrival)[r::8].sum() for r in range(8)]))
    song.onsets = count_onsets(song.stems["other"], times)
    return song


def ruled(name, mix, stems) -> Song:
    """A song without a beat, such as a slow film score. Evenly spaced bars of 2 s only serve as a ruler."""
    beats = np.arange(0, mix.shape[1] / SR - 0.05, 0.5)
    song = describe(name, mix, stems, beats, np.arange(0, len(beats), 4), 4)
    song.beatless = True
    return song


def hear(path, mix):
    """Beats, downbeats and stems from the models, kept in the cache after the first time."""
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cached = CACHE / f"{digest}.npz"
    if cached.exists():
        with np.load(cached) as f:
            return f["beats"], f["downbeats"], {n: f[n].astype(np.float32) / 16384 for n in STEMS}
    raw, down = detect_beats(mix)
    stems = separate(mix)
    CACHE.mkdir(parents=True, exist_ok=True)
    unfinished = CACHE / f"{digest}.part.npz"
    np.savez(unfinished, beats=raw, downbeats=down,
             **{n: np.clip(s * 16384, -32768, 32767).astype(np.int16) for n, s in stems.items()})
    unfinished.replace(cached)
    return raw, down, stems


def analyse(path) -> Song:
    path = Path(path)
    mix = load(path)
    if mix.shape[1] < 30 * SR:
        raise ValueError(f"{path.name} is shorter than 30 seconds.")
    raw, down, stems = hear(path, mix)
    if len(raw) < 32:
        return ruled(path.stem, mix, stems)
    beats = click_grid(steady_tempo(fill_gaps(raw)), raw, mix.shape[1] / SR, down)
    beats = recover_start(smooth_grid(beats), mix)
    beats = align_to_drums(beats, stems["drums"])
    downbeats, meter = build_bars(beats, down)
    if len(down) >= 2:
        downbeats = settle_downbeat(beats, downbeats, meter, down, stems)
    if len(downbeats) < 9:
        return ruled(path.stem, mix, stems)
    return describe(path.stem, mix, stems, beats, downbeats, meter)
