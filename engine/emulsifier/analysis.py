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


def build_bars(beats: np.ndarray, downbeat_times: np.ndarray):
    """Return (downbeat indices, meter), filling missed downbeats."""
    if len(downbeat_times) >= 2:
        idx = np.unique(np.abs(beats[None] - downbeat_times[:, None]).argmin(1))
        counts = Counter(int(d) for d in np.diff(idx) if 2 <= d <= 7)
        meter = counts.most_common(1)[0][0] if counts else 4
    else:
        idx, meter = np.array([0]), 4
    out = [int(idx[0])]
    for d in idx[1:]:
        gap = int(d) - out[-1]
        if gap % meter == 0:
            out.extend(range(out[-1] + meter, int(d), meter))
        out.append(int(d))
    while out[0] - meter >= 0:
        out.insert(0, out[0] - meter)
    while out[-1] + meter < len(beats):
        out.append(out[-1] + meter)
    return np.array(out), meter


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
    song.phrase = int(np.argmax([(song.novelty + 2 * song.arrival)[r::8].sum() for r in range(8)]))
    song.onsets = count_onsets(song.stems["other"], times)
    return song


def analyse(path) -> Song:
    path = Path(path)
    mix = load(path)
    if mix.shape[1] < 30 * SR:
        raise ValueError(f"{path.name} is shorter than 30 seconds.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cached = CACHE / f"{digest}.npz"
    if cached.exists():
        with np.load(cached) as f:
            raw, down = f["beats"], f["downbeats"]
            stems = {n: f[n].astype(np.float32) / 16384 for n in STEMS}
    else:
        raw, down = detect_beats(mix)
        stems = separate(mix)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cached, beats=raw, downbeats=down,
                 **{n: np.clip(s * 16384, -32768, 32767).astype(np.int16) for n, s in stems.items()})
    if len(raw) < 32:
        raise ValueError(f"No steady beat found in {path.name}.")
    beats = align_to_drums(smooth_grid(fill_gaps(raw)), stems["drums"])
    downbeats, meter = build_bars(beats, down)
    if len(downbeats) < 9:
        raise ValueError(f"Too few bars found in {path.name}.")
    return describe(path.stem, mix, stems, beats, downbeats, meter)
