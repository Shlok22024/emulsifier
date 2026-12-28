"""Reading, writing and measuring audio. Arrays are float32, shape (2, samples), 44.1 kHz."""

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import lfilter

SR = 44100


def load(path) -> np.ndarray:
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError as e:
        raise ValueError(f"Cannot read {Path(path).name}. Use FLAC, MP3, WAV or OGG. ({e})") from e
    if len(x) == 0:
        raise ValueError(f"{Path(path).name} contains no audio.")
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    x = x[:, :2] if x.shape[1] >= 2 else np.repeat(x, 2, axis=1)
    return np.ascontiguousarray(x.T, dtype=np.float32)


def save(path, x: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.T, SR, subtype="PCM_24", format="FLAC")


def loudness(x: np.ndarray) -> float:
    """Integrated loudness in LUFS (ITU-R BS.1770, 44.1 kHz filter coefficients)."""
    y = lfilter([1.5308412300498355, -2.6509799951536985, 1.1690790799210682],
                [1.0, -1.6636551132560204, 0.7125954280732254], x)
    y = lfilter([1.0, -2.0, 1.0], [1.0, -1.9891696736297957, 0.9891990357870394], y)
    hop, size = SR // 10, 4 * SR // 10
    total = np.concatenate([[0.0], np.cumsum((y.astype(np.float64) ** 2).sum(0))])
    starts = np.arange(0, max(1, x.shape[1] - size + 1), hop)
    power = (total[np.minimum(starts + size, len(total) - 1)] - total[starts]) / size + 1e-12
    level = -0.691 + 10 * np.log10(power)
    kept = power[level > -70]
    if len(kept) == 0:
        return -70.0
    gate = -0.691 + 10 * np.log10(kept.mean()) - 10
    kept = power[(level > -70) & (level > gate)]
    return float(-0.691 + 10 * np.log10(kept.mean()))
