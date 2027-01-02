"""What the judge listens to: the strength of every half semitone, 43 times a second."""

from functools import lru_cache

import numpy as np
import torch

from emulsifier.audio import SR

HOP = 1024
FPS = SR / HOP
PAD = 16                    # spare rows at both ends, so a pitch shift never uncovers an empty edge
ROWS = 168                  # seven octaves, 24 rows each
ALL = ROWS + 2 * PAD
LOWEST = 41.2 * 2 ** (-PAD / 24)
FLOOR, SPAN = -80.0, 100.0  # dB, compared with the average power of the song
STEMS = ("drums", "bass", "other", "vocals")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache
def _bank(size: int):
    """Triangles half a semitone wide, or as wide as this window can resolve."""
    f = np.fft.rfftfreq(size, 1 / SR)
    centre = LOWEST * 2 ** (np.arange(ALL) / 24)
    width = np.maximum(centre * (2 ** (1 / 24) - 1), SR / size)
    w = np.clip(1 - abs(f[None] - centre[:, None]) / width[:, None], 0, None)
    return torch.tensor(w / w.sum(1, keepdims=True), dtype=torch.float32, device=DEVICE), centre


def power(x: np.ndarray) -> torch.Tensor:
    """(2, samples) -> (rows, frames). Long windows for low notes, short ones for high notes."""
    y = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=DEVICE)
    parts = []
    for size, low, high in ((8192, 0, 400), (4096, 400, 1600), (2048, 1600, 1e9)):
        bank, centre = _bank(size)
        rows = np.flatnonzero((centre >= low) & (centre < high))
        win = torch.hann_window(size, device=DEVICE)
        s = torch.stft(y, size, HOP, window=win, center=True, pad_mode="constant", return_complex=True)
        p = (s.real ** 2 + s.imag ** 2).mean(0) / win.pow(2).sum()
        parts.append(bank[rows[0]:rows[-1] + 1] @ p)
    return torch.cat(parts)


def encode(p: torch.Tensor, reference: float) -> np.ndarray:
    db = 10 * torch.log10(p / reference + 1e-12)
    return ((db - FLOOR) / SPAN * 255).clamp(0, 255).round().byte().cpu().numpy()


def song_features(mix: np.ndarray, stems: dict):
    """(4 stems, rows, frames) as bytes, and the reference power."""
    stems = dict(stems, other=mix - stems["drums"] - stems["bass"] - stems["vocals"])
    reference = float(power(mix).mean()) + 1e-12
    return np.stack([encode(power(stems[s]), reference) for s in STEMS]), reference
