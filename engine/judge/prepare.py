"""Prepares training songs: python -m judge.prepare hidden 0 1 2"""

import sys
import time

import numpy as np

from emulsifier.analysis import CACHE, hear
from emulsifier.audio import load

from .features import song_features
from .songs import TRAINING, members

HEARD = CACHE / "judge"


def file_for(name: str):
    return HEARD / (name.replace("/", "__") + ".npz")


def prepare(name: str) -> None:
    out = file_for(name)
    if out.exists():
        return
    mix = load(TRAINING / name)
    beats, down, stems = hear(TRAINING / name, mix)
    heard, reference = song_features(mix, stems)
    HEARD.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part.npz")
    np.savez(part, heard=heard, reference=reference, beats=beats, down=down)
    part.replace(out)


if __name__ == "__main__":
    todo = [n for w in sys.argv[1:] for n in members(w if w == "hidden" else int(w))]
    start, failed = time.time(), 0
    for i, name in enumerate(todo, 1):
        try:
            prepare(name)
        except Exception as e:
            failed += 1
            print(f"FAILED {name}: {e!r}", flush=True)
        print(f"{i}/{len(todo)} {(time.time() - start) / 60:.1f} min {name[:60]}", flush=True)
    print(f"done, {failed} failed")
