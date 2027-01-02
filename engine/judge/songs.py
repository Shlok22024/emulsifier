"""Which training songs are hidden for testing, and which batch each of the others belongs to."""

import json
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
SPLIT = TRAINING / "split.json"            # private: never committed
GROUPS = ("old bollywood", "new bollywood", "western")
AUDIO = {".flac", ".mp3", ".wav", ".ogg"}
HIDDEN = 10                                # songs hidden from every group
NAMELESS = 7                               # of those, at most this many without an artist (mostly YouTube)
PER_BATCH = 10                             # songs from every group in a batch
UNHEARD = ("Laufey", "Maroon 5")           # hidden completely: voices the judge never trains on
# Songs that are in the folders more than once, or share a recording. Never hidden.
REPEATED = ("Badtameez Dil", "Dilli Wali", "Dilliwaali", "Ghagra", "Dekho Nashe", "Mujh Pe Toh",
            "Race Is On", "Race Saanson", "Life In Technicolor", "The Escapist",
            "Remix", "Mix)", "MIX")


def artist(path: Path) -> str:
    with sf.SoundFile(str(path)) as f:
        name = f.copy_metadata().get("artist", "")
    for cut in (" feat", ",", " &"):
        name = name.split(cut)[0]
    return name.strip()


def choose(files: dict, artists: dict, seed: int = 1) -> dict:
    """{group: [paths]} -> {path: "hidden" or batch number}."""
    rng, chosen = random.Random(seed), {}
    for group, paths in files.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        hidden = [p for p in paths if artists.get(p) in UNHEARD]
        free = [p for p in paths if p not in hidden and not any(r in Path(p).name for r in REPEATED)]
        seen = {artists.get(p) or p for p in hidden}       # an unknown artist counts as a new one
        while len(hidden) < HIDDEN:        # as many different artists as possible
            if sum(not artists.get(p) for p in hidden) >= NAMELESS:
                free = [p for p in free if artists.get(p)] or free
            p = next((p for p in free if (artists.get(p) or p) not in seen), free[0])
            free.remove(p)
            hidden.append(p)
            seen.add(artists.get(p) or p)
        chosen.update({p: "hidden" for p in hidden})
        by_artist = defaultdict(list)
        for p in paths:
            if p not in hidden:
                by_artist[artists.get(p) or "unknown"].append(p)
        rest = [p for a in sorted(by_artist) for p in by_artist[a]]
        batches = max(1, len(rest) // PER_BATCH)
        for i, p in enumerate(rest):       # dealt like cards: every batch gets a share of every artist
            chosen[p] = i % batches
    return chosen


def split() -> dict:
    """Made once, then locked, so that a hidden song can never slip into training."""
    if not SPLIT.exists():
        files = {g: [f"{g}/{p.name}" for p in (TRAINING / g).iterdir() if p.suffix.lower() in AUDIO]
                 for g in GROUPS}
        artists = {p: artist(TRAINING / p) for l in files.values() for p in l}
        SPLIT.write_text(json.dumps(choose(files, artists), ensure_ascii=False, indent=1), encoding="utf-8")
    return json.loads(SPLIT.read_text(encoding="utf-8"))


def members(which) -> list:
    return sorted(p for p, s in split().items() if s == which)
