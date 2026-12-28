# Emulsifier

Two songs in, one DJ-style transition out. Runs offline and free.

**Status:** PC engine works on generated audio. Real-song listening tests are next.

| Folder | Purpose |
|---|---|
| `songs/` | Put test songs here (FLAC, MP3, WAV). The engine only reads them. |
| `output/` | Finished mixes and their reports |
| `engine/` | PC engine and its tests |
| `models/` | Downloaded audio models |
| `android/` | The app, from phase 3 |
| `docs/` | [Plan](docs/PLAN.md) and [decisions](docs/DECISIONS.md) |

## Mix two songs

From the `engine` folder:

```powershell
.venv\Scripts\python -m emulsifier "..\songs\First.flac" "..\songs\Second.flac" --versions 3
```

Each version is a FLAC in `output/`, with a text file saying what was chosen.
The first run of a song is slower. Its analysis is then kept in `engine/.cache` (about 170 MB for a 4-minute song, safe to delete).

## Setup on another PC

1. In `engine/`, create a Python 3.12 environment and run `pip install -r requirements.txt`.
2. Save [the HTDemucs model](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th) in `models/htdemucs/`.
3. Save [the Beat This! model](https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt) in `models/beat_this/`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```
