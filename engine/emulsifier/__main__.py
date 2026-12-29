"""python -m emulsifier SONG_A SONG_B [--versions N]"""

import argparse
import re
import sys
import time
from pathlib import Path

from .analysis import ROOT, Song, analyse
from .audio import SR, save
from .planner import ECHO, choose
from .render import render


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def short_title(name: str) -> str:
    """'05 Beat It' -> 'Beat It', 'Don Miguelo - Y que Fue_ (Some Edit)' -> 'Y Que Fue'."""
    title = re.sub(r"[(\[{].*", "", name)                       # (Remastered), [Official Video]
    title = re.sub(r"^\s*(0\d|\d{1,3}\s*[-.])\s+(?=\S)", "", title)   # track number
    title = title.split(" - ")[-1] if title.split(" - ")[-1].strip() else title
    title = re.sub(r'[_<>:"/\\|?*]+', " ", title)
    title = " ".join(w[:1].upper() + w[1:] for w in title.split()).strip(" .-")
    return title[:40].strip() or name[:40].strip()


def next_version(folder: Path, base: str) -> int:
    """Never overwrite a mix that may still be under review."""
    used = [int(m[1]) for f in folder.glob("*.flac") if (m := re.fullmatch(re.escape(base) + r" - V(\d+)", f.stem))]
    return max(used, default=0) + 1


def report(a: Song, b: Song, p, mix) -> str:
    start = 0.0 if p.a_in == 0 else a.bar_time(p.a_in)
    lines = [f"{short_title(a.name)}: {a.bpm:.1f} BPM, plays {clock(start)}-{clock(a.bar_time(p.a_exit))}",
             f"{short_title(b.name)}: {b.bpm:.1f} BPM, lands at {clock(b.bar_time(p.b_land))}, "
             f"plays until {clock(b.bar_time(p.b_out))}", "",
             f"Transition: {p.kind}, at {clock(mix.start)}-{clock(mix.end)}",
             f"Mix length: {clock(mix.audio.shape[1] / SR)}"]
    if p.kind != ECHO:
        lines += [f"Tempo change: {p.stretch * 100:+.1f}%", f"Notes would clash: {'yes' if p.notes_clash else 'no'}"]
    return "\n".join(lines + [f"Score: {p.score:.2f}", ""])


def main() -> int:
    ap = argparse.ArgumentParser(prog="emulsifier", description="Mix song A into song B.")
    ap.add_argument("song_a", type=Path)
    ap.add_argument("song_b", type=Path)
    ap.add_argument("--versions", type=int, default=1, help="how many different transitions to make")
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    args = ap.parse_args()
    began = time.time()
    try:
        for path in (args.song_a, args.song_b):
            if not path.is_file():
                raise ValueError(f"File not found: {path}")
        a, b = analyse(args.song_a), analyse(args.song_b)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    base = f"{short_title(a.name)} x {short_title(b.name)}"
    first = next_version(args.out, base)
    for n, plan in enumerate(choose(a, b, args.versions), first):
        mix = render(a, b, plan)
        target = args.out / f"{base} - V{n}.flac"
        save(target, mix.audio)
        text = report(a, b, plan, mix)
        target.with_suffix(".txt").write_text(text, encoding="utf-8")
        print(f"\n{target}\n{text}")
    print(f"Done in {time.time() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
