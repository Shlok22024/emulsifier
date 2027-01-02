"""python -m emulsifier SONG_A SONG_B [--versions N]"""

import argparse
import re
import sys
import time
from pathlib import Path

import soundfile as sf

from .analysis import ROOT, Song, analyse
from .audio import SR
from .cinematic import Scene
from .library import add_mix
from .planner import ECHO, Found, blend, nearest_bar, search, slides
from .render import blend_voices, render


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def seconds(text: str) -> float:
    """'1:07.5' -> 67.5"""
    m, _, s = text.rpartition(":")
    return int(m or 0) * 60 + float(s)


def short_title(name: str) -> str:
    """'05 Beat It' -> 'Beat It', 'Don Miguelo - Y que Fue_ (Some Edit)' -> 'Y Que Fue'."""
    title = re.sub(r"[(\[{].*", "", name)                       # (Remastered), [Official Video]
    title = re.sub(r"^\s*(\d{1,2}-\d\d|0\d|\d{1,3}\s*[-.])\s+(?=\S)", "", title)   # track number
    title = title.split(" - ")[-1] if title.split(" - ")[-1].strip() else title
    title = re.sub(r'[_<>:"/\\|?*]+', " ", title)
    title = " ".join(w[:1].upper() + w[1:] for w in title.split()).strip(" .-")
    return title[:40].strip() or name[:40].strip()


def song_name(path: Path) -> str:
    """The title stored in the file, which has no track number. Otherwise the file name."""
    try:
        with sf.SoundFile(path) as f:
            return f.title.strip() or path.stem
    except (sf.LibsndfileError, UnicodeDecodeError):
        return path.stem


def scene_report(a: Song, b: Song, p: Scene, mix) -> str:
    lines = [f"{short_title(a.name)}: plays {clock(p.start)}-{clock(p.chord)}",
             f"{short_title(b.name)}: enters at {clock(p.entry)}, plays until {clock(p.end)}", "",
             f"Transition: {p.kind}{' after a small figure' if p.figure else ''}, at {clock(mix.start)}-{clock(mix.end)}",
             f"Mix length: {clock(mix.audio.shape[1] / SR)}", f"Notes in common: {p.match * 100:.0f}%"]
    if p.loose:
        lines.append("Note: found with looser limits, so the notes agree less than usual.")
    return "\n".join(lines + [f"Engine rating: {p.score:.2f}", ""])


def report(a: Song, b: Song, p, mix) -> str:
    if isinstance(p, Scene):
        return scene_report(a, b, p, mix)
    start = 0.0 if p.a_in == 0 else a.bar_time(p.a_in)
    lines = [f"{short_title(a.name)}: {a.bpm:.1f} BPM, plays {clock(start)}-{clock(a.bar_time(p.a_exit))}",
             f"{short_title(b.name)}: {b.bpm:.1f} BPM, lands at {clock(b.bar_time(p.b_land))}, "
             f"plays until {clock(b.bar_time(p.b_out))}", "",
             f"Transition: {p.kind}, at {clock(mix.start)}-{clock(mix.end)}",
             f"Mix length: {clock(mix.audio.shape[1] / SR)}"]
    if p.kind != ECHO:
        lines += [f"Tempo change: {p.stretch * 100:+.1f}%", f"Notes would clash: {'yes' if p.notes_clash else 'no'}"]
    return "\n".join(lines + [f"Engine rating: {p.score:.2f}", ""])


def no_match(a: Song, b: Song, found: Found) -> str:
    """What the user is told as the very last resort."""
    names = short_title(a.name), short_title(b.name)
    text = (f"No suitable transition exists from {names[0]} to {names[1]}: after searching both songs completely, "
            f"no two places share enough notes ({found.plans[0].match * 100:.0f}% at best). This is the closest attempt.")
    return text + (f" {names[1]} into {names[0]} does work, so try the other order." if found.other_way else "")


def main() -> int:
    ap = argparse.ArgumentParser(prog="emulsifier", description="Mix song A into song B.")
    ap.add_argument("song_a", type=Path)
    ap.add_argument("song_b", type=Path)
    ap.add_argument("--versions", type=int, default=1, help="how many different transitions to make")
    ap.add_argument("--out", type=Path, default=ROOT / "output")
    ap.add_argument("--can-cut", action="store_true", help="song A does not need its beginning")
    ap.add_argument("--slide", action="store_true", help="make one tempo slide instead, for songs far apart in tempo")
    ap.add_argument("--start", help="with --slide: where song A starts, e.g. 1:07 (nearest bar)")
    ap.add_argument("--blend", nargs=4, metavar=("START", "MEET", "LAND", "END"),
                    help="make one melodic blend: play A from START, and bring in B's LAND on A's MEET, until B's END")
    ap.add_argument("--bars", nargs=2, type=int, default=(4, 4), metavar=("BEFORE", "AFTER"),
                    help="with --blend: length of the blend before and after B lands")
    args = ap.parse_args()
    began = time.time()
    try:
        for path in (args.song_a, args.song_b):
            if not path.is_file():
                raise ValueError(f"File not found: {path}")
        a, b = analyse(args.song_a), analyse(args.song_b)
        a.name, b.name = song_name(args.song_a), song_name(args.song_b)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    warning = ""
    base = f"{short_title(a.name)} x {short_title(b.name)}"
    if args.slide:
        start = None
        if args.start:
            start = nearest_bar(a, seconds(args.start))
        plans = slides(a, b, start)[:1]
        if not plans:
            print("No part of song A has drums strong enough for a tempo slide.", file=sys.stderr)
            return 1
    elif args.blend:
        try:
            plans = [blend(a, b, *map(seconds, args.blend), *args.bars)]
            blend_voices(a, b, plans[0])
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    else:
        found = search(a, b, args.versions, args.can_cut)
        plans = found.plans
        if not found.sure:
            warning = no_match(a, b, found)
            print(f"\n{warning}")
    for plan in plans:
        mix = render(a, b, plan)
        text = report(a, b, plan, mix)
        if warning:
            text = f"{warning}\n\n{text}"
        target = add_mix(args.out, base, mix.audio, plan.kind, clock(mix.audio.shape[1] / SR), text)
        print(f"\n{target}\n{text}")
    print(f"Done in {time.time() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
