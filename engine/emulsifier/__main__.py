"""python -m emulsifier SONG_A SONG_B [--versions N]"""

import argparse
import sys
import time
from pathlib import Path

from .analysis import ROOT, Song, analyse
from .audio import save
from .planner import ECHO, choose
from .render import render


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def report(a: Song, b: Song, p, mix) -> str:
    def about(s, label):
        lo, hi = (clock(s.bar_time(i)) for i in s.peak)
        return f"{label}: {s.name}\n   {s.bpm:.1f} BPM, roughly {s.key}, main peak guessed at {lo}-{hi}"

    lines = [about(a, "A"), about(b, "B"), "", f"Transition: {p.kind}",
             f"In the mix: {clock(mix.start)}-{clock(mix.end)} of {clock(mix.audio.shape[1] / 44100)}",
             f"A leaves at: {clock(a.bar_time(p.a_start))} of {clock(a.duration)}",
             f"B enters at: {clock(b.bar_time(p.b_start))} of {clock(b.duration)}"]
    if p.kind != ECHO:
        lines += [f"Length: {p.b_bars} bars", f"A's speed change: {p.stretch * 100:+.1f}%",
                  f"A's pitch change: {p.semitones:+.2f} semitones", f"Key match: {p.key_match:.2f} (1 is perfect)"]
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
    for n, plan in enumerate(choose(a, b, args.versions), 1):
        mix = render(a, b, plan)
        target = args.out / f"{a.name[:60]} x {b.name[:60]} v{n} ({plan.kind}).flac"
        save(target, mix.audio)
        text = report(a, b, plan, mix)
        target.with_suffix(".txt").write_text(text, encoding="utf-8")
        print(f"\n{target}\n{text}")
    print(f"Done in {time.time() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
