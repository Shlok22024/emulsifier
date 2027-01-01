"""Builds output/Orb preview.html: the orb, playing real mixes, in one file that works offline.

The result contains music, so it stays in output/ and is never committed or uploaded.
Usage: engine/.venv/Scripts/python preview/build.py
"""

import base64
import colorsys
import io
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MIXES = [("Beat It", "Y Que Fue", 1), ("Niggas In Paris", "The Real Slim Shady", 1)]
SONGS = {"Beat It": "*Beat It*", "Y Que Fue": "*Y que Fue*", "Niggas In Paris": "*Paris*",
         "The Real Slim Shady": "*Slim Shady*"}


def vivid_colours(path: Path) -> list:
    """(share of the cover, hue 0..1, saturation), strongest first. Black, white and grey are ignored."""
    data = path.read_bytes()[:4_000_000]
    for mark in (b"\xff\xd8\xff", b"\x89PNG"):
        i = data.find(mark)
        if i >= 0:
            try:
                image = Image.open(io.BytesIO(data[i:])).convert("RGB").resize((200, 200))
                break
            except OSError:
                pass
    else:
        return []
    h, s, v = np.asarray(image.convert("HSV")).reshape(-1, 3).T / 255
    strong = (s > 0.35) & (v > 0.3)
    found = []
    for k in range(12):
        m = strong & ((h * 12 + 0.5).astype(int) % 12 == k)
        if m.mean() > 0.003:
            angle = np.angle(np.exp(2j * np.pi * h[m]).mean()) / (2 * np.pi) % 1
            found.append((float(m.mean()), float(angle), float(s[m].mean())))
    return sorted(found, reverse=True)


def pair(a: list, b: list) -> list:
    """One clearly different colour per song, brightened for a dark screen."""
    a, b = a or [(0, 0.72, 0.6)], b or [(0, 0.48, 0.6)]
    gap = lambda x, y: min(abs(x[1] - y[1]), 1 - abs(x[1] - y[1]))
    options = [(x[0] / a[0][0] if a[0][0] else 1, y[0] / b[0][0] if b[0][0] else 1, x, y) for x in a for y in b]
    apart = [o for o in options if gap(o[2], o[3]) >= 0.12]
    if apart:
        x, y = max(apart, key=lambda o: o[0] + o[1])[2:]
    else:
        x, y = a[0], (0, (a[0][1] + 0.4) % 1, 0.6)
    return ["#%02x%02x%02x" % tuple(round(255 * c) for c in colorsys.hsv_to_rgb(z[1], max(0.62, z[2]), 0.95))
            for z in (x, y)]


def seconds(text: str) -> int:
    m, s = text.split(":")
    return int(m) * 60 + int(s)


def main():
    out = []
    for a, b, version in MIXES:
        base = f"{a} x {b}"
        folder = ROOT / "output" / base
        notes = (folder / "Notes.txt").read_text(encoding="utf-8-sig").split(f"== V{version} ==")[1].split("\n== ")[0]
        style, start, end = re.search(r"Transition: (.+?), at (\d+:\d+)-(\d+:\d+)", notes).groups()
        x, rate = sf.read(folder / f"{base} - V{version}.flac", dtype="float32")
        mp3 = io.BytesIO()
        sf.write(mp3, x, rate, format="MP3")
        covers = [vivid_colours(next((ROOT / "songs").glob(SONGS[s]))) for s in (a, b)]
        out.append(dict(a=a, b=b, style=style, start=seconds(start), end=seconds(end), length=len(x) / rate,
                        colours=pair(*covers), audio=base64.b64encode(mp3.getvalue()).decode()))
        print(base, style, start, end, out[-1]["colours"], f"{len(mp3.getvalue()) / 1e6:.1f} MB")
        for s, c in zip((a, b), covers):
            print("   ", s, [(f"{p:.1%}", round(h * 360)) for p, h, _ in c])
    page = (ROOT / "preview" / "orb.html").read_text(encoding="utf-8")
    target = ROOT / "output" / "Orb preview.html"
    target.write_text(page.replace("/*MIXES*/", "const MIXES = " + json.dumps(out) + ";"), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
