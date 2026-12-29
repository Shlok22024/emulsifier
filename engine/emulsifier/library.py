"""The output folder: one folder per combination, with notes, plus an overview of everything.

Notes.txt is safe to edit by hand. The engine only ever adds new mixes to it.
"""

import re
from pathlib import Path

from .audio import save

FIELDS = ("Style", "Length", "Status", "Score")


def next_version(folder: Path, base: str) -> int:
    """The next free number, so a mix is never overwritten."""
    pattern = re.compile(re.escape(base) + r" - V(\d+)\b.*")
    used = [int(m[1]) for f in folder.rglob("*.flac") if (m := pattern.fullmatch(f.stem))]
    used += [int(v) for v in read_notes(folder)]
    return max(used, default=0) + 1


def read_notes(folder: Path) -> dict:
    """{version: {field: value}} from Notes.txt."""
    path = folder / "Notes.txt"
    if not path.exists():
        return {}
    parts = re.split(r"^== V(\d+) ==\s*$", path.read_text(encoding="utf-8-sig"), flags=re.M)
    return {version: {f: m[1].strip() if (m := re.search(rf"^{f}:(.*)$", body, re.M)) else "" for f in FIELDS}
            for version, body in zip(parts[1::2], parts[2::2])}


def add_note(folder: Path, base: str, version: int, style: str, length: str, details: str,
             status="To review", score="", feedback="") -> None:
    path = folder / "Notes.txt"
    text = path.read_text(encoding="utf-8-sig") if path.exists() else f"{base}\n\nNeeds its beginning: not decided\n"
    text = text.rstrip() + (f"\n\n== V{version} ==\nStyle: {style}\nLength: {length}\nStatus: {status}\n"
                            f"Score: {score}\nFeedback: {feedback}\n\n{details.strip()}\n")
    path.write_text(text, encoding="utf-8")


def add_mix(output: Path, base: str, audio, style: str, length: str, details: str) -> Path:
    folder = output / base
    folder.mkdir(parents=True, exist_ok=True)
    version = next_version(folder, base)
    target = folder / f"{base} - V{version}.flac"
    save(target, audio)
    add_note(folder, base, version, style, length, details)
    write_overview(output)
    return target


def write_overview(output: Path) -> None:
    lines = ["Every combination. Scores and feedback are in each folder's Notes.txt.", ""]
    for folder in sorted(f for f in output.iterdir() if (f / "Notes.txt").exists()):
        lines.append(folder.name)
        for version, n in read_notes(folder).items():
            lines.append(f"   V{version}  {n['Style']:<18}{n['Length']:<7}{n['Status']:<12}{n['Score']}".rstrip())
        lines.append("")
    (output / "Overview.txt").write_text("\n".join(lines), encoding="utf-8")
