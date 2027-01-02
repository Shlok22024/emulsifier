"""Mixes music that has no steady drums or singing, such as film scores and solo piano.

The rules come from hand-made blends that Shlok judged on 2027-01-01 (see docs/DECISIONS.md, D-024):
- Never an echo, never a silence around the handover.
- Best: song A comes to rest on a chord, which rings for about a second longer than written. Then song B's
  theme starts on notes that fit that chord.
- A small repeating figure left over from A is heard once and lands on its home note. B enters on its pulse.
- Good: B starts quietly underneath A's long last chord and grows out of it.
- Fair: B's great entrance replaces A's last hit.
- Best for an orchestra (approved 2027-01-01): A's last great stroke is held for about two beats while B's
  build-up starts on the same low note and climbs into its theme. Or: A comes to rest in a calm passage and B's
  soft theme answers on the same low note, seconds before its own great swell.
- Notes that were struck before B's first note must not ring on into the mix.
- Only one song leads. A is gone within seconds of B's entrance.
- B enters as loud as A ends.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, istft, sosfilt, stft

from .audio import SR, loudness
from .score import Ending, Score, listen

ANSWER, RISE, RESOLVE = "answered chord", "rising underneath", "resolved chord"
BUILD, SWELL = "rising build-up", "calm before the swell"
BIAS = {ANSWER: 0.35, RISE: 0.2, RESOLVE: 0.0, BUILD: 0.35, SWELL: 0.25}
LENGTH = (45, 80, 115)      # shortest, ideal, longest excerpt in seconds
LOOSE_LENGTH = (30, 80, 125)
ALWAYS_LOUD = 100.0         # a big moment longer than this is simply how the song sounds
MAX_TOTAL = 208.0
HOLD = 1.2                  # seconds that the last chord rings before B enters
EARLY = 0.03                # cut this long before a note starts
SAME_BASS = 0.80            # 0..1, for the styles that stand on one low note
LOOSE_MATCH = 0.60          # the least that the second, looser search accepts
GOOD_MATCH = 0.70           # notes in common, 0..1. Below this the report warns.


@dataclass
class Scene:
    kind: str
    start: float            # A plays from here ...
    chord: float            # ... its last chord begins here ...
    cut: float              # ... and it is cut here. All in A's own seconds.
    entry: float            # B's first note, in B's seconds
    end: float              # B stops here
    hold: float             # seconds from A's last chord to B's entry
    match: float            # how well the notes agree, 0..1
    figure: bool = False
    score: float = 0.0
    loose: bool = False     # found only by the second, looser search
    lands: float = 0.0      # B's build-up or calm leads to this moment, in B's seconds


def _inside(s: Score, t0, t1):
    """Silences that will be closed between two times."""
    return [(a, b) for a, b in s.gaps if a > t0 + .5 and b < t1 - .5]


def _seconds(s: Score, t0, t1):
    t1 = min(t1, s.over)                # silence at the end of the file does not count
    return t1 - t0 - sum(b - a for a, b in _inside(s, t0, t1))


def _length(seconds, relaxed=False):
    low, ideal, high = LOOSE_LENGTH if relaxed else LENGTH
    return None if not low <= seconds <= high else -abs(seconds - ideal) / 60


def _excerpt(s: Score, t0, t1, builds=False, hit=False, relaxed=False):
    """How good a stretch is to hear by itself, or None: long enough, with a complete big moment.
    One that begins with a build-up or ends on a great stroke may do so in the middle of a big moment."""
    length = _length(_seconds(s, t0, t1), relaxed)
    swells = [(max(a, t0) if builds or b - a > ALWAYS_LOUD else a, min(b, t1) if hit or b - a > ALWAYS_LOUD else b)
              for a, b in s.swells]
    whole = [b - a for a, b in swells if a >= t0 - 1 and b <= t1 + 2 and b - a > 5]
    if length is None or s.swells and not whole and not relaxed:
        return None
    length -= 0.4 * bool(s.swells and not whole)
    biggest = max((b - a for a, b in s.swells), default=1)
    halting = sum(a > t0 + .5 and b < t1 - .5 for a, b in s.pauses)
    cut_short = any(a + 2 < t1 < b - 2 or a + 2 < t0 < b - 2 for a, b in swells)
    return length + 0.3 * (max(whole) / biggest if whole else 0) - 0.07 * halting - 0.4 * cut_short


def _starts(s: Score, top, can_cut=False) -> list:
    """(seconds, worth) of places to open the mix."""
    first = s.entries[0].time if s.entries else 0.0
    found = [] if top is False else [(0.0 if first > 3 else max(0.0, first - .2), -0.05 if can_cut else 0.25)]
    for e in s.entries if top is not True else []:
        if e.time < s.song.duration / 16 and e.time < 15:
            continue
        opening = s.notes[(s.notes[:, 0] >= e.time) & (s.notes[:, 0] < e.time + 4)]
        # Not a lone note, and not a shock.
        worth = 0.2 * e.flows - 0.3 * (len(opening) < 5) - 0.25 * (e.loud > 3)
        found.append((e.time - EARLY, worth))
    return found


def _ends(s: Score, entry: float, builds=False, relaxed=False):
    """(score, seconds): where B should stop."""
    options = [(min(s.song.duration, s.over + 5), 0.3)]
    for e in s.endings:
        end = min(e.cut, e.chord + 4)
        rests = any(abs(t0 - end) < 2.5 for t0, _ in s.gaps) or e.cut - e.chord > 1.2
        stray = any(t1 < end < t1 + 6 for _, t1 in s.gaps)      # a few notes after a silence are no ending
        if not e.figure:
            options.append((end, 0.2 * rests - 0.3 * stray))
    found = []
    for end, close in options:
        if end > entry and (worth := _excerpt(s, entry, end, builds, relaxed=relaxed)) is not None:
            found.append((worth + close, end))
    return max(found) if found else None


def _rests(s: Score, t0, t1):
    """The chord only sounds on. If A kept striking notes under B, it would be two songs at once."""
    struck = s.notes[(s.notes[:, 0] > t0 + .3) & (s.notes[:, 0] < t1 - .8) & (s.notes[:, 1] > 1.2)]
    return len(struck) < 0.7 * (t1 - t0)


def _last_hit(s: Score, e: Ending):
    """The final loud stroke of A's climax, which B's entrance can replace."""
    hits = [t for t, strength in s.notes if e.chord - 2 < t <= e.chord + .05 and strength > 1.5]
    return hits[-1] if hits and e.loud > 2 else None


def _pulse(s: Score, t):
    """About a second, as whole beats of the song if it has any."""
    if s.song.beatless:
        return HOLD
    near = s.song.beats[np.abs(s.song.beats - t) < 6]
    beat = float(np.median(np.diff(near))) if len(near) > 3 else HOLD
    return beat * max(1, round(HOLD / beat))


def _builds(a: Score, b: Score, starts, relaxed) -> list:
    """A's last great stroke rings while B builds up from the same low note."""
    found, ends = [], {}
    for u in b.builds:
        if (u.loud > -5 or relaxed) and (end := _ends(b, u.time, True, relaxed)):
            ends[u.time] = end
    for h in a.hits:
        opening = [(worth + x, t) for t, worth in starts
                   if t < h.time and (x := _excerpt(a, t, h.time, hit=True, relaxed=relaxed)) is not None]
        if not opening:
            continue
        begin = max(opening)
        chord, root = a.harmony(h.time, h.time + .6), a.bass(h.time, h.time + .9)
        hold = _pulse(a, h.time)
        # The best moment to leave is the end of one of the song's longest big moments.
        climax = any(-4 < h.time - w[1] < 2 and w[1] - w[0] > .8 * max(v[1] - v[0] for v in a.swells) for w in a.swells)
        for u in b.builds:
            if u.time not in ends:
                continue
            end = ends[u.time]
            if _seconds(a, begin[1], h.time) + _seconds(b, u.time, end[1]) > MAX_TOTAL - 6:
                continue
            notes, bass = float(chord @ b.harmony(u.time, u.time + 1.5)), float(root @ b.bass(u.time, u.time + 1.2))
            if not relaxed and (notes < GOOD_MATCH or bass < SAME_BASS):
                continue
            score = (begin[0] + end[0] + 2 * (notes - .8) + 2 * (bass - .8) + .3 * min(u.new, 1)
                     + .03 * np.clip(u.rise, 0, 6) + .04 * (min(h.fall, 20) - 15) + .2 * climax - .04 * max(0, abs(h.loud - u.loud) - 6))
            found.append(Scene(BUILD, begin[1], h.time, h.time + .3, u.time, end[1], hold, (notes + bass) / 2,
                               lands=u.lands, score=float(score + BIAS[BUILD])))
    return found


def _calms(a: Score, b: Score, starts, relaxed) -> list:
    """A comes to rest on its home chord in a calm passage. B answers softly, and soon its great swell arrives."""
    found, answers = [], []
    for start, _ in b.swells:
        for t, strength in b.notes:
            if strength > 1 and 6 < start - t < 20 and b.loudness(start, start + 5) - b.loudness(t, t + 5) > 12 \
                    and (end := _ends(b, t, relaxed=relaxed)):
                new = 1 - float(b.harmony(max(0, t - 1.5), t - .03) @ b.harmony(t, t + 1.5)) if t > 1.5 else 1.0
                answers.append((t, start, new, end))
    if not answers:
        return []
    strong = a.notes[a.notes[:, 1] > 1.1]
    for i, (t, strength) in enumerate(strong[:-1]):
        loud = a.loudness(t, t + .5)
        if not -14 < loud < -3 or strong[i + 1, 0] - t < .45:
            continue
        opening = [(worth + x, t0) for t0, worth in starts if t0 < t and (x := _excerpt(a, t0, t, relaxed=relaxed)) is not None]
        if not opening:
            continue
        begin = max(opening)
        chord, root = a.harmony(t, t + .6), a.bass(t, t + .6)
        home = float(chord @ a.harmony(max(0, t - 12), t))
        cut = min(t + .55, strong[i + 1, 0] - EARLY)
        # At rest means that the music softens here, not that it goes on building.
        on = np.clip(a.loudness(t + .6, t + 3) - a.loudness(max(0, t - 3), t + .4), -4, 6)
        first = 0.0
        if not a.song.beatless:             # on beat one, or at least on a beat
            first = .2 if np.abs(a.song.beats[a.song.downbeats] - t).min() < .1 else \
                -.3 * (np.abs(a.song.beats - t).min() > .1)
        for entry, start, new, end in answers:
            if _seconds(a, begin[1], t) + _seconds(b, entry, end[1]) > MAX_TOTAL - 6:
                continue
            notes = float(.5 * chord @ b.harmony(entry, entry + 1) + .5 * chord @ b.harmony(entry, entry + 4))
            bass = float(root @ b.bass(entry + .25, entry + 1.5))
            if not relaxed and (notes < GOOD_MATCH or bass < SAME_BASS):
                continue
            score = (begin[0] + end[0] + 2 * (notes - .8) + 2 * (bass - .8) + (home - .8) + .4 * min(new, .8)
                     + first - .05 * on - .03 * abs(start - entry - 11) - .04 * max(0, abs(loud - b.loudness(entry, entry + 3)) - 8))
            found.append(Scene(SWELL, begin[1], float(t), cut, float(entry), end[1], _pulse(a, t), (notes + bass) / 2,
                               lands=start, score=float(score + BIAS[SWELL])))
    return found


def scenes(a: Score, b: Score, top=None, relaxed=False, can_cut=False) -> list:
    """Every handover that keeps the rules, best first. `top`: A from its beginning (True) or partway in (False)."""
    found = []
    starts = _starts(a, top, can_cut)
    found += _builds(a, b, starts, relaxed) + _calms(a, b, starts, relaxed)
    ends = {}
    for entry in b.entries:
        if best := _ends(b, entry.time, relaxed=relaxed):
            ends[entry.time] = best
    for e in a.endings:
        opening = [(worth + x, t) for t, worth in starts if t < e.chord and (x := _excerpt(a, t, e.chord, relaxed=relaxed)) is not None]
        if not opening:
            continue
        begin = max(opening)
        # The chord itself says most, the three seconds before it say what it means.
        last = a.harmony(e.chord, max(e.cut, e.chord + .25)) + 0.5 * a.harmony(max(0, e.chord - 3), e.chord)
        last /= np.linalg.norm(last)
        hit = _last_hit(a, e)
        for entry in b.entries:
            if entry.time not in ends:
                continue
            end = ends[entry.time]
            if _seconds(a, begin[1], e.chord) + _seconds(b, entry.time, end[1]) > MAX_TOTAL - 6:
                continue
            soon, later = b.harmony(entry.time, entry.time + 1), b.harmony(entry.time, entry.time + 4)
            match = float(0.5 * last @ soon + 0.5 * last @ later)
            common = begin[0] + end[0] + 2.5 * (match - 0.8) - 0.4 * (not entry.flows)
            common -= 0.5 * (e.loud < -14)          # nearly silent: the mix would seem to have stopped
            common += 0.02 * np.clip(entry.jump, 0, 20)         # a theme's true beginning, not its second line
            kinds = []
            calm = e.cut - e.chord > .9 or e.figure
            if calm and entry.loud < 4 and not (entry.jump > 20 and entry.loud > 0):
                kinds.append((ANSWER, e.chord, e.cut, e.pulse if e.figure else HOLD, 0.3 * e.figure))
            long = min(e.cut, e.chord + 1) - e.held
            if long > 3.5 and e.loud > 0 and entry.loud < -3 and entry.grows > 6 and entry.flows \
                    and _rests(a, max(e.held, e.cut - 6), e.cut):
                # Very quiet music after a climax feels like the mix is running dry.
                kinds.append((RISE, max(e.held, e.cut - 6), e.cut, 0.0, -0.04 * max(0, -9 - entry.loud)))
            if hit and entry.jump > 8 and entry.loud > 1:
                kinds.append((RESOLVE, hit, hit - EARLY, 0.0, 0.0))
            for kind, chord, cut, hold, extra in kinds:
                if match >= GOOD_MATCH or relaxed:
                    found.append(Scene(kind, begin[1], chord, cut, entry.time, end[1], hold, match, e.figure,
                                       float(common + BIAS[kind] + extra)))
    if relaxed:
        found = [p for p in found if p.match >= LOOSE_MATCH]
        for p in found:
            p.loose = p.match < GOOD_MATCH
    return sorted(found, key=lambda p: -p.score)


def attempt(a, b) -> Scene:
    """The closest thing to a handover when two searches found none. Never the first answer: see planner.search."""
    a, b = listen(a), listen(b)
    leaves = [(e.chord, min(e.cut, e.chord + 2), .1) for e in a.endings if not e.figure and e.loud > -14]
    leaves += [(h.time, h.time + .6, .1) for h in a.hits] + [(float(a.notes[-1, 0]) if len(a.notes) else a.over, a.over, 0)]
    entries = [(e.time, .1 * e.flows) for e in b.entries] + [(u.time, .1) for u in b.builds] or [(0.0, 0.0)]
    best = None
    for chord, cut, worth in leaves:
        last = a.harmony(chord, max(cut, chord + .3))
        for entry, good in entries:
            size = min(chord, 85) + min(b.over - entry, 85)
            match = float(.5 * last @ b.harmony(entry, entry + 1) + .5 * last @ b.harmony(entry, entry + 4))
            score = match + worth + good + min(size, 150) / 300
            if best is None or score > best.score:
                start = 0.0 if chord < 112 else chord - 85
                if start:       # from the nearest beginning of a phrase
                    start = min((e.time for e in a.entries), key=lambda t: abs(t - start), default=start)
                    start = start - EARLY if 30 < chord - start < 112 else chord - 85
                end = b.over if b.over - entry < 112 else entry + 90
                best = Scene(ANSWER, max(0.0, start), chord, max(cut, chord + .3), entry, end, HOLD, match,
                             score=score, loose=True)
    return best


def choose_scenes(a, b, versions=1, can_cut=False) -> list:
    """The best scenes, each different from the others. Of the first two, one keeps A's beginning.
    With `can_cut`, A does not need its beginning and it is only used if that is clearly better."""
    a, b = listen(a), listen(b)
    picked = []

    def differs(p, q, clearly):
        """Clearly: another way or another place to leave A. Otherwise another entrance of B will do."""
        return p.kind != q.kind or abs(p.chord - q.chord) > 20 or not clearly and abs(p.entry - q.entry) > 8

    def add(ranked, count, clearly=False, style=False):
        for p in ranked:
            if len(picked) >= count:
                return
            if clearly and p.score < ranked[0].score - (1.1 if style else 0.8):
                return
            if style and (p.match < .85 or any(p.kind == q.kind for q in picked)):      # another style, if good
                continue
            if all(differs(p, q, clearly) for q in picked):
                picked.append(p)

    for relaxed in (False, True):
        ranked = scenes(a, b, None, relaxed, can_cut)
        add(ranked, 1)
        if versions > 1 and not can_cut and len(picked) == 1:
            other = scenes(a, b, picked[0].start > 1, relaxed)
            add(other, 2, True, True)
            add(other, 2, True)
            add(other, 2)
        add(ranked, versions, True, True)
        add(ranked, versions, True)
        add(ranked, versions)
        if picked:
            break
    return picked


def _ring(y, seconds, db, take):
    """The last chord of y left to ring out, as if the pedal stayed down. Nothing repeats, so it is no echo."""
    rng = np.random.default_rng(3)
    n = int(seconds * 1.2 * SR)
    room = rng.standard_normal((2, n)) * 10 ** (-3 * np.arange(n) / (seconds * SR))
    soft = int(.02 * SR)
    room[:, :soft] *= np.linspace(0, 1, soft)
    room[:, -(n // 5):] *= np.linspace(1, 0, n // 5)
    room = sosfilt(butter(2, [90, 3500], "band", fs=SR, output="sos"), room)
    k = min(int(take * SR), y.shape[1])
    last = y[:, -k:] * np.sin(np.linspace(0, np.pi / 2, k)) ** 2
    wet = np.stack([fftconvolve(last[c], room[c]) for c in (0, 1)])
    size = np.sqrt((last[:, -k // 3:] ** 2).mean() / ((wet[:, k:k + SR // 4] ** 2).mean() + 1e-20))
    return wet * size * 10 ** (db / 20), k


def _ride(s: Score, t, lowest=-3):
    """Gain in dB over song time: lifts quiet stretches half of the way, so soft music stays audible in a mix."""
    grid = np.arange(0, s.song.duration, .5)
    loud = np.array([s.loudness(u, u + .5) for u in grid])
    silent = np.array([any(p <= u < q for p, q in s.gaps) for u in grid]) | (loud < -35)
    weight = np.exp(-((grid[:, None] - grid[None]) / 9) ** 2 / 2) * ~silent
    slow = 10 * np.log10((weight @ 10 ** (loud / 10)) / (weight.sum(1) + 1e-9) + 1e-9)
    return np.interp(t, grid, np.clip(-0.5 * slow, lowest, 8))


def _play(s: Score, start, stop, gain, fade_out=.04, lowest=-3):
    """Parts [(offset, audio)] of a stretch with its silences closed, and its length."""
    parts, at, was = [], 0.0, None
    start = max(0.0, start)
    joints = _inside(s, start, stop)
    edges = [start] + [t for gap in joints for t in (gap[0], gap[1] - EARLY)] + [stop]
    for n, (t0, t1) in enumerate(zip(edges[::2], edges[1::2])):
        i, j = int(t0 * SR), min(int(t1 * SR), s.song.mix.shape[1])
        y = s.song.mix[:, i:j].astype(np.float64)
        y *= 10 ** ((_ride(s, np.arange(i, j, 441) / SR, lowest).repeat(441)[:j - i] + gain) / 20)
        # Soft music right after a closed silence is lifted towards what came before, so the sound does not sink.
        if was is not None:
            lift = np.clip(was - 9 - _db(y[:, :2 * SR]), 0, 7)
            y *= 10 ** (lift * np.interp(np.arange(y.shape[1]) / SR, [6, 16], [1, 0]) / 20)
        was = _db(y[:, -3 * SR:])
        last = n == len(joints)
        fade(y, .012, fade_out if last else .15)
        parts.append((at, y))
        if not last:
            wet, k = _ring(y, 4.0, -1, 1.0)
            parts.append((at + (y.shape[1] - k) / SR, wet))
        at += y.shape[1] / SR
    return parts, at


def _without_leftovers(s: Score, entry, y, chord):
    """y starts just before B's first note. High notes that were struck earlier, and that fit neither the new
    passage nor A's last chord, still ring there. They are lowered to the level of the sound around them."""
    size, hop, lead = 8192, 1024, SR // 2
    i = int((entry - EARLY) * SR)
    if i < lead + size:
        return y
    span = min(y.shape[1], SR)
    x = np.concatenate([s.song.mix[:, i - lead:i].astype(np.float64), y[:, :span + SR // 2]], 1)
    f, t, z = stft(x, SR, nperseg=size, noverlap=size - hop)
    t = t - lead / SR - EARLY                           # 0 is B's first note
    size_at = np.abs(z).mean(0)
    pitch = 69 + 12 * np.log2(np.maximum(f, 1) / 440) - s.song.tuning
    fits = np.maximum(s.harmony(entry + .4, entry + 3), chord)
    before, after = (t > -.25) & (t < -.08), (t > .1) & (t < .3)
    later = (t > .6) & (t < .95)
    usual = np.sqrt((size_at[:, before] ** 2).sum(0).mean())
    z2, found = z, False
    for p in range(84, 115):
        near = np.abs(pitch - p) < .6
        level = lambda w: np.sqrt((size_at[near][:, w] ** 2).sum(0).mean())
        was, now, then = level(before), level(after), level(later)
        # It rang before the cut, it is not struck again, it dies away, and it does not belong here.
        if fits[p % 12] > .25 or was < usual * .05 or now > was * 1.1 or then > was * .5:
            continue
        around = (np.abs(pitch - p) < 1.6) & ~near
        floor = np.median(np.abs(z2[:, around]), axis=1, keepdims=True)
        weight = np.clip((span / SR - EARLY - t) / .15, 0, 1)
        z2[:, near] *= 1 - weight * (1 - np.minimum(1, floor / (np.abs(z2[:, near]) + 1e-12)))
        found = True
    if not found:
        return y
    clean = istft(z2, SR, nperseg=size, noverlap=size - hop)[1][:, lead:lead + span]
    out = y.copy()
    k = clean.shape[1]
    mix = np.interp(np.arange(k), [k - SR // 20, k], [1, 0])
    out[:, :k] = clean * mix + y[:, :k] * (1 - mix)
    return out


def fade(y, into, out):
    n, m = min(int(into * SR), y.shape[1]), min(int(out * SR), y.shape[1])
    if n:
        y[:, :n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    if m:
        y[:, -m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2


def _lay(parts):
    out = np.zeros((2, max(int(at * SR) + y.shape[1] for at, y in parts)))
    for at, y in parts:
        i = int(at * SR)
        out[:, i:i + y.shape[1]] += y
    return out


def _db(x):
    return 10 * np.log10((x ** 2).mean() + 1e-12)


def render_scene(song_a, song_b, p: Scene):
    """(audio, seconds where B enters, seconds where A is gone, {song: its audio within the mix})"""
    a, b = listen(song_a), listen(song_b)
    # Bring the louder song half of the way down. The entrance itself is matched below.
    # A build-up leads straight from one climax into the next, so there the two climaxes are compared. Otherwise
    # one thundering finale minutes later would make B enter too softly.
    spans = ((a, p.start, p.chord), (b, p.entry, p.end))
    if p.kind == BUILD:
        spans = ((a, max(p.start, p.chord - 20), p.chord), (b, p.lands, min(p.end, p.lands + 20)))
    la, lb = (loudness(s.song.mix[:, int(t0 * SR):int(t1 * SR)]) for s, t0, t1 in spans)
    # A stays until its next note, or fades under B. Where it is cut while still sounding, it rings on.
    held = p.kind in (BUILD, SWELL)         # the last chord is held until B is there
    lowest = 0 if held else -3              # an orchestra at full strength stays at full strength
    until = p.cut if p.kind != ANSWER or p.figure else min(p.cut, p.chord + p.hold + 2.5)
    rings = until - p.chord < p.hold + 1.5
    parts, length = _play(a, p.start, until - (EARLY if p.kind != RESOLVE and until == p.cut else 0),
                          min(0, lb - la) / 2, fade_out=.1 if held else .06 if rings else 1.5, lowest=lowest)
    if p.kind == RISE:
        rings = True
    before = _lay(parts)
    leave = length - (until - p.chord) + (EARLY if p.kind != RESOLVE and until == p.cut else 0)
    if p.kind == RESOLVE:
        leave = length
    if p.kind == SWELL:
        wet, k = _ring(before, 8.0, 2, .5)
        parts.append(((before.shape[1] - k) / SR, wet))
    elif rings and p.kind != BUILD:
        take = min(1.2, max(.2, until - p.chord)) if p.kind == ANSWER else 1.2
        seconds, db = {ANSWER: (8.0 if p.figure or until - p.chord < .8 else 5.0, 3 if p.figure else 0),
                       RISE: (5.0, -5), RESOLVE: (2.0, -6)}[p.kind]
        wet, k = _ring(before, seconds, db, take)
        parts.append(((before.shape[1] - k) / SR, wet))
    enter = leave + p.hold

    natural = p.end >= b.over - .1
    later, size = _play(b, p.entry - EARLY, p.end, min(0, la - lb) / 2, fade_out=.05 if natural else 3.0,
                         lowest=lowest)
    incoming = _lay(later)
    if p.entry > 1:
        incoming = _without_leftovers(b, p.entry, incoming, a.harmony(p.chord, p.chord + .5))
    # B enters as loud as A ends. After a resting chord it may be a little softer.
    i = int(leave * SR)
    was = _db(before[:, max(0, i - 4 * SR):max(i, 1)])
    now = _db(incoming[:, :5 * SR])
    if held:                                # here the last stroke itself sets the level, as the ear hears it
        was, now = loudness(before[:, -4 * SR:]), loudness(incoming[:, :5 * SR])
    low, high = {ANSWER: (-5, 0), RISE: (-5, -2), RESOLVE: (-1, 0),
                 BUILD: (-3, 0), SWELL: (-3, 0)}[p.kind]
    shift = np.clip(now - was, low, high) - (now - was)
    shift = np.clip(shift, -8, 12)      # a full orchestra is not pulled down to a whisper
    t = np.arange(incoming.shape[1]) / SR
    # A turned-down entrance recovers slowly, so the loudness does not creep up noticeably.
    back = [5, 35]
    if held and shift > 0:      # lifted only until the big moment arrives
        back = [max(0, p.lands - p.entry - 1.5), p.lands - p.entry]
    incoming *= 10 ** (shift * np.interp(t, back, [1, .5 if p.kind == RESOLVE else 0]) / 20)
    if p.kind == RISE:
        fade(incoming, .5, 0)
    if p.kind == BUILD:
        # The chord is held so that it meets B's first second at the same loudness. Then it goes.
        wet, k = _ring(before, 12.0, 0, .5)
        from_ = (before.shape[1] - k) / SR
        t = from_ + np.arange(wet.shape[1]) / SR
        size = _db(incoming[:, :SR]) + 1.5 - _db(wet[:, int((enter - from_ - .3) * SR):int((enter - from_) * SR)])
        wet *= 10 ** (np.clip(size, -12, 12) / 20) * np.interp(t, [enter, enter + 2.5], [1, 0]) ** 2
        parts.append((from_, wet))
    outgoing = _lay(parts)
    out = np.zeros((2, max(outgoing.shape[1], int((enter - EARLY) * SR) + incoming.shape[1])))
    layers = {}
    for name, y, at in (("a", outgoing, 0), ("b", incoming, int((enter - EARLY) * SR))):
        layers[name] = np.zeros_like(out)
        layers[name][:, at:at + y.shape[1]] = y
        out += layers[name]
    scale = 10 ** (-1 / 20) / max(np.abs(out).max(), 1e-9)
    gone = max(enter + .5, leave + (until - p.chord if p.kind != RESOLVE else 0) + .5)
    return (out * scale).astype(np.float32), enter, gone, {k: (v * scale).astype(np.float32) for k, v in layers.items()}
