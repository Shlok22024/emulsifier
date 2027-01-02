"""Chooses which part of each song to play and how to get from one to the other.

The mix is: A[a_in..a_exit], a transition of `lead` + `tail` bars, then B until b_out.
B "lands" (its beat or riff arrives) after `lead` bars of the transition.
"""

from dataclasses import dataclass

import numpy as np

from .analysis import Song, key_scores
from .audio import SR

HANDOVER, BRIDGE, ECHO = "gradual handover", "drum bridge", "echo out"
SLIDE = "tempo slide"       # on request only: A's drums slow down or speed up into B's tempo

# Tuned by listening. See docs/PLAN.md, "Rules".
MAX_TOTAL = 210.0           # seconds, hard limit for the whole mix
A_LENGTH, B_LENGTH = (50, 80, 105), (50, 78, 105)     # shortest, ideal, longest, in seconds
MAX_STRETCH = 0.08
MAX_SLIDE = 0.35            # tempo change that A's drums alone can still carry
MAX_DETUNE = 0.25           # semitones apart before two songs' notes sound sour together
KEY_OK = 0.45               # key similarity (-1..1) needed before notes may overlap
SECOND_PEAK = 1.0           # worth of hearing another peak, on the scale of peak strength
BUSY = 5                    # notes per bar that make an intro worth hearing
BIAS = {HANDOVER: 0.1, BRIDGE: 0.2, ECHO: 0.0}


@dataclass
class Plan:
    kind: str
    a_in: int               # bar of A where the mix starts
    a_exit: int             # bar of A where the transition starts
    lead: int               # bars of transition before B lands
    tail: int               # bars after that while A's drums leave
    b_land: int             # bar of B that lands
    b_out: int              # bar of B where the mix ends
    ratio: float = 1.0      # bars of A per bar of B: 0.5, 1 or 2
    stretch: float = 0.0    # speed change A needs to match B; 0.05 = 5% faster
    notes_clash: bool = False   # A's bass must not sound under B's notes
    intro: bool = False     # B's melody before the landing is worth hearing
    score: float = 0.0


def tempo_match(bar_a: float, bar_b: float):
    """Best of half, normal and double time. Returns (A bars per B bar, speed change - 1)."""
    ratio = min((1.0, 0.5, 2.0), key=lambda k: abs(np.log(k * bar_a / bar_b)))
    return ratio, ratio * bar_a / bar_b - 1


def _on_phrase(song: Song, bar: int) -> float:
    step = (bar - song.phrase) % 8
    return 1.0 if step == 0 else 0.4 if step == 4 else 0.0


def _mid_line(song: Song, bar: int) -> bool:
    """Someone is singing straight through the start of this bar."""
    if bar <= 0 or bar >= song.bars:
        return False
    d = song.downbeats[bar]
    return bool(song.vocal_beat[d - 1:d + 1].all())


def _length_score(seconds, wanted):
    low, ideal, high = wanted
    return None if not low <= seconds <= high else -abs(seconds - ideal) / 60


def _inside_peak(song: Song, bar: int) -> bool:
    return any(a < bar < b for a, b, _ in song.peaks)


def _full_peak(song: Song, first: int, end: int):
    """Strength of the best peak that plays completely between two bars, or None."""
    inside = [s for a, b, s in song.peaks if a >= first and b <= end]
    return max(inside) + SECOND_PEAK * (len(inside) > 1) if inside else None


def best_start(a: Song, leave: int, strict=True, top=None):
    """(score, bar) for where A should start if it leaves at `leave`."""
    options = []
    usual = np.median(a.level)
    for k in range(leave):
        if top is not None and (k > 0 if top else a.bar_time(k) < a.duration / 8):
            continue
        begin = 0.0 if k == 0 else a.bar_time(k)
        length = _length_score(a.bar_time(leave) - begin, A_LENGTH if strict else (15, 80, 105))
        peak = _full_peak(a, k, leave)
        if length is None or (strict and peak is None):
            continue
        fresh = 0.35 if k == 0 else 0.25 * a.novelty[k] + 0.1 * _on_phrase(a, k) - 0.3 * _mid_line(a, k)
        if k:       # open with energy, not in a quiet break
            fresh += 0.3 * a.arrival[k] - 0.1 * np.clip(usual - 2 - a.level[k:k + 4].mean(), 0, 10)
        options.append((length + fresh + 0.3 * (peak if peak is not None else -1), k))
    return max(options) if options else None


def best_end(b: Song, land: int, strict=True):
    """(score, bar) for where the mix should end if B lands at `land`."""
    options = []
    for e in range(land + 1, b.bars + 1):
        length = _length_score(b.bar_time(e) - b.bar_time(land), B_LENGTH if strict else (15, 78, 105))
        peak = _full_peak(b, land, e)
        if length is None or (strict and peak is None):
            continue
        close = 0.3 if e == b.bars else (0.25 * b.novelty[e] + 0.1 * _on_phrase(b, e) - 0.3 * _mid_line(b, e))
        options.append((length + close - 0.4 * _inside_peak(b, e)
                        + 0.3 * (peak if peak is not None else -1), e))
    return max(options) if options else None


def _keys_agree(a: Song, i: int, b: Song, j: int) -> bool:
    if abs(a.tuning - b.tuning) > MAX_DETUNE:
        return False
    ka, kb = key_scores(a.harmony[max(0, i - 8):i + 4].sum(0)), key_scores(b.harmony[j:j + 8].sum(0))
    return float(ka @ kb / (np.linalg.norm(ka) * np.linalg.norm(kb) + 1e-9)) >= KEY_OK


def _candidates(a: Song, b: Song, strict: bool, top=None) -> list:
    found = []
    starts = {i: s for i in range(1, a.bars + 1) if (s := best_start(a, i, strict, top))}
    ends = {j: e for j in range(b.bars) if (e := best_end(b, j, strict))}

    def seconds(i, middle, j):
        begin = 0.0 if starts[i][1] == 0 else a.bar_time(starts[i][1])
        return a.bar_time(i) - begin + middle + b.bar_time(ends[j][1]) - b.bar_time(j)

    always_loud = sum(q - p for p, q, _ in a.peaks) > a.bars / 2
    lands = [int(j) for j in np.argsort(-b.arrival, kind="stable")[:6] if b.arrival[j] > 0.2 and j in ends]
    for j in lands if a.meter == b.meter else []:
        bar_b = np.median(np.diff(b.beats[b.downbeats[j]:b.downbeats[min(b.bars, j + 8)] + 1])) * b.meter
        # Recognisable: the band lands hard, and early enough to be the part people know.
        arrive = 0.9 * b.arrival[j] - 0.5 * b.bar_time(j) / b.duration
        for i in starts:
            # Never leave halfway through a chorus. Songs at full energy throughout have no such moment.
            if not always_loud and _inside_peak(a, i):
                continue
            begin = a.downbeats[i]
            bar_a = np.median(np.diff(a.beats[max(0, begin - 16):begin + 17])) * a.meter
            ratio, stretch = tempo_match(bar_a, bar_b)
            if abs(stretch) > MAX_STRETCH:
                continue
            clash = not _keys_agree(a, i, b, j)
            for lead in (4, 8):
                for tail in (4, 8):
                    used = int((lead + tail) * ratio)
                    if i + used > a.bars or not a.regular[i:i + used].all() or not a.drive[i:i + used].all():
                        continue
                    if not b.regular[max(0, j - lead):j + tail].all() or not b.drive[j:j + tail].all():
                        continue
                    if seconds(i, lead * (bar_a * ratio + bar_b) / 2, j) > MAX_TOTAL - 1:
                        continue
                    before = slice(max(0, j - lead), j)
                    intro = j >= lead and b.onsets[before].mean() >= BUSY
                    sung = a.vocal[i:i + max(1, int(lead * ratio))].mean()
                    common = (starts[i][0] + ends[j][0] + arrive - 2 * abs(stretch)
                              + 0.25 * a.novelty[i] + 0.2 * _on_phrase(a, i)
                              + 0.2 * any(abs(i - end) <= 1 for _, end, _ in a.peaks))
                    if sung >= 0.6 and tail == lead:
                        found.append(Plan(HANDOVER, starts[i][1], i, lead, tail, j, ends[j][1], ratio, stretch,
                                          clash, intro, BIAS[HANDOVER] + common + 0.3 * sung + 0.1 * (lead == 8)))
                    if j >= lead and tail == 4:
                        heard = b.vocal[before].mean()
                        found.append(Plan(BRIDGE, starts[i][1], i, lead, tail, j, ends[j][1], ratio, stretch,
                                          clash, intro, BIAS[BRIDGE] + common - 0.6 * sung - 0.3 * heard
                                          + 0.1 * intro + 0.1 * (lead == 8)))

    # Works for any pair, whatever the tempo or key.
    # The last beat is what gets echoed, so it must be loud enough to ring out.
    loud = a.beat_level > np.median(a.beat_level) - 3
    for i in starts:
        if not loud[a.downbeats[i] - 1]:
            continue
        leaving = (starts[i][0] + 0.2 * a.novelty[min(i, a.bars - 1)] + 0.2 * _on_phrase(a, i)
                   - 0.3 * _mid_line(a, i))
        for j in ends:
            if seconds(i, a.beats[1] - a.beats[0] + 4, j) > MAX_TOTAL - 1:
                continue
            # Start where a beat is already going, not on a lone note.
            entry = 0.3 * b.novelty[j] + 0.3 * b.drive[j] + 0.3 * b.arrival[j] - 0.8 * b.bar_time(j) / b.duration
            found.append(Plan(ECHO, starts[i][1], i, 0, 0, j, ends[j][1],
                              score=BIAS[ECHO] + leaving + ends[j][0] + entry))
    return found


def candidates(a: Song, b: Song, top=None) -> list:
    """`top` limits A to starting from its beginning (True) or partway in (False)."""
    found = _candidates(a, b, True, top)
    if not found:       # no complete peak fits, e.g. in a very short or unusual song
        found = _candidates(a, b, False, top)
    return found


def slides(a: Song, b: Song, start: int = None) -> list:
    """Tempo slides, best first. A's drums must stay strong while they change speed."""
    tail, found = 1, []

    def drums(start, stop):
        x = a.stems["drums"][:, int(start * SR):int(stop * SR)]
        return 10 * np.log10(float((x ** 2).mean()) + 1e-10)

    level = np.array([drums(a.bar_time(i), a.bar_time(i + 1)) for i in range(a.bars)])
    strong = level > np.percentile(level, 90) - 6
    ends = {j: e for j in range(b.bars) if b.arrival[j] > 0.2 and (e := best_end(b, j))}
    for i, lead in ((i, n) for n in (7, 8) for i in range(1, a.bars - n - tail + 1) if a.meter == b.meter):
        if not strong[i:i + lead].all() or not a.regular[i:i + lead + tail].all():
            continue
        if start is None:
            begin = best_start(a, i) or best_start(a, i, strict=False)
        else:
            length = _length_score(a.bar_time(i) - a.bar_time(start), A_LENGTH) if start < i else None
            begin = None if length is None else (length, start)
        if begin is None:
            continue
        # The singer has to finish early, before the slowing would be heard in the voice.
        d = a.downbeats[i]
        pause = bool((~a.vocal_beat[d:d + a.meter + 1]).any())
        land = a.bar_time(i + lead)     # no thin moment just before B arrives
        thin = max(0, np.median(level[strong]) - 2 - drums((a.bar_time(i + lead - 1) + land) / 2, land))
        for j, end in ends.items():
            bar_a, bar_b = (float(np.median(np.diff(s.beats))) * s.meter for s in (a, b))
            ratio, stretch = tempo_match(bar_a, bar_b)
            total = a.bar_time(i) - a.bar_time(begin[1]) + lead * (bar_a * ratio + bar_b) / 2 \
                + b.bar_time(end[1]) - b.bar_time(j)
            if abs(stretch) > MAX_SLIDE or ratio != 1 or total > MAX_TOTAL - 1:
                continue
            found.append(Plan(SLIDE, begin[1], i, lead, tail, j, end[1], ratio, stretch, not _keys_agree(a, i, b, j),
                              score=begin[0] + end[0] + 0.9 * b.arrival[j] + 0.3 * pause - 0.1 * thin
                              + 0.3 * _on_phrase(a, i + lead) + 0.3 * a.novelty[min(i + lead, a.bars - 1)]))
    return sorted(found, key=lambda p: -p.score)


BLEND = "melodic blend"     # see blend.py: one song's music rises through a pause in the other's singing


def nearest_bar(song: Song, seconds: float) -> int:
    return min(range(song.bars + 1), key=lambda i: abs(song.bar_time(i) - seconds))


def blend(a: Song, b: Song, start: float, meet: float, land: float, end: float, lead: int = 4, tail: int = 4) -> Plan:
    """A melodic blend at chosen times in seconds: B's `land` arrives on A's `meet`."""
    a_in, j, b_out = nearest_bar(a, start), nearest_bar(b, land), nearest_bar(b, end)
    i = nearest_bar(a, meet) - lead
    bar_a, bar_b = (float(np.median(np.diff(s.beats))) * s.meter for s in (a, b))
    ratio, stretch = tempo_match(bar_a, bar_b)
    if a.meter != b.meter or ratio != 1 or abs(stretch) > MAX_STRETCH:
        raise ValueError("These songs are too far apart in tempo or rhythm for a melodic blend.")
    if not a_in < i or i + lead + tail > a.bars or j + tail >= b_out:
        raise ValueError("Those times do not leave room for the transition.")
    return Plan(BLEND, a_in, i, lead, tail, j, b_out, ratio, stretch, not _keys_agree(a, i, b, j), True)


@dataclass
class Found:
    plans: list
    sure: bool = True           # False: nothing suitable exists, `plans` holds the closest attempt
    other_way: bool = False     # only with sure=False: B into A does work


def search(a: Song, b: Song, versions: int = 1, can_cut: bool = False) -> Found:
    """Never gives up early (D-025). Every style is searched through both songs, then again with looser limits.
    Only if nothing passes is the other order tried and the closest attempt returned, marked as not suitable."""
    if plans := choose(a, b, versions, can_cut):
        return Found(plans)
    from .cinematic import LOOSE_MATCH, attempt
    closest = attempt(a, b)
    if closest.match >= LOOSE_MATCH:        # the notes do agree, only the phrasing is not ideal
        return Found([closest])
    return Found([closest], False, bool(choose(b, a, 1, True)))


def choose(a: Song, b: Song, versions: int = 1, can_cut: bool = False) -> list:
    """The best plans, each clearly different from the ones before it.

    Of the first two, one starts A from its beginning and the other well into the song.
    With `can_cut`, A is known not to need its beginning, so every version starts well into it.
    """
    from .blend import blends       # it builds on this module
    from .cinematic import choose_scenes
    from .score import is_cinematic

    # Bars and drums mean nothing in film scores or solo piano, so those get their own rules.
    if is_cinematic(a) or is_cinematic(b):
        found = choose_scenes(a, b, versions, can_cut)
        # A song with drums may never come to rest. It can still leave by the usual rules; film music may not.
        if found or is_cinematic(a):
            return found

    def rank(top=None):
        return sorted(candidates(a, b, top) + blends(a, b, top), key=lambda p: -p.score)

    def differs(p, q, new_kind_only):
        if p.kind == q.kind == BLEND:       # the same style, but arriving at another part of B
            return abs(p.b_land - q.b_land) >= 8
        return p.kind != q.kind or (not new_kind_only and
                                    abs(p.a_exit - q.a_exit) + abs(p.b_land - q.b_land) >= 8)

    def add(ranked, count, new_kind_only):
        for p in ranked:
            if len(picked) >= count:
                return
            if all(differs(p, q, new_kind_only) for q in picked):
                picked.append(p)

    picked = []
    ranked = rank(False if can_cut else None)
    if versions > 1 and not can_cut:
        starts = {top: rank(top) for top in (True, False)}
        add(sorted(starts[True] + starts[False], key=lambda p: -p.score), 1, True)
        other = starts[picked[0].a_in != 0] if picked else []
        add(other, 2, True)
        add(other, 2, False)
    add(ranked, versions, True)
    add(ranked, versions, False)
    return picked
