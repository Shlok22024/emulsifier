import numpy as np
import pytest

import synth
from emulsifier.analysis import ROOT, analyse, ruled
from emulsifier.audio import SR
from emulsifier.cinematic import ANSWER, BUILD, RESOLVE, RISE, SWELL, Scene, choose_scenes
from emulsifier.planner import choose
from emulsifier.render import render
from emulsifier.score import is_cinematic, listen


def piano(chords, seconds, silences=(), name="piano", seed=0):
    """chords: [(time, loudness 0..1, MIDI notes, decay in seconds)]. No drums, no singer, no beat."""
    n = int(seconds * SR)
    x = np.random.default_rng(seed).standard_normal(n) * 1e-5
    for time, loud, notes, decay in chords:
        i = int(time * SR)
        t = np.arange(min(n - i, int(5 * decay * SR))) / SR
        for m in notes:
            f = 440 * 2 ** ((m - 69) / 12)
            x[i:i + len(t)] += (loud * .1 * np.minimum(1, t / .004) * np.exp(-t / decay)
                                * sum(np.sin(2 * np.pi * f * h * t) / h ** 2 for h in (1, 2, 3)))
    for a, b in silences:
        x[int(a * SR):int(b * SR)] = 0
    x = np.stack([x, x]).astype(np.float32)
    return ruled(name, x, {"drums": x * 0, "bass": x * 0, "other": x, "vocals": x * 0})


AM, F, E7 = (45, 57, 60, 64), (41, 57, 60, 65), (40, 56, 59, 62)


def phrases(start, stop, loud, chords, step=.5):
    """Flowing broken chords."""
    return [(t, loud, (chords[int(t / 4) % len(chords)][k % 4], chords[int(t / 4) % len(chords)][0]), .6)
            for k, t in enumerate(np.arange(start, stop, step))]


@pytest.fixture(scope="module")
def pair():
    a = piano(phrases(0, 30, .3, (AM, F)) + phrases(30, 60, 1, (AM, F, E7)) + phrases(60, 76, .4, (AM, F))
              + [(76, .6, AM, 1.5)] + phrases(82, 110, .3, (AM, F)), 112, [(81, 82)], "a")
    b = piano([(0, .2, (60,), 1), (5, .2, (60,), 1)] + phrases(12, 40, .35, (AM, F)) + phrases(40, 75, 1, (AM, E7))
              + [(75, .7, AM, 1.5)], 82, (), "b", 1)
    return a, b


def test_music_without_drums_or_singer_is_recognised(pair):
    assert all(map(is_cinematic, pair))
    assert not is_cinematic(synth.song(bars=40, vocals=()))                 # drums
    assert not is_cinematic(synth.song(bars=40, drop=40))                   # a singer


def test_silence_and_resting_chord_are_heard(pair):
    a = listen(pair[0])
    assert any(s < 82 < e + .3 for s, e in a.gaps)
    assert any(abs(e.chord - 76) < .1 for e in a.endings)
    assert any(s < 45 < e for s, e in a.swells)


def test_stalling_opening_is_not_an_entrance(pair):
    entries = listen(pair[1]).entries
    assert not next(e for e in entries if e.time < 1).flows
    assert next(e for e in entries if abs(e.time - 12) < .2).flows


def test_answered_chord_has_no_echo_silence_or_jump(pair):
    a, b = pair
    p = choose(a, b, 1)[0]
    assert isinstance(p, Scene) and p.kind == ANSWER
    assert min(abs(p.chord - rest) for rest in (76, 109.5)) < .1 and abs(p.entry - 12) < .2      # where A rests
    m = render(a, b, p)
    assert np.isfinite(m.audio).all() and np.abs(m.audio).max() <= 10 ** (-1 / 20) + 1e-4
    db = lambda x, t0, t1: 10 * np.log10((x[:, int(t0 * SR):int(t1 * SR)] ** 2).mean() + 1e-12)
    assert abs(m.end - m.start) < 4
    assert db(m.layers["a"], m.end + 3, m.end + 8) < db(m.layers["b"], m.end + 3, m.end + 8) - 25     # one song leads
    usual = db(m.audio, m.start - 8, m.start)
    assert min(db(m.audio, t, t + .5) for t in np.arange(m.start - 1, m.start + 4, .25)) > usual - 15
    assert db(m.audio, m.start, m.start + 5) < usual + 2


def test_song_that_starts_at_once_can_be_entered_there(pair):
    a, b = pair
    p = choose(a, b, 1)[0]
    p.entry = 0.0
    assert np.isfinite(render(a, b, p).audio).all()


def test_song_with_drums_can_still_leave_for_film_music(pair):
    drums = synth.song(bars=64)
    plans = choose(drums, pair[1], 2)
    assert plans and all(np.isfinite(render(drums, pair[1], p).audio).all() for p in plans)


def test_repeating_figure_is_heard_once():
    figure = [(64 + .3 * k, (.25, .12, .12)[k % 3], ((68,), (71,), (76,))[k % 3], .25) for k in range(40)]
    s = listen(piano(phrases(0, 62, 1, (AM, F)) + figure, 80, [(62.4, 63.9)]))
    found = [e for e in s.endings if e.figure]
    assert len(found) == 1
    assert abs(found[0].chord - 64.9) < .05 and abs(found[0].pulse - .9) < .03


SONGS = {n: next((ROOT / "songs").glob(p), None) for n, p in (("pool", "*in the pool*"), ("mia", "*Mia and Seb*"))}


@pytest.mark.skipif(not all(SONGS.values()), reason="needs the songs, which are not in the repository")
def test_engine_finds_the_handovers_shlok_approved():
    """Given only the two songs, no times. Approved by ear on 2027-01-01."""
    pool, mia = (analyse(SONGS[n]) for n in ("pool", "mia"))
    first, second = choose(pool, mia, 2, can_cut=True)
    assert first.kind == second.kind == ANSWER
    assert abs(first.chord - 189.9) < .5 and not first.figure
    assert abs(second.chord - 84.6) < .5 and second.figure
    assert all(abs(p.entry - 20.86) < .5 for p in (first, second))

    first, second = choose(mia, pool, 2)
    assert first.kind == RISE and abs(first.chord - 81.5) < .5 and abs(first.entry - 94) < 1
    assert second.kind == RESOLVE and abs(second.chord - 85.37) < .1 and abs(second.entry - 124.25) < .1


HEDWIG, MARCH = (next((ROOT / "songs").glob(p), None) for p in ("*Hedwig*", "*Imperial March*"))


@pytest.mark.skipif(not (HEDWIG and MARCH), reason="needs the songs, which are not in the repository")
def test_engine_finds_the_orchestral_handovers_shlok_approved():
    """Given only the two songs, no times. The engine once refused the first pair. Approved by ear on 2027-01-01."""
    hedwig, march = analyse(HEDWIG), analyse(MARCH)
    p = choose(hedwig, march, 1, can_cut=True)[0]
    assert p.kind == BUILD and abs(p.chord - 287.28) < .3 and abs(p.entry - 102.16) < .3
    first, second = choose(march, hedwig, 2, can_cut=True)
    assert first.kind == BUILD and abs(first.chord - 180.26) < .3 and abs(first.entry - 186.65) < .3
    assert second.kind == SWELL and abs(second.chord - 76.19) < .3 and abs(second.entry - 139.5) < .5
    # The high E flat bell struck before Hedwig's entrance must be gone; the A minor chord stays.
    m = render(march, hedwig, second)
    i = int((m.start + .05) * SR)
    x = m.layers["b"][:, i:i + 13230].mean(0)
    size = np.abs(np.fft.rfft(x * np.hanning(len(x)), 32768))
    hz = np.fft.rfftfreq(32768, 1 / SR)
    near = lambda f: size[np.abs(hz - f) < f * .02].max()
    assert near(1248) < near(1322) / 3


def stroke_pair(root):
    """A: calm, a climax that ends on a great stroke. B: calm, one standing low note, then its theme."""
    other = [n + root for n in (45, 57, 60, 64)]
    a = piano(phrases(0, 30, .3, (AM, F)) + phrases(30, 69.5, 1, (AM, F, E7), .25) + [(70, 4, AM, .35), (72, .2, AM, 1)], 75, (), "a")
    b = piano(phrases(0, 40, .3, (F, E7)) + [(t, 1, other, .5) for t in np.arange(40, 45, .5)]
              + phrases(45, 110, 1.6, ([n + root for n in F], [n + root for n in E7]), .25), 112, (), "b", 1)
    return a, b


def test_great_stroke_is_held_until_the_build_up_is_there():
    a, b = stroke_pair(0)
    assert any(abs(h.time - 70) < .1 for h in listen(a).hits)
    p = Scene(BUILD, 0.0, 70.0, 70.3, 40.0, 110.0, 1.2, .9, lands=45.0)
    m = render(a, b, p)
    db = lambda t0, t1: 10 * np.log10((m.audio[:, int(t0 * SR):int(t1 * SR)] ** 2).mean() + 1e-12)
    assert np.isfinite(m.audio).all() and abs(m.start - 71.2) < .1
    after = db(m.start, m.start + 3)
    assert min(db(t, t + .2) for t in np.arange(70, m.start, .2)) > after - 8        # no dip before B


def test_refusing_is_the_last_resort(pair, monkeypatch):
    from emulsifier import cinematic, planner
    a, b = pair
    asked = []
    real = cinematic.scenes
    monkeypatch.setattr(cinematic, "scenes", lambda x, y, top=None, relaxed=False, can_cut=False:
                        asked.append(relaxed) or real(x, y, top, relaxed, can_cut))
    assert planner.search(a, b).sure                                # two songs that fit are never refused
    monkeypatch.setattr(cinematic, "scenes", lambda x, y, top=None, relaxed=False, can_cut=False:
                        asked.append(relaxed) or [])
    asked.clear()
    found = planner.search(a, b)                                    # the notes agree, so still no refusal
    assert found.sure and found.plans and asked[0] is False and True in asked
    monkeypatch.setattr(cinematic, "LOOSE_MATCH", 1.1)
    found = planner.search(a, b)                                    # nothing at all fits: say so, but offer something
    assert not found.sure and len(found.plans) == 1
    assert np.isfinite(render(a, b, found.plans[0]).audio).all()


def test_song_at_full_strength_throughout_can_be_entered(pair):
    """Its one big moment is the whole song, so waiting for a complete one would refuse every entrance."""
    loud = piano(phrases(0, 165, 1, (AM, F, E7), .25), 168, [(69.2, 70)], "loud", 2)
    swells = listen(loud).swells
    assert len(swells) == 1 and swells[0][1] - swells[0][0] > 120
    found = choose(pair[0], loud, 1)
    assert found and abs(found[0].entry - 70) < .2
