import numpy as np
import pytest

import synth
from emulsifier import planner as pl


@pytest.fixture(scope="module")
def a():
    return synth.song("a", bpm=120, vocals=((8, 60),))


@pytest.fixture(scope="module")
def close():
    return synth.song("close", bpm=126, seed=1, vocals=((16, 56),))


def test_half_and_double_time():
    assert pl.tempo_match(2.0, 2.0) == (1.0, 0.0)
    assert pl.tempo_match(1.5, 3.0) == (2.0, 0.0)
    assert pl.tempo_match(3.0, 1.5) == (0.5, 0.0)


def test_close_pair_gets_vocals_over_the_other_beat(a, close):
    p = pl.choose(a, close)[0]
    assert p.kind == pl.ACAPELLA
    assert p.stretch == pytest.approx(0.05, abs=0.005)


def test_key_is_shifted_when_it_helps(a):
    b = synth.song("up", bpm=122, root=2, seed=2, vocals=((16, 56),))
    p = next(p for p in pl.choose(a, b, 4) if p.kind == pl.ACAPELLA)
    assert p.semitones == pytest.approx(2, abs=0.05)


def test_detuned_recordings_are_corrected(a):
    b = synth.song("sharp", bpm=122, root=0.4, seed=2, vocals=((16, 56),))
    assert b.tuning - a.tuning == pytest.approx(0.4, abs=0.05)
    plans = pl.candidates(a, b)
    best = max((p for p in plans if p.kind == pl.ACAPELLA), key=lambda p: p.score)
    assert best.semitones == pytest.approx(0.4, abs=0.05)
    assert not any(p.kind == pl.BLEND for p in plans)


def test_distant_tempo_falls_back_to_echo(a):
    b = synth.song("far", bpm=88, seed=3)
    assert {p.kind for p in pl.candidates(a, b)} == {pl.ECHO}


def test_echo_leaves_before_the_song_is_over(a):
    p = pl.choose(a, synth.song("far", bpm=88, seed=3))[0]
    assert a.peak[1] <= p.a_start < a.bars


def test_different_meter_falls_back_to_echo(a):
    b = synth.song("waltz", bpm=120, meter=3, seed=3)
    assert {p.kind for p in pl.candidates(a, b)} == {pl.ECHO}


def test_peaks_are_never_touched(a, close):
    for p in pl.candidates(a, close):
        assert p.a_start >= a.peak[1]
        assert p.b_start + p.b_bars <= close.peak[0]


def test_song_that_opens_with_its_peak_still_mixes(a):
    b = synth.song("hot start", bpm=120, chorus=((0, 10),), vocals=((0, 64),))
    assert pl.choose(a, b)


def test_versions_are_different(a, close):
    plans = pl.choose(a, close, 3)
    assert len({(p.kind, p.a_start, p.b_start) for p in plans}) == 3
