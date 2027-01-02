import pytest

import synth
from emulsifier import planner as pl
from emulsifier.analysis import describe
from emulsifier.audio import SR


@pytest.fixture(scope="module")
def a():
    return synth.song("a", bpm=120, bars=72, vocals=((8, 64),))


@pytest.fixture(scope="module")
def b():
    return synth.song("b", bpm=126, bars=72, seed=1, drop=8, vocals=((16, 56),))


def test_half_and_double_time():
    assert pl.tempo_match(2.0, 2.0) == (1.0, 0.0)
    assert pl.tempo_match(1.5, 3.0) == (2.0, 0.0)
    assert pl.tempo_match(3.0, 1.5) == (0.5, 0.0)


def test_close_pair_offers_every_style(a, b):
    assert {p.kind for p in pl.choose(a, b, 4)} == {pl.HANDOVER, pl.BRIDGE, pl.ECHO, pl.BLEND}


def test_b_lands_on_its_beat_drop(a, b):
    assert all(p.b_land == (16 if p.kind == pl.BLEND else 8)      # a blend may arrive with the singer instead
               for p in pl.choose(a, b, 4) if p.kind != pl.ECHO)


@pytest.mark.parametrize("other", [dict(bpm=88), dict(bpm=120, meter=3)])
def test_impossible_pairs_fall_back_to_echo(a, other):
    c = synth.song("c", seed=3, bars=72, **other)
    assert {p.kind for p in pl.candidates(a, c)} == {pl.ECHO}


def test_a_full_peak_of_both_songs_is_always_heard(a, b):
    found = pl.candidates(a, b)
    assert found
    for p in found:
        assert any(p.a_in <= s and e <= p.a_exit for s, e, _ in a.peaks)
        assert any(p.b_land <= s and e <= p.b_out for s, e, _ in b.peaks)
        if p.kind != pl.ECHO:
            assert not any(s < p.a_exit < e for s, e, _ in a.peaks)


def test_detuned_or_clashing_songs_do_not_share_notes(a):
    for root in (0.4, 6):
        c = synth.song("c", bpm=122, bars=72, root=root, drop=8, seed=2)
        plans = [p for p in pl.candidates(a, c) if p.kind != pl.ECHO]
        assert plans and all(p.notes_clash for p in plans)


def test_echo_never_leaves_on_a_silent_beat(b):
    stems, beats, down = synth.make(bpm=88, bars=72)
    for i in range(0, 72, 2):       # silence the last beat of every other bar
        lo, hi = (int(beats[i * 4 + k] * SR) for k in (3, 4))
        for s in stems.values():
            s[:, lo:hi] = 0
    a = describe("gaps", sum(stems.values()), stems, beats, down, 4)
    exits = {p.a_exit for p in pl.candidates(a, b)}
    assert exits and all(i % 2 == 0 for i in exits)


def test_song_that_opens_with_its_peak_still_mixes(a):
    assert pl.choose(a, synth.song("hot", bpm=120, bars=72, chorus=((0, 10),), vocals=((0, 72),)))


def test_versions_are_different(a, b):
    plans = pl.choose(a, b, 4)
    assert len({(p.kind, p.a_exit, p.b_land) for p in plans}) == 4


def test_two_versions_start_a_differently(a, b):
    first, second = pl.choose(a, b, 2)
    assert sorted([first.a_in == 0, second.a_in == 0]) == [False, True]
    assert all(p.a_in == 0 or a.bar_time(p.a_in) >= a.duration / 8 for p in (first, second))


def test_beat_driven_songs_do_not_get_a_melodic_blend_first(a, b):
    assert pl.choose(a, b, 1)[0].kind != pl.BLEND
