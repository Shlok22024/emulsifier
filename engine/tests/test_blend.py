import numpy as np
import pytest

import synth
from emulsifier import planner as pl
from emulsifier.analysis import ROOT, analyse
from emulsifier.blend import THINNEST, blends
from emulsifier.render import blend_voices


@pytest.fixture(scope="module")
def pair():
    a = synth.song("a", bpm=135, bars=90, vocals=((6, 48), (53, 84)))
    b = synth.song("b", bpm=134, bars=90, seed=1, drop=12, vocals=((14, 60),))
    return a, b


def test_blend_is_found_in_the_pause(pair):
    a, b = pair
    found = blends(a, b)
    assert found
    for p in found:
        meet = p.a_exit + p.lead
        assert 47 <= meet <= 54 or meet >= 83       # only where A's singer rests
        stop, enter = blend_voices(a, b, p)
        assert stop <= enter


def test_no_blend_without_a_pause_or_a_matching_tempo(pair):
    a, b = pair
    endless = synth.song("endless", bpm=135, bars=90, vocals=((0, 90),))
    assert blends(endless, b) == []
    assert blends(a, synth.song("far", bpm=100, bars=90, seed=2, vocals=((14, 60),))) == []


def test_can_cut_never_starts_at_the_beginning(pair):
    plans = pl.choose(*pair, 2, can_cut=True)
    assert len(plans) == 2 and all(p.a_in > 0 for p in plans)


SONGS = {name: next((ROOT / "songs").glob(pattern), None)
         for name, pattern in (("khair", "*Khair Mangda*"), ("chunar", "*Chunar*"))}


@pytest.mark.skipif(not all(SONGS.values()), reason="needs the songs, which are not in the repository")
def test_engine_finds_the_blends_shlok_approved():
    """Given only the two songs, no times. Approved by ear on 2027-01-01."""
    khair, chunar = (analyse(SONGS[n]) for n in ("khair", "chunar"))
    near = lambda song, bar, seconds, slack: abs(song.bar_time(bar) - seconds) <= slack

    plans = pl.choose(khair, chunar, 2, can_cut=True)
    assert all(p.kind == pl.BLEND for p in plans)
    for p in plans:
        assert near(khair, p.a_in, 40, 4)                       # music or lyrics, 0:37-0:43
        assert near(khair, p.a_exit + p.lead, 132, 6)           # the pause after 2:08
    assert any(near(chunar, p.b_land, 29.6, 3) for p in plans)  # guitar, then lyrics
    assert any(near(chunar, p.b_land, 108, 6) for p in plans)   # the beat drop

    plans = pl.choose(chunar, khair, 4, can_cut=True)
    found = [p for p in blends(chunar, khair, False) if near(chunar, p.a_exit + p.lead, 141, 10)]
    assert plans[0].kind == pl.BLEND
    for landing in (43.0, 136.4):                               # the voice, and the chorus
        assert any(near(khair, p.b_land, landing, 1) for p in found)
