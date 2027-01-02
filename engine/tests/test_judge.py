"""The judge's examples must be what their labels say."""

import numpy as np
import pytest

from judge.examples import FAULTS, FPS, LENGTH, T, VOCALS, Heard, fault_example, fit_example, gather
from judge.features import ALL, PAD
from judge.songs import choose


@pytest.fixture(scope="module")
def song():
    """90 s at 120 BPM: drums on beats, two-bar chord loops, and a singer who rests every other bar."""
    rng, n = np.random.default_rng(0), int(90 * FPS)
    h = np.zeros((4, ALL, n), np.uint8)
    t = np.arange(n) / FPS
    h[0][:, (t % .5) < .17] = 200
    for s in (1, 2):
        for bar in range(45):
            k = (t >= bar * 2) & (t < bar * 2 + 2)
            h[s][PAD + (0, 10, 14, 4)[bar % 4] + 24 * s + np.arange(3)[:, None], np.flatnonzero(k)] = 215
    sing = (t % 4) < 2.4
    h[3][PAD + 90:PAD + 96, sing] = 210
    return Heard("x/song", h, np.arange(0, 90, .5), np.arange(0, 90, 2.))


def test_every_fault_can_be_made_and_is_marked(song):
    rng = np.random.default_rng(1)
    for f in FAULTS:
        x = [fault_example(song, rng, f) for _ in range(8)]
        done = [e for e in x if e.kind == f]
        assert len(done) >= 4, f
        for e in done:
            assert e.faults[FAULTS.index(f)].any() and e.faults.sum(1).astype(bool).sum() == 1


def test_a_clean_example_has_no_marks(song):
    rng = np.random.default_rng(2)
    for _ in range(30):
        assert not fault_example(song, rng, "").faults.any()


def test_a_cut_word_is_really_sung(song):
    rng = np.random.default_rng(3)
    for _ in range(10):
        x = fault_example(song, rng, "cut word", False)
        k = np.flatnonzero(x.faults[0]).mean().round().astype(int)
        assert song.sung[song.at(x.layers[VOCALS].source())][k - 5:k - 1].all() or len(x.layers[0].parts) > 1


def test_a_shift_by_bars_is_in_time_but_a_late_one_is_not(song):
    rng = np.random.default_rng(4)
    for kind, timing in (("bars", 0), ("late", 1), ("speed", 1), ("same", 0)):
        xs = [x for x in (fit_example(song, rng, kind) for _ in range(12)) if x.kind == kind and not np.isnan(x.timing)]
        assert xs and all(x.timing == timing for x in xs)


def test_a_moved_pitch_clashes(song):
    rng = np.random.default_rng(5)
    xs = [x for x in (fit_example(song, rng, "pitch") for _ in range(10)) if x.kind == "pitch"]
    assert xs and all(x.harmony == 1 for x in xs)


def test_features_follow_the_recipe(song):
    x = fault_example(song, np.random.default_rng(6), "gap", False)
    a, b, w, g = gather(x)
    k = np.flatnonzero(x.faults[FAULTS.index("gap")])[2:-3]
    assert a.shape[-1] == T and (g[:4][:, k] < -60).all()


def test_hidden_songs_are_never_in_a_batch():
    files = {"old bollywood": [f"o/{i}" for i in range(100)]}
    s = choose(files, {f"o/{i}": str(i // 4) for i in range(100)})
    assert sum(v == "hidden" for v in s.values()) == 10 and sum(v == 3 for v in s.values()) == 10


def test_rhythm_hears_at_which_delay_a_sound_returns():
    import torch
    from judge.model import Rhythm
    clicks = torch.zeros(1, 1, 512)
    clicks[..., ::20] = 1
    heard = Rhythm().overlay(clicks, clicks, range(1, 89))[0, 0, :, 64]
    assert sorted((heard.topk(4).indices + 1).tolist()) == [20, 40, 60, 80]
