import numpy as np
import pytest

import synth
from emulsifier import analysis as an
from emulsifier.audio import SR, load, loudness, save


def test_loudness_reference():
    t = np.arange(SR * 5) / SR
    tone = np.tile(np.sin(2 * np.pi * 997 * t), (2, 1)).astype(np.float32)
    assert loudness(tone * 10 ** (-23 / 20)) == pytest.approx(-23, abs=0.15)


def test_grid_recovers_from_quantised_and_missing_beats():
    stems, beats, _ = synth.make(bpm=123.4, drift=0.004)
    rough = np.round((beats + 0.012) * 50) / 50
    rough = np.delete(rough, [40, 41, 90])
    grid = an.align_to_drums(an.smooth_grid(an.fill_gaps(rough)), stems["drums"])
    assert len(grid) == len(beats)
    assert np.abs(grid - beats)[:-1].max() < 0.008


def test_missing_downbeats_are_filled():
    beats = np.arange(65) * 0.5
    down = np.delete(beats[::4], [3, 7])
    idx, meter = an.build_bars(beats, down)
    assert meter == 4 and list(idx) == list(range(0, 65, 4))


def test_key_vocals_and_peak():
    s = synth.song(root=9, mode="minor", vocals=((8, 56),))
    assert s.key == "A minor"
    assert s.vocal[:8].max() == 0 and s.vocal[8:56].min() == 1 and s.vocal[56:].max() == 0
    assert any(a <= 17 and 23 <= b <= 28 for a, b, _ in s.peaks)


def test_beat_drop_is_found():
    s = synth.song(drop=8)
    assert int(np.argmax(s.arrival)) == 8 and s.phrase == 0


def test_stems_add_up_to_mix():
    s = synth.song()
    assert np.abs(sum(s.stems.values()) - s.mix).max() < 1e-5


@pytest.mark.models
@pytest.mark.parametrize("bpm", [92.0, 128.0])
def test_real_models_find_the_beat(tmp_path, bpm):
    stems, beats, _ = synth.make(bpm=bpm, bars=24, chorus=((8, 16),), vocals=((4, 20),))
    save(tmp_path / "a.flac", sum(stems.values()))
    mix = load(tmp_path / "a.flac")
    raw, _ = an.detect_beats(mix)
    parts = an.separate(mix)
    assert parts["drums"].shape == mix.shape
    grid = an.align_to_drums(an.smooth_grid(an.fill_gaps(raw)), parts["drums"])
    error = np.abs(grid[:, None] - beats[None]).min(1)
    assert np.median(error) < 0.010
    assert 60 / np.median(np.diff(grid)) == pytest.approx(bpm, rel=0.01)
