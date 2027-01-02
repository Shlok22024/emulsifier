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


def test_half_speed_sections_are_counted_like_the_rest():
    beats = np.arange(200) * 0.43
    mixed = np.concatenate([beats[:60], beats[60:140:2], beats[140:]])
    assert np.allclose(an.steady_tempo(mixed), beats)


def test_stray_half_beats_are_dropped():
    beats = np.arange(100) * 0.57
    assert np.allclose(an.steady_tempo(np.sort(np.append(beats, beats[4:8] + 0.285))), beats)


def test_stray_downbeats_do_not_break_the_bars():
    beats = np.arange(200) * 0.5
    idx, meter = an.build_bars(beats, np.sort(np.append(beats[::4], beats[[42, 46, 90, 94, 98]])))
    assert meter == 4 and (np.diff(idx) == 4).all() and idx[0] == 0


def test_a_really_short_bar_is_followed():
    beats = np.arange(202) * 0.5
    idx, _ = an.build_bars(beats, np.concatenate([beats[:100:4], beats[102::4]]))
    assert sorted(np.diff(idx))[0] == 2 and (np.diff(idx) != 4).sum() == 1


def test_missed_first_beat_is_recovered():
    stems, beats, _ = synth.make(bpm=104, bars=40)
    found = an.recover_start(beats[1:], sum(stems.values()))
    assert len(found) == len(beats) and abs(found[0] - beats[0]) < 0.01


def test_sections_settle_a_divided_tracker():
    beats = np.arange(384) * 0.5
    rng = np.random.default_rng(0)
    parts = {k: np.zeros((2, 192 * 44100), np.float32) for k in ("drums", "bass", "other")}
    for n, first in enumerate(range(0, 384, 48)):       # a new section every 12 bars
        lo, hi = first * 22050, (first + 48) * 22050
        t = np.arange(hi - lo) / 44100
        for k in parts:
            parts[k][:, lo:hi] = (0.05 + 0.2 * (n % 2)) * np.sin(2 * np.pi * 110 * 2 ** ((n * 5 % 12) / 12) * t)
            parts[k][:, lo:hi] += 0.001 * rng.standard_normal(hi - lo)
    wrong = np.arange(2, 384, 4)
    divided = np.sort(np.concatenate([beats[2::4], beats[:120:4]]))
    assert an.settle_downbeat(beats, wrong, 4, divided, parts)[0] == 0
    assert an.settle_downbeat(beats, wrong, 4, beats[2::4], parts)[0] == 2     # tracker certain: keep


def test_lost_count_is_replaced_by_the_click():
    step = 60 / 135
    click = 0.38 + np.arange(560) * step
    rough = np.round(click / 0.02) * 0.02                       # the tracker works in 20 ms steps
    lost = np.concatenate([rough[:200], click[200] + np.arange(60) * step * 1.5, rough[290:]])
    grid = an.click_grid(an.steady_tempo(an.fill_gaps(lost)), lost, click[-1] + 0.3)
    assert np.abs(grid[:, None] - click[None]).min(1).max() < 0.012
    live = np.cumsum(0.44 + 0.02 * np.sin(np.arange(400) / 30)) # a band drifting: leave it alone
    assert np.array_equal(an.click_grid(live, live, live[-1]), live)


def test_a_grid_that_slips_half_a_beat_is_put_back():
    step = 60 / 135
    click = 0.2 + np.arange(600) * step
    slipped = np.concatenate([click[:192] + step / 2, click[193:]])     # as found in a real song
    grid = an.click_grid(slipped, slipped, click[-1] + 0.3, down=click[::6])
    assert np.abs(click[:, None] - grid[None]).min(1).max() < 0.03
