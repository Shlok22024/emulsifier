import numpy as np
import pytest

import synth
from emulsifier import planner as pl
from emulsifier.__main__ import short_title
from emulsifier.audio import SR
from emulsifier.analysis import describe
from emulsifier.render import CEILING, _automation, _grids, pickup_time, render, vocal_stop, warp


@pytest.fixture(scope="module")
def pair():
    return (synth.song("a", bpm=120, bars=72, drift=0.004, vocals=((8, 64),)),
            synth.song("b", bpm=126, bars=72, drift=0.004, seed=1, drop=8, vocals=((16, 56),)))


def plan(a, b, kind):
    return max((p for p in pl.candidates(a, b) if p.kind == kind), key=lambda p: p.score)


def hits(x, expected):
    """Offset in ms of the sharpest rise near each expected sample."""
    env = np.sqrt(np.convolve(x.mean(0) ** 2, np.ones(64) / 64, "same"))
    rise = np.maximum(0, env[128:] - env[:-128])
    out = []
    for e in expected.astype(int):
        lo = max(0, e - 64 - 1300)
        out.append((lo + np.argmax(rise[lo:e - 64 + 1300]) - (e - 64)) / SR * 1000)
    return np.array(out)


def test_warp_follows_a_drifting_grid():
    stems, beats, _ = synth.make(bpm=120, drift=0.02, bars=12)
    src, dst = beats * SR, np.arange(len(beats)) * 0.52 * SR
    y = warp(stems["drums"], src, dst)
    moved = hits(y, dst[1:-1] + y.shape[1] - dst[-1]) - hits(stems["drums"], src[1:-1])
    assert np.abs(moved).max() < 10 and np.abs(np.median(moved)) < 4


@pytest.mark.parametrize("kind", [pl.HANDOVER, pl.BRIDGE, pl.ECHO])
def test_mix(pair, kind):
    a, b = pair
    p = plan(a, b, kind)
    mix = render(a, b, p)
    x, s, e = mix.audio, int(mix.start * SR), int(mix.end * SR)
    assert np.isfinite(x).all() and np.abs(x).max() <= CEILING + 1e-6
    assert x.shape[1] / SR <= pl.MAX_TOTAL
    # The ending fades to silence.
    if p.b_out < b.bars:
        assert np.abs(x[:, -200:]).max() < 1e-3

    if kind == pl.ECHO:
        return
    # Every beat keeps landing on time, straight through both joins.
    _, _, dst = _grids(a, b, p)
    resume = b.downbeats[p.b_land + p.tail]
    before = (a.beats[:a.downbeats[p.a_exit]][-8:] - a.bar_time(p.a_exit)) * SR + s
    after = (b.beats[resume + 1:resume + 9] - b.beats[resume]) * SR + e
    off = hits(x, np.concatenate([before, s + dst, after]))
    # A few hits may read wrong because the detector can grab a chord change instead of a drum.
    assert np.mean(np.abs(off) < 8) > 0.93 and np.median(np.abs(off)) < 6
    # No dip: any second in the transition is close to the level around it.
    part = x[:, s - 8 * SR:e + 8 * SR]
    level = 10 * np.log10((part[:, :part.shape[1] // SR * SR].reshape(2, -1, SR) ** 2).mean((0, 2)))
    assert level.min() > np.median(level) - 6


def test_both_beats_line_up(pair):
    a, b = pair
    p = plan(a, b, pl.HANDOVER)
    src_a, src_b, dst = _grids(a, b, p)
    grid = dst[p.lead * 4 + 1:-1] + 529
    gap = hits(warp(a.stems["drums"], src_a, dst), grid) - hits(warp(b.stems["drums"], src_b, dst), grid)
    assert np.abs(gap).max() < 8


def with_vocals(phrases):
    """A 120 BPM song whose singer is heard only during these (first beat, end beat) spans."""
    stems, beats, down = synth.make(bpm=120, bars=72, vocals=())
    t = np.arange(stems["vocals"].shape[1]) / SR
    time = lambda beat: np.interp(beat, np.arange(len(beats)), beats)
    on = sum(((t >= time(s)) & (t < time(e))).astype(np.float32) for s, e in phrases)
    stems["vocals"] = np.tile(0.1 * np.sin(2 * np.pi * 440 * t) * on, (2, 1)).astype(np.float32)
    return describe("sung", sum(stems.values()), stems, beats, down, 4)


@pytest.mark.parametrize("phrases, expected", [
    ([(100, 191), (204, 240)], 7.75),               # long pause at the landing: stop there
    ([(100, 191), (195, 195.12), (204, 240)], 7.75),    # a tiny blip does not count as singing
    ([(100, 190), (191, 198), (199, 240)], 9.5),    # sings across the landing: finish that line
])
def test_singer_stops_at_the_end_of_a_line(phrases, expected):
    b = synth.song("b", bpm=126, bars=72, drop=8, vocals=((20, 56),))
    p = pl.Plan(pl.HANDOVER, 0, 40, 8, 8, 8, 48)
    assert vocal_stop(with_vocals(phrases), b, p) == pytest.approx(expected, abs=0.06)


def test_singer_makes_way_for_the_next_singer():
    a = with_vocals([(100, 190), (191, 198), (199, 240)])
    b = synth.song("b", bpm=126, bars=72, drop=8, vocals=((9, 56),))
    assert vocal_stop(a, b, pl.Plan(pl.HANDOVER, 0, 40, 8, 8, 8, 48)) <= 9


@pytest.mark.parametrize("early", [0.0, 0.6, 1.4])      # in beats
def test_riff_leads_in_without_drums(pair, early):
    stems, beats, down = synth.make(bpm=120, bars=72, drop=8)
    stems["other"][:, :int((beats[32] - early * 0.5) * SR)] = 0
    b = describe("riff", sum(stems.values()), stems, beats, down, 4)
    assert pickup_time(b, 8) == pytest.approx(b.beats[32] - early * 0.5, abs=0.06)

    # Loud drum hits just before the landing must not reach the mix, but the notes must.
    a, p = pair[0], plan(*pair, pl.ECHO)
    p = pl.Plan(pl.ECHO, p.a_in, p.a_exit, 0, 0, 8, 48)
    before = render(a, b, p)
    lo, hi = int((beats[32] - 1) * SR), int((beats[32] - 0.05) * SR)
    stems["drums"][:, lo:hi] += 0.3 * np.random.default_rng(0).standard_normal((2, hi - lo)).astype(np.float32)
    noisy = describe("noisy", sum(stems.values()), stems, beats, down, 4)
    after = render(a, noisy, p)
    s, e = int((after.end - 1) * SR), int((after.end - 0.05) * SR)
    assert np.abs(after.audio[:, s:e] - before.audio[:, s:e]).max() < 0.02
    if early:
        lead = before.audio[:, int((before.end - 0.2) * SR):int((before.end - 0.05) * SR)]
        assert np.abs(lead).max() > 0.02


@pytest.mark.parametrize("kind", [pl.HANDOVER, pl.BRIDGE])
@pytest.mark.parametrize("clash", [False, True])
@pytest.mark.parametrize("intro", [False, True])
def test_drums_and_bass_never_all_stop(kind, clash, intro):
    p = pl.Plan(kind, 0, 40, 8, 4, 8, 40, notes_clash=clash, intro=intro)
    gain_a, gain_b = _automation(p)
    t = np.linspace(0, 12, 500)
    at = lambda g, s: np.interp(t, *zip(*g[s]))
    # B's drums only count once B has landed: before that they may be a sparse intro.
    drums = at(gain_a, "drums") + np.where(t >= 8, at(gain_b, "drums"), 0)
    assert drums.min() >= 0.95
    if clash:
        assert (np.minimum(at(gain_a, "bass"), at(gain_b, "bass")) < 0.5).all()


def test_names():
    assert short_title("05 Beat It") == "Beat It"
    assert short_title("Don Miguelo - Y que Fue_ (AJAY Adams Family Halloween Edit Intro)") == "Y Que Fue"
    assert short_title("99 Problems") == "99 Problems"
    assert short_title("1-03 Niggas in Paris") == "Niggas In Paris"
    assert short_title("01 - Artist - Song [Remastered]") == "Song"


def test_echo_leaves_out_a_line_that_just_started():
    from emulsifier.render import last_line_end
    s = synth.song(bpm=120, bars=40, vocals=((0, 40),))
    t = s.bar_time(20)
    s.stems["vocals"][:, int((t - 1.2) * SR):int((t - 0.5) * SR)] = 0      # pause, then a new line
    assert last_line_end(s, 20) == pytest.approx(t - 1.2, abs=0.05)
    assert last_line_end(s, 10) is None                                   # no pause: leave it alone


def test_tempo_slide_moves_hits_exactly_and_lands_on_the_beat():
    from emulsifier.render import _grids, respace
    a = synth.song("a", bpm=140, bars=72, vocals=((8, 40),))
    b = synth.song("b", bpm=105, bars=72, seed=1, drop=0, vocals=((4, 60),))
    p = pl.slides(a, b)[0]
    src_a, _, dst = _grids(a, b, p)
    speeds = np.diff(dst[:p.lead * 4 + 1])
    assert (np.diff(speeds) > 0).all()                              # slows steadily, no jump
    assert speeds[-1] == pytest.approx(60 / 105 * SR, rel=0.02)     # and arrives at B's tempo
    clicks = np.zeros_like(a.stems["drums"])
    for s in src_a:
        clicks[:, int(s):int(s) + 400] = 0.5
    y = np.abs(respace(clicks, src_a, dst)).max(0)
    for t in dst[1:p.lead * 4]:
        at = int(t) + int(0.012 * SR)
        near = np.flatnonzero(y[at - 2000:at + 2000] > 0.25)
        assert abs(near[0] - 2000) < 0.004 * SR
    mix = render(a, b, p)
    assert np.abs(mix.audio).max() <= CEILING + 1e-4


def test_tempo_slide_is_only_made_on_request():
    a, b = synth.song("a", bpm=140, bars=72), synth.song("b", bpm=105, bars=72, seed=1, drop=0)
    assert pl.slides(a, b) and {p.kind for p in pl.candidates(a, b)} == {pl.ECHO}


def test_long_bass_notes_survive_a_tempo_slide():
    """Cutting a low note in the middle was heard as jitter and static."""
    from scipy.signal import butter, sosfiltfilt
    from emulsifier.render import EDGE, _grids, slide_beat
    a = synth.song("a", bpm=140, bars=72, vocals=((8, 40),))
    b = synth.song("b", bpm=105, bars=72, seed=1, drop=0, vocals=((4, 60),))
    src, _, dst = _grids(a, b, pl.slides(a, b)[0])
    notes, hats = np.zeros_like(a.stems["drums"]), np.zeros_like(a.stems["drums"])
    rng = np.random.default_rng(0)
    for lo, hi in zip((a.beats[:-4:4] * SR).astype(int), (a.beats[4::4] * SR).astype(int)):
        t = np.arange(hi - lo)
        notes[:, lo:hi] = 0.4 * np.sin(2 * np.pi * 55 * t / SR) * np.minimum(1, t / 200) * np.minimum(1, t[::-1] / 2000)
    for k in (a.beats[:-1] * SR).astype(int):
        hats[:, k:k + 1500] = 0.1 * rng.standard_normal(1500) * np.exp(-np.arange(1500) / 300)
    a.stems["drums"], a.stems["bass"] = notes + hats, np.zeros_like(notes)
    band = butter(4, [75, 178], "band", fs=SR, output="sos")
    stray = lambda x: 10 * np.log10((sosfiltfilt(band, x.mean(0)) ** 2).mean() / (x ** 2).mean())
    out = slide_beat(a, src, dst)[0][:, EDGE:int(dst[28])]
    assert stray(out) < stray((notes + hats)[:, int(src[0]):int(src[28])]) + 3


def test_melodic_blend_never_has_two_singers():
    from emulsifier.render import _grids, blend_voices
    a = synth.song("a", bpm=135, bars=72, vocals=((4, 40), (46, 70)))
    b = synth.song("b", bpm=134, bars=72, seed=1, drop=12, vocals=((14, 60),))
    p = pl.blend(a, b, a.bar_time(4), a.bar_time(43), b.bar_time(12), b.bar_time(50), 4, 3)
    stop, enter = blend_voices(a, b, p)
    assert p.a_exit + p.lead == 43 and p.b_land == 12
    assert stop == pytest.approx(1, abs=0.1) and stop <= enter <= 6.05     # A ends at bar 40, B sings at 14
    mix = render(a, b, p)
    assert np.abs(mix.audio).max() <= CEILING + 1e-4
    with pytest.raises(ValueError):         # A sings straight through here
        blend_voices(a, b, pl.blend(a, b, a.bar_time(4), a.bar_time(30), b.bar_time(12), b.bar_time(50), 4, 3))


def test_bass_lines_swap_in_a_blend():
    plan = pl.Plan(pl.BLEND, 0, 20, 4, 4, 12, 50, notes_clash=True)
    gain_a, gain_b = _automation(plan, 1.0, 4.0)
    for t in np.linspace(0, 8, 400):
        both = [np.interp(t, *zip(*g["bass"])) for g in (gain_a, gain_b)]
        assert min(both) < 0.55
