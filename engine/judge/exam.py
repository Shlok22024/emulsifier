"""The exam: passages of the hidden songs, damaged as real audio, that the judge has never heard.

python -m judge.exam make             renders the exam once
python -m judge.exam practice 0 1 2   renders passages of the training songs in the same way, to practise on
python -m judge.exam check <tag>      tests the judge on held-back training passages only
python -m judge.exam <tag>            marks fault-<tag>.pt and fit-<tag>.pt
"""

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

if {"make", "practice"} & set(sys.argv) or os.environ.get("JUDGE_CPU"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                      # many small jobs: the processor is enough

import numpy as np
import torch

from emulsifier.analysis import hear
from emulsifier.audio import SR, load

from .examples import FAULTS, FPS, LENGTH, T, Heard, fault_example, fit_example
from .features import DEVICE, PAD, ROWS, STEMS, encode, power
from .prepare import HEARD, file_for
from .songs import TRAINING, members

EXAM = HEARD / "exam"
PRACTICE = HEARD / "practice"
EACH, HELD = (96, 54), 6                 # fault and fit passages per training song; every sixth is never trained on
FIT_KINDS = ("same", "bars", "bars", "bars", "late", "late", "speed", "pitch", "pitch", "bars, pitch")
N = int(LENGTH * SR)


def play(stem, layer) -> np.ndarray:
    """One layer as audio."""
    from python_stretch.Signalsmith import Stretch
    out, edge = np.zeros((2, N + SR), np.float32), int(.006 * SR)
    ramp = np.linspace(0, 1, 2 * edge, dtype=np.float32)
    for i, (t, s, rate) in enumerate(layer.parts):
        stop = layer.parts[i + 1][0] if i + 1 < len(layer.parts) else LENGTH
        margin = .2
        a, b = int((s - margin * rate) * SR), int((s + (stop - t + margin) * rate) * SR)
        x = np.zeros((2, b - a), np.float32)
        lo, hi = max(a, 0), min(b, stem.shape[1])
        if hi > lo:
            x[:, lo - a:hi - a] = stem[:, lo:hi]
        if abs(rate - 1) > 1e-4 or layer.pitch:
            tool = Stretch(1)
            tool.preset(2, SR)
            tool.setTimeFactor(rate)
            tool.setTransposeSemitones(layer.pitch / 2)
            x = tool.process(x)
        skip, want, at = int(margin * SR), int((stop - t) * SR), int(t * SR)
        first = skip - edge if at else skip
        y = x[:, first:skip + want + edge].copy()
        if at:
            y[:, :2 * edge] *= ramp
        y[:, -2 * edge:] *= 1 - ramp
        out[:, at - (skip - first):at - (skip - first) + y.shape[1]] += y
    gain = np.interp(np.arange(N) / SR, np.arange(T) / FPS, 10 ** (np.maximum(layer.gain, -90) / 20))
    return out[:, :N] * gain.astype(np.float32)


def render(x, stems):
    """(everything, singer) for a fault example, or (one side, other side)."""
    both = np.zeros((2, 2, N), np.float32)
    for i, l in enumerate(x.layers):
        y = play(stems[STEMS[l.stem]], l)
        if x.side:
            both[x.side[i]] += y
        else:
            both[0] += y
            if STEMS[l.stem] == "vocals":
                both[1] += y
    return both


def seen(audio, reference) -> np.ndarray:
    return np.stack([encode(power(a), reference)[PAD:PAD + ROWS, :T] for a in audio])


def sit(name: str, practice=False) -> None:
    where = PRACTICE if practice else EXAM
    out = where / (name.replace("/", "__") + ".npz")
    if out.exists():
        return
    torch.set_num_threads(1)
    with np.load(file_for(name)) as f:
        song, reference = Heard(name, f["heard"], f["beats"], f["down"]), float(f["reference"])
    mix = load(TRAINING / name)
    _, _, stems = hear(TRAINING / name, mix)
    stems["other"] = mix - stems["drums"] - stems["bass"] - stems["vocals"]
    rng = np.random.default_rng(zlib.crc32((name + "practice" * practice).encode()))
    if practice:
        tests = [fault_example(song, rng) for _ in range(EACH[0])] + [fit_example(song, rng) for _ in range(EACH[1])]
    else:
        tests = [fault_example(song, rng, f, e) for f, e in [("", False)] * 3 + [("", True)] * 4 + [(f, None) for f in FAULTS for _ in range(2)]]
        tests += [fit_example(song, rng, k) for k in FIT_KINDS]
    heard = np.stack([seen(render(x, stems), reference) for x in tests])
    where.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part.npz")
    np.savez(part, heard=heard, fit=np.array([bool(x.side) for x in tests]), kind=np.array([x.kind for x in tests]),
             faults=np.stack([x.faults for x in tests]), answer=np.array([[x.timing, x.harmony] for x in tests], np.float32))
    part.replace(out)
    print("rendered", name[:60], flush=True)


# ---------- marking ----------

def run(model, heard, size=32):
    from .model import to_net
    with torch.inference_mode(), torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
        return torch.cat([model(to_net(heard[i:i + size])).float().cpu() for i in range(0, len(heard), size)]).numpy()


def get(task, tag):
    from .model import fault_judge, fit_judge
    from .train import WHERE
    m = (fault_judge if task == "fault" else fit_judge)()
    m.load_state_dict(torch.load(WHERE / f"{task}-{tag}.pt", map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()


def auc(score, truth):
    a, b = score[truth == 1], score[truth == 0]
    return float((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean()) if len(a) and len(b) else np.nan


def best_cut(score, truth):
    cuts = np.unique(np.quantile(score, np.linspace(.02, .98, 97)))
    return float(cuts[np.argmax([(score[truth == 1] > c).mean() + (score[truth == 0] <= c).mean() for c in cuts])])


def settle(models, batches):
    """Where to draw the line for each answer, from rendered passages of the training songs that were not trained on,
    never from the exam."""
    from .train import Practice
    cuts = {}
    for task, model in models.items():
        held = Practice(task, batches, held=True)
        score, truth = run(model, held.heard), held.y
        if task == "fault":
            score, truth = score.max(-1), truth.max(-1)
        cuts[task] = []
        for i in range(score.shape[1]):
            k = ~np.isnan(truth[:, i])
            cuts[task].append(best_cut(score[k, i], truth[k, i]))
            print(f"held back, {task} {i}: AUC {auc(score[k, i], truth[k, i]):.2f}, {int(truth[k, i].sum())} bad of {k.sum()}")
    return cuts


def mark(tag):
    batches = [int(c) for c in tag.split("-")[0][1:]]
    models = {t: get(t, tag) for t in ("fault", "fit")}
    cuts = settle(models, batches)
    papers = []
    for n in members("hidden"):
        f = EXAM / (n.replace("/", "__") + ".npz")
        if f.exists():
            with np.load(f) as z:
                papers.append((n, {k: z[k] for k in z.files}))
    col = lambda key, fit: np.concatenate([d[key][d["fit"] == fit] for _, d in papers])
    who = lambda fit: np.concatenate([[n.split("/")[0]] * int((d["fit"] == fit).sum()) for n, d in papers])
    result = {"tag": tag, "songs": len(papers), "cuts": cuts}
    o, kind, marks, group = run(models["fault"], col("heard", False)), col("kind", False), col("faults", False), who(False)
    top = o.max(-1)
    clean = np.array([k.startswith("clean") for k in kind])
    print(f"\n{tag}: {len(papers)} hidden songs. Right = average of faults found and good passages passed\n"
          f"{'fault':15}{'right':>7}{'found':>7}{'passed':>8}{'AUC':>6}{'placed':>8}   old / new / western")
    for i, f in enumerate(FAULTS):
        use = (kind == f) | clean
        hit = top[:, i] > cuts["fault"][i]
        def right(k): return (hit[k & (kind == f)].mean() + (~hit[k & clean]).mean()) / 2
        at = o[:, i].argmax(-1) * 4 / FPS
        good = [marks[j, i][max(0, int((at[j] - 1) * FPS)):int((at[j] + 1) * FPS)].any() for j in np.flatnonzero((kind == f) & hit)]
        g = [right(group == x) for x in ("old bollywood", "new bollywood", "western")]
        result[f] = dict(right=right(use), found=hit[kind == f].mean(), passed=(~hit[clean]).mean(), auc=auc(top[use, i], (kind == f)[use] * 1),
                         placed=np.mean(good) if good else np.nan, groups=g)
        r = result[f]
        print(f"{f:15}{r['right']:7.0%}{r['found']:7.0%}{r['passed']:8.0%}{r['auc']:6.2f}{r['placed']:8.0%}   " + " / ".join(f"{v:.0%}" for v in g))
    flagged = (top > np.array(cuts["fault"])).any(1)
    print("good passages with any false alarm:", {k: f"{flagged[kind == k].mean():.0%} of {(kind == k).sum()}" for k in np.unique(kind[clean])})
    result["false alarm"] = flagged[clean].mean()
    o, kind, y, group = run(models["fit"], col("heard", True)), col("kind", True), col("answer", True), who(True)
    for i, f in enumerate(("out of time", "notes clash")):
        k = ~np.isnan(y[:, i])
        hit = o[:, i] > cuts["fit"][i]
        def right(k): return (hit[k & (y[:, i] == 1)].mean() + (~hit[k & (y[:, i] == 0)]).mean()) / 2
        g = [right(k & (group == x)) for x in ("old bollywood", "new bollywood", "western")]
        result[f] = dict(right=right(k), auc=auc(o[k, i], y[k, i]), groups=g)
        print(f"{f:15}{right(k):7.0%}   AUC {auc(o[k, i], y[k, i]):.2f}   " + " / ".join(f"{v:.0%}" for v in g))
        for q in np.unique(kind[k]):
            for a in (0, 1):
                j = k & (kind == q) & (y[:, i] == a)
                if j.any():
                    print(f"    {q:12} truth {'bad ' if a else 'good'} called bad {hit[j].mean():.0%} of {j.sum()}")
    result["average"] = float(np.mean([result[f]["right"] for f in (*FAULTS, "out of time", "notes clash")]))
    print(f"average right {result['average']:.1%}; good passages with a false alarm {result['false alarm']:.0%}")
    (EXAM / f"result-{tag}.json").write_text(json.dumps(result, default=float, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(sit, [n for n in members("hidden") if file_for(n).exists()]))
    elif sys.argv[1] == "practice":
        names = [n for b in sys.argv[2:] for n in members(int(b)) if file_for(n).exists()]
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(sit, names, [True] * len(names)))
    elif sys.argv[1] == "check":
        settle({t: get(t, sys.argv[2]) for t in ("fault", "fit")}, [int(c) for c in sys.argv[2].split("-")[0][1:]])
    else:
        mark(sys.argv[1])
