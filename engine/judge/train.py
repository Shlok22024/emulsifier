"""Trains the judge: python -m judge.train <fault|fit> <minutes> <batch numbers...>"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from emulsifier.analysis import MODELS

from .examples import FAULTS, Heard, fault_example, fit_example, gather
from .features import DEVICE
from .model import disguise, fault_judge, fit_judge, layer_power, to_input, to_net
from .prepare import file_for
from .songs import artist, TRAINING, members

WHERE = MODELS / "judge"
SIZE = 32
VERSION = "-v2"                            # v2: rendered practice and a sense of rhythm
REAL = 16                                 # of them rendered as real audio


def listen(names) -> list:
    songs = []
    for n in names:
        if file_for(n).exists():
            with np.load(file_for(n)) as f:
                songs.append(Heard(n, f["heard"], f["beats"], f["down"]))
    return [s for s in songs if s.end - s.start > 40 and len(s.down) > 8]


def evenly(songs) -> np.ndarray:
    """Chance of each song: groups equal, and artists equal within a group as far as songs allow."""
    who = [(s.name.split("/")[0], artist(TRAINING / s.name) or s.name) for s in songs]
    w = np.array([1 / who.count(k) ** .5 for k in who])
    for g in {k[0] for k in who}:
        i = np.array([k[0] == g for k in who])
        w[i] /= w[i].sum()
    return w / w.sum()


class Practice:
    """Rendered passages of the training songs. `held` gives the ones that are never trained on."""

    def __init__(self, task, batches, held):
        from .exam import EACH, HELD, PRACTICE
        fit = task == "fit"
        k = [i for i in range(sum(EACH)) if (i >= EACH[0]) == fit and (i % HELD == 0) == held]
        names = [n for b in batches for n in members(b) if (PRACTICE / (n.replace("/", "__") + ".npz")).exists()]
        heard, y, self.kind = [], [], []
        for n in names:
            with np.load(PRACTICE / (n.replace("/", "__") + ".npz")) as f:
                heard.append(f["heard"][k])
                y.append(f["answer" if fit else "faults"][k])
                self.kind += list(f["kind"][k])
        self.heard, self.y = np.concatenate(heard), np.concatenate(y)
        p = evenly([SimpleNamespace(name=n) for n in names])
        self.p = np.repeat(p, len(k)) / len(k)

    def draw(self, rng, n):
        k = rng.choice(len(self.p), n, p=self.p)
        return torch.from_numpy(self.heard[k]), torch.from_numpy(self.y[k])


def make(task, songs, p, seed, practice=None):
    rng = np.random.default_rng(seed)
    if practice:
        arrays, who, y = make(task, songs, p, seed + 5 * 10 ** 8)
        n = SIZE - REAL
        heard, truth = practice.draw(rng, REAL)
        return [a[:n] for a in arrays], who[:n], torch.cat([y[:n], truth]), heard
    xs = [(fault_example if task == "fault" else fit_example)(songs[rng.choice(len(songs), p=p)], rng) for _ in range(SIZE)]
    arrays = [torch.from_numpy(np.stack(v)) for v in zip(*(gather(x) for x in xs))]
    if task == "fault":
        y = torch.from_numpy(np.stack([x.faults for x in xs]))
        who = torch.tensor([[float(l.stem == 3) for l in x.layers] + [0.] * (8 - len(x.layers)) for x in xs])
    else:
        y = torch.tensor([[x.timing, x.harmony] for x in xs], dtype=torch.float32)
        who = torch.tensor([[float(s) for s in x.side] + [0.] * (8 - len(x.side)) for x in xs])
    return arrays, who, y


def inputs(task, arrays, who):
    p = layer_power(*(a.to(DEVICE, non_blocking=True) for a in arrays))
    who = who.to(DEVICE)[:, :, None, None]
    second = (p * who).sum(1)
    first = p.sum(1) if task == "fault" else (p * (1 - who)).sum(1)
    return to_input(torch.stack([first, second], 1))


def loss_of(task, out, y):
    y = y.to(DEVICE)
    if task == "fault":
        y = F.max_pool1d(y, 4)
        return F.binary_cross_entropy_with_logits(out, y, pos_weight=torch.full((len(FAULTS), 1), 4., device=DEVICE))
    known = ~torch.isnan(y)
    return F.binary_cross_entropy_with_logits(out[known], y[known])


def train(task, minutes, batches, tag):
    songs = listen([n for b in batches for n in members(b)])
    p = evenly(songs)
    torch.manual_seed(0)
    model = (fault_judge if task == "fault" else fit_judge)().to(DEVICE)
    print(f"{task}: {len(songs)} songs, {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M weights", flush=True)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=.02)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998), use_buffers=True)
    scaler = torch.amp.GradScaler(DEVICE)
    start, step, track = time.time(), 0, []
    practice = Practice(task, batches, held=False)
    print(f"{len(practice.p)} rendered passages", flush=True)
    with ThreadPoolExecutor(6) as pool:
        waiting = [pool.submit(make, task, songs, p, 10 ** 6 + i, practice) for i in range(12)]
        made = len(waiting)
        while (spent := (time.time() - start) / 60) < minutes:
            arrays, who, y, heard = waiting.pop(0).result()
            waiting.append(pool.submit(make, task, songs, p, 10 ** 6 + made, practice))
            made += 1
            for g in opt.param_groups:
                g["lr"] = 1.2e-3 * min(1, (step + 1) / 300) * (.5 + .5 * np.cos(np.pi * min(1, spent / minutes))) + 1e-6
            with torch.autocast(DEVICE, torch.float16):
                out = model(disguise(torch.cat([inputs(task, arrays, who), to_net(heard)])))
            loss = loss_of(task, out.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            scaler.step(opt)
            scaler.update()
            average.update_parameters(model)
            track.append(loss.item())
            step += 1
            if step % 250 == 0:
                print(f"{spent:.1f} min step {step} loss {np.mean(track[-250:]):.4f}", flush=True)
    WHERE.mkdir(parents=True, exist_ok=True)
    torch.save(average.module.state_dict(), WHERE / f"{task}-{tag}.pt")
    print(f"saved {task}-{tag}.pt after {step} steps", flush=True)


if __name__ == "__main__":
    numbers = [int(b) for b in sys.argv[3:]]
    train(sys.argv[1], float(sys.argv[2]), numbers, "b" + "".join(map(str, numbers)) + VERSION)
