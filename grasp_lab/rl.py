"""Reward-only grasp learning (REINFORCE) in the MuJoCo contact simulator.

No pixel labels are used anywhere. The policy sees one camera image, picks a
grasp pixel (or abstains), the physics runs, and the only learning signal is
the outcome: lifted the box (+1), failed lift (-0.5), abstained (-0.1).
Training scenes are fresh random seeds < 10000; evaluation seeds are >= 10000.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from .vision import S, X, Y, scene, observe

N_IN = 7
R_WIN, R_FAIL, R_SKIP = 1.0, -0.5, -0.1
ABSTAIN_INIT = 5.5  # about 5% abstention before any learning


def box_blur(h, r):
    """Mean over a (2r+1)^2 window with edge padding (separable cumsum)."""
    p = np.pad(h, r, mode="edge")
    c = np.cumsum(np.pad(p, ((1, 0), (0, 0))), axis=0)
    p = c[2 * r + 1:] - c[:-(2 * r + 1)]
    c = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
    return (c[:, 2 * r + 1:] - c[:, :-(2 * r + 1)]) / (2 * r + 1) ** 2


def features(im):
    """RGB plus the height channel smoothed at three scales (local context)."""
    h = im[:, :, 3] / 0.04
    f = [(im[:, :, i] - 0.45) * 3 for i in range(3)]
    f += [(box_blur(h, r) - 0.25) * 4 for r in (1, 4, 8)]
    f.append(np.ones_like(h))
    return np.dstack(f)


def sigmoid_free_softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Policy:
    """Per-pixel MLP 7 -> 32 -> 16 -> 1 giving grasp logits, plus a learned abstain logit."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.params = []
        for a, b in [(N_IN, 32), (32, 16), (16, 1)]:
            self.params += [rng.normal(0, 1 / np.sqrt(a), (a, b)), np.zeros(b)]
        self.params.append(np.array([ABSTAIN_INIT]))
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        w1, b1, w2, b2, w3, b3, _ = self.params
        h = np.tanh(x @ w1 + b1)
        k = np.tanh(h @ w2 + b2)
        return (k @ w3 + b3).ravel(), (x, h, k)

    def logits(self, image):
        z, _ = self.forward(features(image).reshape(-1, N_IN))
        return np.append(z, self.params[-1][0])

    def probs(self, image):
        return sigmoid_free_softmax(self.logits(image))

    def decide(self, image, rng=None):
        """rng=None: greedy (best pixel; abstain only if P(abstain) > 50%). Otherwise sample."""
        z = self.logits(image)
        p = sigmoid_free_softmax(z)
        if rng is None:
            a = S * S if p[-1] > .5 else int(np.argmax(z[:-1]))
        else:
            a = int(rng.choice(len(p), p=p))
        goal = None if a == S * S else (float(X.flat[a]), float(Y.flat[a]))
        return dict(action=a, goal=goal, probs=p)

    def step(self, dz, dab, lr=3e-3, cache=None):
        x, h, k = cache
        w1, b1, w2, b2, w3, b3, _ = self.params
        d3 = dz[:, None]
        dk = (d3 @ w3.T) * (1 - k**2)
        dh = (dk @ w2.T) * (1 - h**2)
        grads = [x.T @ dh, dh.sum(0), h.T @ dk, dk.sum(0), k.T @ d3, d3.sum(0), np.array([dab])]
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[:] = .9 * m + .1 * g
            v[:] = .999 * v + .001 * g**2
            p -= lr * (m / (1 - .9**self.t)) / (np.sqrt(v / (1 - .999**self.t)) + 1e-8)

    def save(self, path, **meta):
        np.savez(path, *self.params, meta=json.dumps(meta))

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        pol = cls()
        pol.params = [data[f"arr_{i}"] for i in range(7)]
        return pol, json.loads(str(data["meta"]))


def _episode(job):
    from .physics import run
    seed, domain, goal = job
    return run(scene(seed, domain), goal)["success"]


def _episode_trace(job):
    from .physics import run
    seed, domain, goal = job
    trace = []
    r = run(scene(seed, domain), goal, trace)
    return r["success"], np.round(trace, 5).tolist()


def evaluate(pool, pol, domain, seeds):
    """Greedy policy on held-out seeds. Returns lift / abstain / miss counts."""
    imgs = [observe(scene(s, domain))[0] for s in seeds]
    decisions = [pol.decide(im) for im in imgs]
    wins = pool.map(_episode, [(s, domain, d["goal"]) for s, d in zip(seeds, decisions) if d["goal"]])
    idle = sum(d["goal"] is None for d in decisions)
    return dict(lifts=int(sum(wins)), idle=idle, missed=len(seeds) - idle - int(sum(wins)), n=len(seeds))


def train(domain="random", iters=600, scenes=24, tries=8, out="results/run", seed=0,
          eval_every=25, lr=3e-3, entropy=0.01, workers=None, callback=None, stop=None, show=6):
    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scene_rng = np.random.default_rng(1234)  # same scene seeds for every model: paired comparison
    pol = Policy(seed)
    pool = mp.get_context("forkserver").Pool(workers or min(os.cpu_count() or 1, 20))
    log, evals = [], []
    held = {d: list(range(10000, 10040)) for d in ("fixed", "random", "target", "stress")}
    t0 = time.time()
    for it in range(1, iters + 1):
        if stop is not None and stop.is_set():
            break
        seeds = scene_rng.integers(0, 10000, scenes)
        imgs = [observe(scene(int(s), domain))[0] for s in seeds]
        x = np.stack([features(im) for im in imgs]).reshape(-1, N_IN)
        z, cache = pol.forward(x)
        logits = np.hstack([z.reshape(scenes, S * S), np.full((scenes, 1), pol.params[-1][0])])
        p = sigmoid_free_softmax(logits)
        acts = np.stack([rng.choice(S * S + 1, size=tries, p=p[b]) for b in range(scenes)])
        jobs, where = [], []
        for b in range(scenes):
            for a in acts[b]:
                if a != S * S:
                    jobs.append((int(seeds[b]), domain, (float(X.flat[a]), float(Y.flat[a]))))
                    where.append((b, a))
        wins = iter(pool.map(_episode, jobs, chunksize=4))
        rewards = np.full((scenes, tries), R_SKIP)
        lifted = np.zeros((scenes, tries), bool)
        err = []
        for b in range(scenes):
            for k in range(tries):
                a = acts[b, k]
                if a != S * S:
                    lifted[b, k] = next(wins)
                    rewards[b, k] = R_WIN if lifted[b, k] else R_FAIL
                    s = scene(int(seeds[b]), domain)
                    err.append(1000 * np.hypot(X.flat[a] - s.x, Y.flat[a] - s.y))
        # Leave-one-out baseline per scene, then normalise the batch.
        base = (rewards.sum(1, keepdims=True) - rewards) / (tries - 1)
        adv = rewards - base
        adv /= adv.std() + 1e-6
        dl = np.zeros_like(p)
        for b in range(scenes):
            for k in range(tries):
                g = -p[b].copy()
                g[acts[b, k]] += 1
                dl[b] -= adv[b, k] * g
        ent = -(p * np.log(p + 1e-12)).sum(1, keepdims=True)
        dl += entropy * p * (np.log(p + 1e-12) + ent)  # minimise -entropy
        dl /= scenes * tries
        pol.step(dl[:, :S * S].ravel(), float(dl[:, S * S].sum()), lr, cache)
        log.append(dict(it=it, reward=float(rewards.mean()), lift_rate=float(lifted.mean()),
                        idle_rate=float((acts == S * S).mean()), entropy=float(ent.mean()),
                        mean_error_mm=float(np.mean(err)) if err else None))
        if callback:
            first = [(int(seeds[b]), domain, None if acts[b, 0] == S * S else
                      (float(X.flat[acts[b, 0]]), float(Y.flat[acts[b, 0]]))) for b in range(show)]
            grid = []
            for b, (sd, _, goal), (ok, poses) in zip(range(show), first, pool.map(_episode_trace, first)):
                s = scene(sd, domain)
                grid.append(dict(scene=s.record(), goal=goal, success=bool(ok), poses=poses,
                                 error_mm=None if goal is None else 1000 * float(np.hypot(goal[0] - s.x, goal[1] - s.y))))
            heat = (p[0, :-1] / p[0, :-1].max() * 255).astype(np.uint8)
            callback("iter", dict(metrics=log[-1], grid=grid, heat=heat.tolist(),
                                  rgb=(imgs[0][:, :, :3] * 255).astype(np.uint8).ravel().tolist()))
        if it % eval_every == 0 or it == iters:
            ev = {d: evaluate(pool, pol, d, seeds_) for d, seeds_ in held.items()}
            evals.append(dict(it=it, **ev))
            pol.save(out / "ckpt" / f"it_{it:05d}.npz", domain=domain, it=it)
            pol.save(out / "policy.npz", domain=domain, it=it)
            (out / "log.json").write_text(json.dumps(dict(domain=domain, train=log, evals=evals)))
            if callback:
                callback("eval", evals[-1])
            recent = log[-eval_every:]
            print(f"it {it:4d} | train lift {np.mean([r['lift_rate'] for r in recent]):.3f} "
                  f"idle {np.mean([r['idle_rate'] for r in recent]):.3f} | held-out lifts/40 "
                  + " ".join(f"{d}={ev[d]['lifts']}" for d in ev) + f" | {time.time() - t0:.0f}s", flush=True)
    pool.close()
    pol.save(out / "policy.npz", domain=domain, it=len(log))
    (out / "log.json").write_text(json.dumps(dict(domain=domain, train=log, evals=evals)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="random", choices=["fixed", "random", "target"])
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.domain, a.iters, out=a.out, seed=a.seed)
