"""Calibrated overhead orthographic RGB + height camera. SI units throughout."""

from dataclasses import dataclass, asdict
import numpy as np

S = 80
PITCH = 0.004
X, Y = np.meshgrid(
    (np.arange(S) - (S - 1) / 2) * PITCH, ((S - 1) / 2 - np.arange(S)) * PITCH
)


@dataclass
class Scene:
    x: float
    y: float
    width: float
    length: float
    mass: float
    friction: float
    color: list
    background: list
    noise: float
    shift: list
    seed: int

    def record(self):
        return asdict(self)


def scene(seed, domain):
    if domain not in ("fixed", "random", "target", "stress"):
        raise ValueError(domain)
    r = np.random.default_rng(seed)
    x, y = r.uniform(-0.098, 0.098, 2)
    w, l = r.uniform(0.033, 0.059, 2)
    mass, mu = 0.075, 1.0
    color, bg = [0.91, 0.19, 0.09], [0.22, 0.29, 0.37]
    noise, shift = 0.001, [0.0, 0.0]
    if domain != "fixed":
        color = r.uniform(0.09, 0.96, 3).tolist()
        bg = r.uniform(0.12, 0.76, 3).tolist()
        noise = r.uniform(0.001, 0.008)
        shift = r.uniform(-0.004, 0.004, 2).tolist()
    if domain in ("target", "stress"):
        mass = r.uniform(0.045, 0.155)
        mu = r.uniform(0.35, 1.05)
        shift = r.uniform(-0.009, 0.009, 2).tolist()
        noise = r.uniform(0.005, 0.011)
    if domain == "stress":
        shift = r.uniform(-0.032, 0.032, 2).tolist()
    return Scene(x, y, w, l, mass, mu, color, bg, noise, shift, seed)


def observe(s):
    r = np.random.default_rng(s.seed + 54823)
    xx = X - s.x - s.shift[0]
    yy = Y - s.y - s.shift[1]
    mask = (abs(xx) < s.width / 2) & (abs(yy) < s.length / 2)
    rgb = np.where(mask[..., None], s.color, s.background)
    light = 1 + r.uniform(-1, 1) * X * s.noise * 320
    rgb = np.clip(rgb * light[..., None] + r.normal(0, s.noise * 4, rgb.shape), 0, 1)
    height = mask * 0.04 + r.normal(0, s.noise, mask.shape)
    return np.dstack((rgb, height)), mask


def features(im):
    # One local depth filter suppresses independent range noise.
    h = np.pad(im[:, :, 3], 1, mode="edge")
    avg = sum(h[i : i + S, j : j + S] for i in range(3) for j in range(3)) / 9
    return np.dstack(
        ((im[:, :, :3] - 0.45) * 3, (avg - 0.02) / 0.04, np.ones_like(avg))
    )


def train(domain, n=400, seed=0):
    """Balanced foreground/background examples, L2 logistic regression by Newton steps."""
    if domain not in ("fixed", "random"):
        raise ValueError("Training domain must be fixed or random")
    if n <= 0:
        raise ValueError("Need training scenes")
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        im, mask = observe(scene(i + seed, domain))
        a = features(im)
        samples.extend(rng.choice(a[m], size=48) for m in (mask, ~mask))
    x = np.vstack(samples)
    y = np.tile(np.repeat([1.0, 0.0], 48), n)
    w = np.zeros(5)
    for _ in range(16):
        p = sigmoid(x @ w)
        grad = x.T @ (p - y) + len(y) * 0.003 * w
        h = x.T @ ((p * (1 - p))[:, None] * x) + len(y) * 0.003 * np.eye(5)
        w -= np.linalg.solve(h, grad)
    return w


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def predict(im, weights):
    prob = sigmoid(features(im) @ weights)
    mask = prob > 0.70
    if not 18 <= mask.sum() <= 420:
        return None
    return (
        float(np.median(X[mask])),
        float(np.median(Y[mask])),
        float(prob[mask].mean()),
    )
