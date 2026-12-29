"""Pixel classifier with supervised updates and a sampled grasp policy."""
import numpy as np
from .vision import X, Y, scene, observe, features, sigmoid
from .physics import run

EPOCHS = 48


class Network:
    def __init__(self, domain):
        self.domain = domain
        self.rng = np.random.default_rng(42)
        self.params = []
        for a, b in [(5, 24), (24, 12), (12, 1)]:
            self.params.extend([self.rng.normal(0, 1 / np.sqrt(a), (a, b)), np.zeros(b)])
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x):
        w, b, u, c, v, d = self.params
        h = np.tanh(x @ w + b)
        k = np.tanh(h @ u + c)
        return (k @ v + d).ravel(), (x, h, k)

    def update(self, cache, gradient):
        x, h, k = cache
        delta = gradient[:, None]
        gradients = []
        for layer, inp in [(4, k), (2, h), (0, x)]:
            gradients[:0] = [inp.T @ delta, delta.sum(axis=0)]
            if layer:
                delta = (delta @ self.params[layer].T) * (1 - inp**2)
        self.step += 1
        for p, g, m, v in zip(self.params, gradients, self.m, self.v):
            m[:] = .9 * m + .1 * g
            v[:] = .999 * v + .001 * g**2
            p -= .003 * (m / (1 - .9**self.step)) / (np.sqrt(v / (1 - .999**self.step)) + 1e-8)

    def predict(self, image):
        z, _ = self.forward(features(image).reshape(-1, 5))
        prob = sigmoid(z).reshape(X.shape)
        mask = prob > .70
        count = int(mask.sum())
        if not 18 <= count <= 420:
            return None, count
        return (float(np.median(X[mask])), float(np.median(Y[mask])), float(prob[mask].mean())), count

    def train_epoch(self, data, labels):
        order = self.rng.permutation(len(data))
        losses = []
        for batch in np.array_split(order, 16):
            y = labels[batch]
            z, cache = self.forward(data[batch])
            losses.append(np.mean(np.logaddexp(0, z) - y * z))
            self.update(cache, (sigmoid(z) - y) / len(y))
        rewards = []
        for seed in self.rng.choice(400, 4, replace=False):
            s = scene(int(seed), self.domain)
            image, _ = observe(s)
            # Sample a grasp pixel or abstain. The abstention logit is fixed.
            x = features(image)[::2, ::2].reshape(-1, 5)
            z, cache = self.forward(x)
            logits = np.append(z, 3.)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            action = self.rng.choice(len(probs), p=probs)
            if action == len(z):
                reward = -.5
            else:
                row, col = np.unravel_index(action, (40, 40))
                goal = (X[2*row, 2*col], Y[2*row, 2*col])
                reward = 1 if run(s, goal)["success"] else -1
            rewards.append(reward)
            # Gradient of -reward * log P(action).
            probs[action] -= 1
            self.update(cache, reward * probs[:-1])
        return float(np.mean(losses)), rewards
