"""Run paired training checkpoints and return measured MuJoCo trajectories."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import secrets
import time
from threading import Lock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from grasp_lab.vision import scene, observe, features, predict
from grasp_lab.network import Network, EPOCHS
from grasp_lab.physics import run

ROOT = Path(__file__).resolve().parent
MODELS = ("fixed", "random")
SCENES = [("target", 10081), ("target", 10000), ("target", 10002),
          ("target", 10005), ("stress", 10003), ("stress", 10081)]


def training_data(domain):
    rng = np.random.default_rng(0)
    batches = []
    for seed in range(400):
        image, mask = observe(scene(seed, domain))
        pixels = features(image)
        batches.extend(rng.choice(pixels[group], 48) for group in (mask, ~mask))
    return np.vstack(batches)


def checkpoints():
    data = {name: training_data(name) for name in MODELS}
    models_by_name = {name: Network(name) for name in MODELS}
    labels = np.tile(np.repeat([1., 0.], 48), 400)
    probes = [scene(seed, domain) for domain, seed in SCENES]
    images = [observe(s)[0] for s in probes]
    for cycle in range(1, EPOCHS + 1):
        models = {}
        for name, x in data.items():
            network = models_by_name[name]
            loss, rewards = network.train_epoch(x, labels)
            trials = []
            for s, image in zip(probes, images):
                goal, count = network.predict(image)
                trace = []
                result = run(s, goal, trace)
                trials.append(dict(goal=goal, count=count, **result, poses=np.round(trace, 6).tolist()))
            models[name] = dict(loss=loss, rewards=rewards, trials=trials)
        yield dict(cycle=cycle, models=models)
    depth = np.array([0., 0., 0., 12., np.log(.7 / .3)])
    results = {}
    for domain in ("fixed", "target", "stress"):
        totals = dict.fromkeys((*MODELS, "depth"), 0)
        for seed in range(10000, 10100):
            s = scene(seed, domain)
            image = observe(s)[0]
            for name, network in models_by_name.items():
                goal, _ = network.predict(image)
                totals[name] += run(s, goal)["success"]
            totals["depth"] += run(s, predict(image, depth))["success"]
        results[domain] = totals
        yield dict(results=results)


class Farm(BaseHTTPRequestHandler):
    sessions = {}
    lock = Lock()

    def do_POST(self):
        with self.lock:
            now = time.monotonic()
            for key, (last, _) in list(self.sessions.items()):
                if now - last > 1800:
                    del self.sessions[key]
            if self.path == "/start":
                key = secrets.token_hex(16)
                self.sessions[key] = (now, checkpoints())
                update = {"key": key}
            else:
                key = self.path.removeprefix("/step/")
                if key not in self.sessions:
                    return self.send_error(410)
                generator = self.sessions[key][1]
                update = next(generator)
                if len(update.get("results", {})) == 3:
                    del self.sessions[key]
                else:
                    self.sessions[key] = (now, generator)
        content = json.dumps(update).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/":
            page = (ROOT / "farm.html").read_text()
            scenes = [dict(domain=d, **scene(i, d).record()) for d, i in SCENES]
            content = page.replace("SCENE_DATA", json.dumps(scenes)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 33843), Farm).serve_forever()
