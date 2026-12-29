"""Interactive test environment for trained grasp policies.

    .venv/bin/python test_env.py          then open http://127.0.0.1:33844

Pick any saved checkpoint, build any scene (random seed, or place and tune the
box yourself), and watch the policy decide and the MuJoCo physics play out.
"""
import base64
import json
import os
import threading
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from grasp_lab import rl
from grasp_lab.physics import run
from grasp_lab.rl import Policy
from grasp_lab.vision import S, Scene, X, Y, observe, scene

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
POLICIES = {}


def load(run_name, ckpt):
    path = RESULTS / run_name / ("policy.npz" if ckpt == "final" else f"ckpt/{ckpt}")
    path = path.resolve()
    if RESULTS.resolve() not in path.parents or not path.exists():
        raise ValueError("unknown checkpoint")
    key = (str(path), path.stat().st_mtime)
    if key not in POLICIES:
        POLICIES[key] = Policy.load(path)[0]
    return POLICIES[key]


def make_scene(spec):
    if "domain" in spec and "x" not in spec:
        return scene(int(spec["seed"]), spec["domain"])
    keys = ("x", "y", "width", "length", "mass", "friction", "color", "background", "noise", "shift", "seed")
    s = Scene(**{k: spec[k] for k in keys})
    s.x = float(np.clip(s.x, -.098, .098)); s.y = float(np.clip(s.y, -.098, .098))
    return s


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def test(body):
    pol = load(body["run"], body["ckpt"])
    s = make_scene(body["scene"])
    image, _ = observe(s)
    rng = np.random.default_rng() if body.get("mode") == "sample" else None
    d = pol.decide(image, rng)
    trace = []
    result = run(s, d["goal"], trace)
    p = d["probs"]
    return dict(
        scene=s.record(), goal=d["goal"], p_abstain=float(p[-1]), p_chosen=float(p[d["action"]]),
        pixel=None if d["goal"] is None else [d["action"] // S, d["action"] % S],
        error_mm=None if d["goal"] is None else 1000 * float(np.hypot(d["goal"][0] - s.x, d["goal"][1] - s.y)),
        success=result["success"], min_lift_mm=result["min_lift_mm"],
        rgb=b64(image[:, :, :3] * 255), height=b64(np.clip(image[:, :, 3] / .06, 0, 1) * 255),
        heat=b64(p[:-1] / p[:-1].max() * 255), poses=np.round(trace, 5).tolist(),
    )


def bench(body):
    pol = load(body["run"], body["ckpt"])
    n = min(int(body.get("n", 100)), 300)
    rng = np.random.default_rng() if body.get("mode") == "sample" else None
    lifts = idle = 0
    for seed in range(20000, 20000 + n):  # unseen by training (<10000) and by the held-out evals
        s = scene(seed, body["domain"])
        d = pol.decide(observe(s)[0], rng)
        if d["goal"] is None:
            idle += 1
        else:
            lifts += run(s, d["goal"])["success"]
    return dict(n=n, lifts=lifts, idle=idle, missed=n - lifts - idle)


def runs():
    out = {}
    for log in sorted(RESULTS.glob("*/log.json")):
        name = log.parent.name
        out[name] = dict(ckpts=sorted(p.name for p in (log.parent / "ckpt").glob("*.npz")),
                         domain=json.loads(log.read_text()).get("domain"))
    return out


MODELS = ("fixed", "random")


class Trainer:
    """Trains the fixed-look and randomized-look models side by side on identical scenes."""

    def __init__(self):
        self.running = 0
        self.reset()

    def reset(self):
        self.m = {k: dict(metrics=[], evals=[], latest=None, latest_it=0, error=None) for k in MODELS}
        self.stop, self.pace, self.run, self.iters = threading.Event(), 0.0, None, 0

    def start(self, body):
        if self.running:
            raise ValueError("training is already running")
        self.reset()
        n = 1
        while any((RESULTS / f"live{n}_{k}").exists() for k in MODELS):
            n += 1
        self.run, self.iters = f"live{n}", int(min(max(int(body.get("iters", 300)), 10), 2000))
        self.pace = float(body.get("pace", 0))
        self.running = len(MODELS)
        workers = max(1, (os.cpu_count() or 2) // 2)
        for k in MODELS:
            threading.Thread(target=self._work, args=(k, workers), daemon=True).start()
        return self.state({}, {})

    def _work(self, name, workers):
        m = self.m[name]

        def cb(kind, payload):
            if kind == "iter":
                m["metrics"].append(payload["metrics"])
                m["latest"], m["latest_it"] = payload, payload["metrics"]["it"]
                if self.pace:
                    self.stop.wait(self.pace)
            else:
                m["evals"].append(payload)
        try:
            rl.train(name, self.iters, out=RESULTS / f"{self.run}_{name}", callback=cb, stop=self.stop, workers=workers)
        except Exception as e:
            m["error"] = repr(e)
        self.running -= 1

    def state(self, since, seen):
        out = {}
        for k, m in self.m.items():
            out[k] = dict(metrics=m["metrics"][since.get(k, 0):], evals=m["evals"], error=m["error"],
                          latest=m["latest"] if m["latest_it"] != seen.get(k, 0) else None)
        return dict(running=bool(self.running), run=self.run, iters=self.iters, pace=self.pace, models=out)


TRAINER = Trainer()


class Handler(BaseHTTPRequestHandler):
    def reply(self, content, kind="application/json", code=200):
        if not isinstance(content, bytes):
            content = json.dumps(content).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            self.reply((ROOT / "live.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/test":
            self.reply((ROOT / "test.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/train/state":
            q = dict(kv.split("=") for kv in query.split("&") if "=" in kv)
            self.reply(TRAINER.state({k: int(q.get("s_" + k, 0)) for k in MODELS}, {k: int(q.get("n_" + k, 0)) for k in MODELS}))
        elif path == "/runs":
            self.reply(runs())
        elif path == "/log" and query.startswith("run="):
            f = (RESULTS / Path(query[4:]).name / "log.json")
            self.reply(f.read_bytes()) if f.exists() else self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/train/start":
                out = TRAINER.start(body)
            elif self.path == "/train/stop":
                TRAINER.stop.set()
                out = {}
            elif self.path == "/train/pace":
                TRAINER.pace = float(body["pace"])
                out = {}
            else:
                out = {"/test": test, "/bench": bench}[self.path](body)
            self.reply(out)
        except Exception as e:  # report to the page instead of dropping the connection
            self.reply({"error": str(e)}, code=400)


if __name__ == "__main__":
    print("Live farm on http://127.0.0.1:33844  ·  test environment on http://127.0.0.1:33844/test")
    ThreadingHTTPServer(("127.0.0.1", 33844), Handler).serve_forever()
