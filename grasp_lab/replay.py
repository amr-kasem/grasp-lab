"""Render measured trajectories to an offline replay, optionally using EGL."""

import json, io, base64
from pathlib import Path
import mujoco as mj
import numpy as np
from PIL import Image
from .vision import scene, predict, observe
from .physics import run, model


def frames(s, trace, size=(512, 384), close=False):
    m = model(s)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [
        s.x if close else 0,
        s.y if close else 0,
        0.165 if close else 0.105,
    ]
    cam.distance = 0.41 if close else 0.59
    cam.azimuth = 112
    cam.elevation = -16 if close else -24
    with mj.Renderer(m, width=size[0], height=size[1]) as r:
        for q in trace:
            d.qpos[:] = q
            mj.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            yield Image.fromarray(r.render())


def encode(im):
    stream = io.BytesIO()
    im.save(stream, format="WEBP", quality=84)
    return "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode()


def main():
    weights = json.loads(Path("results/weights.json").read_text())
    trials = []
    for domain, seed in [
        ("target", 10081),
        ("target", 10000),
        ("target", 10002),
        ("stress", 10003),
    ]:
        s = scene(seed, domain)
        image, _ = observe(s)
        case = dict(
            seed=seed,
            domain=domain,
            rgb=encode(Image.fromarray((image[:, :, :3] * 255).astype("uint8"))),
            height=encode(
                Image.fromarray(
                    np.clip(image[:, :, 3] * 5000 + 28, 0, 255).astype("uint8")
                )
            ),
        )
        for k in ["fixed", "random"]:
            g = predict(image, np.array(weights[k]))
            trace = []
            outcome = run(s, g, trace)
            if seed == 10081:
                if k == "random":
                    next(frames(s, trace[-1:], (1024, 1152), True)).save(
                        "docs/lift.png"
                    )
                next(frames(s, trace[-1:], (960, 720))).save("docs/" + k + ".png")
            case[k] = dict(
                goal=g,
                **outcome,
                images=[encode(im) for im in frames(s, trace if g else trace[:1])]
            )
        trials.append(case)
    tmpl = Path("docs/template.html").read_text()
    Path("docs/index.html").write_text(
        tmpl.replace("/*DATA*/", json.dumps(trials)).replace(
            "/*SUMMARY*/", Path("results/summary.json").read_text()
        )
    )


if __name__ == "__main__":
    main()
