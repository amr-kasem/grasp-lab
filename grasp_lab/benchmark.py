"""Reproducible paired evaluation. All seeds and predictions are exported."""

import json, csv, argparse, platform
from pathlib import Path
import numpy as np
from .vision import scene, train, predict, observe


def evaluate(output, n=100, start=10000, count=400):
    import mujoco
    from .physics import run

    if start < count or n < 1 or count < 1:
        raise ValueError("Require disjoint training/test seeds and positive counts")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    models = {k: train(k, count) for k in ["fixed", "random"]}
    # Fixed 20 mm height cutoff with the same spatial filter and mask gate.
    models["depth"] = np.array([0.0, 0.0, 0.0, 12.0, np.log(0.7 / 0.3)])
    (output / "weights.json").write_text(
        json.dumps({k: v.tolist() for k, v in models.items()}, indent=2)
    )
    rows = []
    for domain in ["fixed", "target", "stress"]:
        for i in range(start, start + n):
            s = scene(i, domain)
            im, _ = observe(s)
            for name, w in models.items():
                g = predict(im, w)
                outcome = run(s, g)
                rows.append(
                    dict(
                        domain=domain,
                        model=name,
                        **s.record(),
                        gx=g[0] if g else None,
                        gy=g[1] if g else None,
                        score=g[2] if g else None,
                        **outcome,
                    )
                )
    with (output / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = {}
    for domain in ["fixed", "target", "stress"]:
        for name in models:
            subset = [x for x in rows if x["domain"] == domain and x["model"] == name]
            win = sum(x["success"] for x in subset)
            skip = sum(x["gx"] is None for x in subset)
            results[f"{domain}_{name}"] = dict(
                trials=n, lifts=win, rejected=skip, failed_lifts=n - win - skip
            )
    meta = dict(
        python=platform.python_version(),
        mujoco=mujoco.__version__,
        numpy=np.__version__,
        train_count=count,
        start=start,
        results=results,
    )
    (output / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="runs/latest")
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--train-count", type=int, default=400)
    args = p.parse_args()
    evaluate(args.output, args.trials, args.start, args.train_count)


if __name__ == "__main__":
    main()
