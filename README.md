# Grasp Lab

Reward-only grasp learning in a MuJoCo contact simulator. A small per-pixel network sees an overhead camera image, picks a grasp pixel (or abstains), and learns only from whether the box was lifted (REINFORCE, no pixel labels).

Two models train side by side on identical scenes: one on a **fixed** look, one on **randomized** colours. They are compared on held-out scenes, including random colours, mass/friction changes and camera error.

## Run

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python test_env.py
```

- http://127.0.0.1:33844 : live training farm (fixed vs randomized, running in front of you)
- http://127.0.0.1:33844/test : test environment for any saved checkpoint (build a scene, watch the policy and physics)

Train from the command line: `.venv/bin/python -m grasp_lab.rl --domain random --iters 400 --out results/run1`

## Layout

- `grasp_lab/rl.py` training (REINFORCE), policy, evaluation
- `grasp_lab/vision.py` scenes, camera model; `grasp_lab/physics.py` MuJoCo grasp
- `test_env.py`, `live.html`, `test.html` the web apps
- `farm.py`, `farm.html` the earlier supervised-pixel farm, kept for reference
