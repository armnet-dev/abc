# Red-on-green stacking with two YAM arms

This directory contains all Armnet changes to [ABC at d0832d1](https://github.com/amazon-far/abc/tree/d0832d12651d1b260a652861a14648dc5f3660c7).
We load ABC's empty bimanual scene and YAM assets, add two free 50 mm cubes
in memory and use MuJoCo directly. The task, expert, grader and policies are
ours, not an official ABC benchmark. **Simulation only.**

The right arm stacks red on green. The left arm moves its wrist camera to
an oblique view of the workspace. The scripted expert knows the starting
cube poses; the learned policy controls **both** arms from home using only
three RGB streams and measured joint/gripper state. The steering actor also
gets elapsed time. No scripted prefix or simulator object state is supplied
to the learned controllers.

## Replay the [published checkpoint](https://huggingface.co/armnet/abc_yam_stack_red_on_green_diffusion_v1)

Use Linux with a CUDA 12.9-compatible NVIDIA driver, EGL, FFmpeg shared
libraries, and `uv`. Use a separate environment for these scripts; upstream
ABC training dependencies are not required.

```bash
git clone https://github.com/armnet-dev/abc.git
cd abc/dsrl_sim2real_experiments
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend=cu129 -r requirements.txt
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python ../prepare.py --sim-package i2rt_yam
hf download armnet/abc_yam_stack_red_on_green_diffusion_v1 \
  --revision 80d8c0cf74345f9daabea15f40a2ff506b2d1513 --local-dir checkpoints
python run.py --mode dsrl --seed 103 --out outputs/steered
python run.py --mode bc --seed 103 --out outputs/base
STACK_DSRL_TEST=checkpoints python -m unittest -v test_stack test_dsrl
```

Use a fresh `--out` for each invocation. A single reset writes a three-view
MP4 (top, left wrist, right wrist), a JSONL result and an NPZ of pre-command
poses and applied controls. For a scripted preview use
`python stack.py --seed 0 --out outputs/expert`. The preview sends commands
every 17 physics steps; collection and learned policies use 25 steps (20 Hz).

## Evaluation

```bash
python run.py --mode bc   --suite --out outputs/bc_suite
python run.py --mode dsrl --suite --out outputs/dsrl_suite
```

`run.py` evaluates for 12 s without early stopping. `stack.py` grades at
500 Hz: after grasp, lift and transport, red must rest on green on the table,
within 10 mm horizontally, settled and clear of both arms throughout the last
second. Suite runs save per-layout controls and results without videos.

Original run, stable stacks (frozen BC → episode-100 DSRL):

- BC demonstration resets 1–50: **1/50 → 28/50**.
- Fresh in-range resets 101–110: **1/10 → 5/10**.
- Paired resets 101–110 with both cubes shifted −45 mm in Y: **0/10 → 0/10**.

Across these layouts that is **2/70 → 33/70**. BC uses one seeded Gaussian
noise sequence per layout, shared across each fresh/shifted pair. DSRL uses
the deterministic actor. These results are from one training seed; the
shifted layouts remain unsolved. Small rendering or numerical differences
can change closed-loop outcomes. No hardware transfer has been tested.

## Reproduce training

Download the [50 scripted demonstrations](https://huggingface.co/datasets/armnet/abc_yam_stack_red_on_green_sim_scripted_v1)
or generate them locally with `python collect.py` followed by `python dataset.py`
in this directory. Generation needs fresh `raw/` and `release/` paths; it
audits the exported LeRobot v3 frames against the recordings. Substitute
`"$PWD/release"` for `"$PWD/data"` below if generating locally.

```bash
hf download armnet/abc_yam_stack_red_on_green_sim_scripted_v1 --repo-type dataset \
  --revision ff355a22cba18dc5c5badc92b744122d70047610 --local-dir data
bash train_bc.sh "$PWD/data" --smoke
bash train_bc.sh "$PWD/data"
```

`--smoke` checks the training transform, processors, forward pass and
checkpoint reload without optimizer steps. `train_bc.py` fits the bounds on
the training set. `policy.py` registers the `actuator_diffusion` LeRobot
plugin. BC trains for 6,000 steps on two observations (224 × 168 RGB and
14 coordinates, left then right). Joint targets are relative to the last
measurement with per-offset min/max scaling; grippers are absolute fractions.
Each 16-step sample uses 10 DDIM iterations. Execute slots 1–8 before
replanning; slot 0 corresponds to the previous observation.

Train a new actor on the published BC weights, then evaluate it:

```bash
python run.py --mode train --episodes 100 --out outputs/learner
python run.py --mode dsrl --actor outputs/learner/actor_100.safetensors \
  --suite --out outputs/new_suite
```

To use a newly trained base instead, pass
`--bc outputs/stack_h16/checkpoints/006000/pretrained_model` to **both**
commands. Keep each actor paired with the base it trained against.

`dsrl.py` freezes BC and uses SAC (`sac.py`) to steer its initial noise.
One 14-value row is repeated 16 times, permuted across all 224 entries
with a fixed permutation and projected to norm √224 when nonzero. The
Manchester-style sparse reward is −1 per decision, 0 on stable success.
Timeouts bootstrap from the actual final observation. Training uses resets
1001–1100, with deterministic validation on 201–210 every 25 episodes.
Validation never enters replay. Exports contain only actor weights and
the permutation, not optimizer state or a replay buffer.
