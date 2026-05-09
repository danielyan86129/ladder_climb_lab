# Ladder Climb Lab

Isaac Lab extension for training Unitree Go2 ladder approach and climbing policies.

This repo is intentionally separate from the main `IsaacLab` checkout. It contains the task definitions, custom MDP terms, generated ladder terrain, PPO configs, and helper scripts used for the ladder-climbing experiments.

## Current Direction

The current active line follows the teacher-training recipe from **Robust Ladder Climbing with a Quadrupedal Robot** (`arXiv:2409.17731`):

- teacher observation groups include proprioception, IMU history, height/terrain scan, and privileged state;
- generated ladder geometry is randomized through reset events and terrain curriculum;
- the policy is trained toward a top goal beyond the ladder, not an explicit rung-by-rung command;
- monitor jobs periodically export eval videos for visual inspection.

## Experiment Iterations

### Static ladder task

Initial ladder tasks used a fixed USD ladder asset and direct reward shaping for approach, first-rung contact, and climb height. This was useful for scene setup and debugging but did not scale well. The robot often approached, stopped, fell, or jittered because the task was too sparse and too staged.

### Better walking pretraining

We added Go2 walking tasks and rough/plane tuning to get a more stable base gait. This improved approach behavior but did not solve ladder mounting. The main lesson was that walking competence alone is not enough for ladder contact transitions.

### Walk-These-Ways style MoB task

We created `ladder_mob`, a separate manager-based task family, to avoid mixing new experiments into the earlier `ladder_climb_lab_env_cfg.py` path. This introduced command/phase ideas, teacher observations, and curriculum scripts. The staged approach/mount/climb setup helped approach behavior, but did not generalize to reliable rung climbing.

### Robust Ladder Climbing teacher with ramp

The ramp/support-board teacher task was the first clearly promising result. It used a dense top-goal objective and reset diversity. The robot learned to climb a simplified ramp-like support toward the top, and eval videos showed real upward movement.

### Generated physical ladder terrain

We transitioned from ramp/support board to actual generated ladder geometry. This added:

- terrain-generated ladder tiles;
- randomized ladder inclination, width, rung spacing, rung radius, and goal pose;
- replay/support starts to explore a wider state distribution;
- analytic generated-ladder height scan aligned to the generated geometry;
- TensorBoard contact diagnostics separated from true termination criteria.

This line is still ongoing. So far it shows approach and base interaction, but has not achieved robust top-goal success on ladder rungs. Failure modes include rear-leg airtime during attempted climb, conservative low-contact behavior, and poor front/rear support sequencing.

## Run Details

Operational commands, current run notes, checkpoints, monitor commands, and important local paths are kept in [RUN_DETAILS.md](RUN_DETAILS.md). The README intentionally stays at the experiment-design level.

## Next Branch: LiDAR-Style Scan

The next planned branch replaces the yaw-stabilized height map with a LiDAR-style input:

- depth is the distance from a body-mounted sensor to the first hit point;
- resolution increases from `10cm` to `5cm`;
- a second semantic channel marks hit class: `0 = undefined`, `1 = floor`, `2 = ladder`;
- depth and semantics are concatenated as a two-channel scan before entering the teacher model.

This is intended to reduce ambiguity in the current analytic height-map input and expose whether scan points are floor or ladder/rung geometry.
