# Ladder Climb Lab Run Details

This file contains operational details for local runs. The top-level README keeps only the high-level experiment narrative.

## Current Active Run

Previous generated-ladder run name:

```text
genlad_forwardtarget_bodycontact050_from6650
```

Key changes in this run:

- added `body_forward_to_target` reward so the body forward axis points toward the top target;
- changed body contact from instant failure to sustained-contact termination after `0.50s`;
- kept body/base/low-base contact diagnostics as metrics.

Early metrics improved, but later training regressed toward low curriculum levels and zero success. This suggests the body-contact termination may be too punitive for messy but useful ladder contact.

## LiDAR-Style Depth + Semantic Branch

New stage name:

```text
paper-teacher-generated-ladder-lidar
```

Task IDs:

```text
Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-v0
Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-Play-v0
```

Experiment directory:

```text
logs\rsl_rl\ladder_mob_go2_paper_teacher_generated_ladder_lidar
```

Observation change:

- replaces the generated-ladder 10 cm height map with a 5 cm scan;
- scan footprint is `2.0m x 1.0m`, so the grid is `41 x 21`;
- first channel is depth from a body-mounted sensor to the analytic first hit point;
- second channel is semantic class: `0 = undefined`, `1 = floor`, `2 = ladder/platform`;
- the two channels are flattened as `41 * 21 * 2 = 1722` scan values before IMU and goal inputs.

## Common Commands

Run commands from:

```powershell
cd C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab
```

Use the Isaac Lab Python environment:

```powershell
C:\Users\yajie\env_isaaclab\Scripts\python.exe
```

## Recent Important Tasks

Use the `Stage` value with `scripts\train_ladder_mob_stage.ps1` and `scripts\play_ladder_mob_checkpoint.ps1`. Use the Isaac task ID directly with `scripts\rsl_rl\train.py`, `scripts\rsl_rl\play.py`, or other Isaac Lab tooling.

| Purpose | Script `-Stage` | Train task ID | Play task ID | Experiment directory |
| --- | --- | --- | --- | --- |
| Current LiDAR depth + semantic generated-ladder teacher | `paper-teacher-generated-ladder-lidar` | `Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-v0` | `Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_paper_teacher_generated_ladder_lidar` |
| Generated physical ladder teacher before LiDAR branch | `paper-teacher-generated-ladder` | `Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-v0` | `Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_paper_teacher_generated_ladder` |
| Ramp/support-board teacher that first showed strong climbing | `paper-teacher-ramp` | `Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-v0` | `Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_paper_teacher_ramp` |
| Easy real-ladder/support curriculum teacher | `paper-teacher-easy` | `Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-v0` | `Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_paper_teacher_easy` |
| Earlier top-goal ramp teacher | `teacher-top-goal-ramp` | `Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-v0` | `Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_teacher_top_goal_ramp` |
| Earlier staged approach policy | `approach` | `Isaac-Ladder-MoB-Approach-Unitree-Go2-v0` | `Isaac-Ladder-MoB-Approach-Unitree-Go2-Play-v0` | `logs\rsl_rl\ladder_mob_go2_approach` |

### List Tasks

```powershell
C:\Users\yajie\env_isaaclab\Scripts\python.exe .\scripts\list_envs.py
```

### Train Generated-Ladder Teacher

The stage name still uses `paper-teacher-generated-ladder` for compatibility with the scripts; it means the **Robust Ladder Climbing with a Quadrupedal Robot** teacher setup.

```powershell
.\scripts\train_ladder_mob_stage.ps1 `
  -Stage paper-teacher-generated-ladder `
  -RunName genlad_experiment_name `
  -Checkpoint "C:\path\to\checkpoint.pt" `
  -MaxIterations 15000 `
  -NumEnvs 4096 `
  -NoVideo
```

### Train LiDAR/Semantic Generated-Ladder Teacher

This branch changes the teacher observation size, so do not resume from older generated-ladder checkpoints unless the checkpoint was trained with this same LiDAR/semantic model.

```powershell
.\scripts\train_ladder_mob_stage.ps1 `
  -Stage paper-teacher-generated-ladder-lidar `
  -RunName genlad_lidar_depth_semantic_v1_scratch `
  -MaxIterations 15000 `
  -NumEnvs 4096 `
  -NoResume `
  -NoVideo
```

### Play a Checkpoint in UI

```powershell
.\scripts\play_ladder_mob_checkpoint.ps1 `
  -Stage paper-teacher-generated-ladder `
  -Checkpoint "C:\path\to\model.pt" `
  -NumEnvs 1 `
  -Viz kit `
  -DebugHeightScan
```

### Record Eval Video and Frames

```powershell
.\scripts\play_ladder_mob_checkpoint.ps1 `
  -Stage paper-teacher-generated-ladder `
  -Checkpoint "C:\path\to\model.pt" `
  -VideoLength 300 `
  -NumEnvs 1 `
  -Viz none `
  -FrameRunName eval_name `
  -FrameCount 6 `
  -DebugHeightScan
```

### Monitor a Training Run

```powershell
C:\Users\yajie\env_isaaclab\Scripts\python.exe .\scripts\tools\monitor_ladder_mob_run.py `
  --run-dir "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab\logs\rsl_rl\ladder_mob_go2_paper_teacher_generated_ladder\RUN_NAME" `
  --interval-sec 1800 `
  --eval-latest-on-snapshot `
  --eval-stage paper-teacher-generated-ladder `
  --eval-video-length 300 `
  --eval-frame-count 6 `
  --eval-prefix paper_teacher_generated_ladder_eval `
  --debug-height-scan
```

### tmux Helpers

The long-running training/monitor setup has used a tmux session named `ladder_mob`:

```powershell
powershell -ExecutionPolicy Bypass -Command ". $PROFILE; tmux list-windows -t ladder_mob"
powershell -ExecutionPolicy Bypass -Command ". $PROFILE; tmux attach -t ladder_mob"
```

## Important Paths

Task config:

```text
source/ladder_climb_lab/ladder_climb_lab/tasks/manager_based/ladder_mob/ladder_mob_env_cfg.py
```

MDP terms:

```text
source/ladder_climb_lab/ladder_climb_lab/tasks/manager_based/ladder_mob/mdp/
```

PPO config:

```text
source/ladder_climb_lab/ladder_climb_lab/tasks/manager_based/ladder_mob/agents/rsl_rl_ppo_cfg.py
```

Custom teacher model:

```text
source/ladder_climb_lab/ladder_climb_lab/tasks/manager_based/ladder_mob/models.py
```

Generated eval videos:

```text
C:\Users\yajie\robot_climb_ladder_issac\outputs\ladder_mob_eval_videos
```
