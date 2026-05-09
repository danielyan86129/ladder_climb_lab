# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Print periodic Ladder-MoB training snapshots.

By default this only prints to stdout. Pass ``--metrics-file`` explicitly if a
run should also be appended to a markdown file.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import time
from datetime import datetime
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


TAGS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Termination/success",
    "Episode_Termination/time_out",
    "Metrics/base_velocity/phase_approach",
    "Metrics/base_velocity/phase_mount",
    "Metrics/base_velocity/phase_climb",
    "Metrics/base_velocity/distance_to_ladder_target",
    "Episode_Reward/top_goal_progress",
    "Episode_Reward/ladder_top_progress",
    "Episode_Reward/ladder_corridor",
    "Episode_Reward/base_height_l2",
    "Episode_Reward/undesired_contacts",
    "Episode_Reward/feet_slide",
)


def latest_event_file(run_dir: Path) -> Path | None:
    existing: list[Path] = []
    for event_file in glob.glob(str(run_dir / "events.out.tfevents.*")):
        path = Path(event_file)
        try:
            path.stat()
        except FileNotFoundError:
            continue
        existing.append(path)
    event_files = sorted(existing, key=lambda p: p.stat().st_mtime)
    return event_files[-1] if event_files else None


def latest_checkpoints(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


def checkpoint_step(checkpoint: Path) -> int:
    try:
        return int(checkpoint.stem.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def latest_scalars(run_dir: Path) -> tuple[int | None, dict[str, float | None]]:
    event_file = latest_event_file(run_dir)
    if event_file is None:
        return None, {tag: None for tag in TAGS}

    acc = EventAccumulator(str(event_file))
    try:
        acc.Reload()
    except Exception:
        return None, {tag: None for tag in TAGS}
    available = set(acc.Tags().get("scalars", []))
    values: dict[str, float | None] = {}
    latest_step: int | None = None
    for tag in TAGS:
        if tag not in available:
            values[tag] = None
            continue
        scalars = acc.Scalars(tag)
        if not scalars:
            values[tag] = None
            continue
        latest_step = max(latest_step or 0, scalars[-1].step)
        values[tag] = scalars[-1].value
    return latest_step, values


def fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4g}"


def snapshot_line(run_dir: Path) -> tuple[int | None, str]:
    step, values = latest_scalars(run_dir)
    checkpoints = latest_checkpoints(run_dir)
    checkpoint = checkpoints[0].name if checkpoints else "none"

    interesting = []
    if (values["Episode_Termination/success"] or 0.0) > 0.0:
        interesting.append("success>0")
    if (values["Metrics/base_velocity/phase_climb"] or 0.0) > 0.05:
        interesting.append("climb-phase")
    if (values["Episode_Reward/ladder_top_progress"] or 0.0) > 0.05:
        interesting.append("ladder-progress")

    note = ", ".join(interesting) if interesting else "watch"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = (
        f"| {now} | `{run_dir.name}` | {step if step is not None else 'n/a'} | `{checkpoint}` | "
        f"{fmt(values['Train/mean_reward'])} | {fmt(values['Episode_Termination/success'])} | "
        f"{fmt(values['Metrics/base_velocity/phase_climb'])} | "
        f"{fmt(values['Episode_Reward/top_goal_progress'])} | "
        f"{fmt(values['Episode_Reward/ladder_top_progress'])} | "
        f"{fmt(values['Metrics/base_velocity/distance_to_ladder_target'])} | {note} |"
    )
    return step, line


def run_eval_video(args: argparse.Namespace, checkpoint: Path) -> None:
    """Record one eval video for the latest checkpoint at a monitor tick."""
    if not args.eval_stage:
        raise ValueError("--eval-stage is required when --eval-latest-on-snapshot is used.")

    prefix = args.eval_prefix or args.run_dir.name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    frame_run_name = f"{prefix}_{checkpoint.stem}_{timestamp}"

    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(args.play_script),
        "-Stage",
        args.eval_stage,
        "-Checkpoint",
        str(checkpoint.resolve()),
        "-VideoLength",
        str(args.eval_video_length),
        "-NumEnvs",
        "1",
        "-Viz",
        args.eval_viz,
        "-FrameRunName",
        frame_run_name,
        "-FrameCount",
        str(args.eval_frame_count),
    ]
    if args.debug_height_scan:
        cmd.append("-DebugHeightScan")

    print(f"[monitor] Recording eval video for {checkpoint.name} as {frame_run_name}", flush=True)
    result = subprocess.run(cmd, cwd=args.repo_root, check=False)
    if result.returncode != 0:
        print(f"[monitor] Eval video failed for {checkpoint.name} with exit code {result.returncode}", flush=True)


def ensure_section(metrics_file: Path) -> None:
    text = metrics_file.read_text(encoding="utf-8") if metrics_file.exists() else ""
    header = "## Auto Monitor Snapshots"
    if header in text:
        return
    with metrics_file.open("a", encoding="utf-8") as f:
        f.write(
            "\n## Auto Monitor Snapshots\n\n"
            "| Time | Run | Step | Checkpoint | Mean Reward | Success | Phase Climb | Top Goal Progress | Ladder Top Progress | Target Dist | Note |\n"
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--metrics-file", type=Path)
    parser.add_argument("--interval-sec", type=int, default=300)
    parser.add_argument("--max-snapshots", type=int, default=0, help="Stop after this many printed snapshots. 0 means unlimited.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--eval-latest-on-snapshot", action="store_true", help="Record one eval video for the latest checkpoint whenever a new monitor snapshot is printed.")
    parser.add_argument("--eval-stage", default="", help="Stage name accepted by play_ladder_mob_checkpoint.ps1.")
    parser.add_argument("--play-script", type=Path, default=Path("scripts/play_ladder_mob_checkpoint.ps1"))
    parser.add_argument("--eval-video-length", type=int, default=300)
    parser.add_argument("--eval-frame-count", type=int, default=6)
    parser.add_argument("--eval-viz", default="none")
    parser.add_argument("--eval-prefix", default="")
    parser.add_argument("--debug-height-scan", action="store_true")
    args = parser.parse_args()
    args.repo_root = Path.cwd()
    if not args.play_script.exists() and Path("ladder_climb_lab/scripts/play_ladder_mob_checkpoint.ps1").exists():
        args.play_script = Path("ladder_climb_lab/scripts/play_ladder_mob_checkpoint.ps1")
    args.play_script = args.play_script.resolve()

    if args.metrics_file is not None:
        args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        ensure_section(args.metrics_file)

    last_step: int | None = None
    printed_snapshots = 0
    while True:
        step, line = snapshot_line(args.run_dir)
        if step != last_step:
            if args.metrics_file is not None:
                with args.metrics_file.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            print(line, flush=True)
            if args.eval_latest_on_snapshot:
                checkpoints = latest_checkpoints(args.run_dir)
                if checkpoints:
                    run_eval_video(args, checkpoints[0])
                else:
                    print("[monitor] No checkpoint found yet; skipping eval video.", flush=True)
            last_step = step
            printed_snapshots += 1
            if args.max_snapshots > 0 and printed_snapshots >= args.max_snapshots:
                break
        if args.once:
            break
        time.sleep(args.interval_sec)


if __name__ == "__main__":
    main()
