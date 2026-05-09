"""Compare latest TensorBoard scalar values for two RSL-RL runs."""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Termination/base_contact",
    "Episode_Reward/base_height_l2",
    "Episode_Reward/track_lin_vel_xy_exp",
    "Episode_Reward/track_ang_vel_z_exp",
    "Episode_Reward/feet_air_time",
    "Episode_Reward/feet_slide",
    "Episode_Reward/joint_deviation_thigh",
    "Episode_Reward/joint_deviation_calf",
    "Episode_Reward/foot_clearance",
    "Episode_Reward/flat_orientation_l2",
    "Episode_Reward/dof_pos_limits",
    "Episode_Reward/undesired_contacts",
    "Metrics/base_velocity/error_vel_xy",
    "Metrics/base_velocity/error_vel_yaw",
    "Curriculum/terrain_levels",
)


def latest_event_file(run_dir: Path) -> Path:
    event_files = sorted(glob.glob(str(run_dir / "events.out.tfevents.*")), key=lambda p: Path(p).stat().st_mtime)
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event file found in: {run_dir}")
    return Path(event_files[-1])


def load_latest_scalars(run_dir: Path, tags: tuple[str, ...]) -> dict[str, tuple[int, float] | None]:
    event_file = latest_event_file(run_dir)
    accumulator = EventAccumulator(str(event_file))
    accumulator.Reload()
    available_tags = set(accumulator.Tags().get("scalars", []))

    result: dict[str, tuple[int, float] | None] = {}
    for tag in tags:
        if tag not in available_tags:
            result[tag] = None
            continue
        values = accumulator.Scalars(tag)
        result[tag] = (values[-1].step, values[-1].value) if values else None
    return result


def load_scalar_tags(run_dir: Path) -> list[str]:
    event_file = latest_event_file(run_dir)
    accumulator = EventAccumulator(str(event_file))
    accumulator.Reload()
    return sorted(accumulator.Tags().get("scalars", []))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--run", action="append", type=Path, help="Run directory to inspect with --list-tags.")
    parser.add_argument("--tag", action="append", dest="tags")
    parser.add_argument("--list-tags", action="store_true", help="List scalar tags available in each run and exit.")
    args = parser.parse_args()

    if args.list_tags:
        runs = args.run or [run for run in (args.baseline, args.candidate) if run is not None]
        if not runs:
            parser.error("--list-tags requires at least one --run, --baseline, or --candidate path")
        for run_dir in runs:
            label = run_dir.name
            print(f"{label}: {run_dir}")
            for tag in load_scalar_tags(run_dir):
                print(f"  {tag}")
            print()
        return

    if args.baseline is None or args.candidate is None:
        parser.error("--baseline and --candidate are required unless --list-tags is used")

    tags = tuple(args.tags) if args.tags else DEFAULT_TAGS
    baseline = load_latest_scalars(args.baseline, tags)
    candidate = load_latest_scalars(args.candidate, tags)

    print(f"baseline:  {args.baseline}")
    print(f"candidate: {args.candidate}")
    print()
    print(f"{'tag':52} {'baseline':>14} {'candidate':>14} {'delta':>14}")
    print("-" * 98)
    for tag in tags:
        base = baseline[tag]
        cand = candidate[tag]
        if base is None or cand is None:
            print(f"{tag:52} {'MISSING' if base is None else base[1]:>14} {'MISSING' if cand is None else cand[1]:>14} {'':>14}")
            continue
        delta = cand[1] - base[1]
        print(f"{tag:52} {base[1]:14.6g} {cand[1]:14.6g} {delta:14.6g}")


if __name__ == "__main__":
    main()
