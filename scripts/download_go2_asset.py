# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Download the Unitree Go2 USD for offline task launches."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from urllib.request import urlretrieve

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = REPO_ROOT / "assets" / "robots" / "unitree" / "Go2" / "go2.usd"
GO2_REMOTE_PATH = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/5.1/Isaac/Robots/Unitree/Go2/go2.usd"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Unitree Go2 USD assets into this project.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the Go2 USD.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing local files.",
    )
    args = parser.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

    output_path = args.output.resolve()
    if output_path.exists() and not args.force:
        print(output_path.as_posix())
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(GO2_REMOTE_PATH, output_path)
    print(output_path.as_posix())


if __name__ == "__main__":
    main()
