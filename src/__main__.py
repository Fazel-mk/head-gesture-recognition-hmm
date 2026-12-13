"""Run the head gesture recognition experiments."""

import argparse
from pathlib import Path
import subprocess

from .ccdb_experiments import encode_pilot, run_baseline, run_comparison, run_pilot, run_sliding_check
from .exploration import run_exploration
from .feature_batch import run_features
from .landmark_tracking import run_tracking
from .soft_experiment import run_saved_evaluation, run_soft
from .observations import DEFAULT_STATIONARY_PX
from .pilot_diagnostic import run_nod_diagnostic
from .prompted_experiment import run_prompted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    features = commands.add_parser("features", help="Extract or verify local 20 Hz eye-midpoint tracks")
    features.add_argument("root", type=Path, help="Folder containing data/CCDb and CCDb-HG")
    features.add_argument("group", choices=("development", "test"))
    features.add_argument("--workers", type=int, default=1)
    features.set_defaults(action=run_features)
    track = commands.add_parser("track", help="Extract YuNet + optical-flow between-eyes motion (30 Hz)")
    track.add_argument("root", type=Path, help="Folder containing data/CCDb and CCDb-HG")
    track.add_argument("--workers", type=int, default=1)
    track.set_defaults(action=run_tracking)
    soft = commands.add_parser("soft", help="Train Baum-Welch HMMs and compare them with the strict baseline")
    soft.add_argument("--test", action="store_true", help="Also evaluate the chosen settings on the test cohort")
    soft.set_defaults(action=run_soft)
    saved = commands.add_parser("evaluate-saved",
                                help="Reproduce the corrected results from the archived models, without training")
    saved.set_defaults(action=run_saved_evaluation)
    explore = commands.add_parser("explore", help="Check dataset selection, splits, and annotation statistics")
    explore.add_argument("root", type=Path, help="Folder containing data/CCDb and CCDb-HG")
    explore.add_argument("--list-recordings", action="store_true", help="Print each verified video and its split")
    explore.set_defaults(action=run_exploration)
    for name, action, description in (
        ("pilot", run_pilot, "Track and plot the first CCDb recording"),
        ("diagnose-nod", run_nod_diagnostic, "Overlay the eye track and inspect the pilot nod's rightward step"),
        ("baseline", run_baseline, "Prepare windows and run the strict CCDb HMMs"),
        ("compare", run_comparison, "Compare smoothing and stationary rejection"),
        ("sliding", run_sliding_check, "Check sliding-window coverage on CCDb"),
    ):
        command = commands.add_parser(name, help=description, description=description)
        help_text = "Folder containing data/CCDb and CCDb-HG"
        if name == "baseline":
            command.add_argument("root", nargs="?", type=Path, help=f"{help_text}. Omit to use saved windows.")
        else:
            command.add_argument("root", type=Path, help=help_text)
        command.set_defaults(action=action)

    encode = commands.add_parser("encode", help="Encode the pilot motion into five symbols")
    encode.add_argument("--stationary-px", type=float, default=DEFAULT_STATIONARY_PX, metavar="PIXELS",
                        help=f"Maximum displacement on either axis for S (default: {DEFAULT_STATIONARY_PX:g})")
    encode.set_defaults(action=encode_pilot)

    prompted = commands.add_parser("prompted", help="Run the prompted nod-and-shake reproduction")
    prompted.add_argument("manifest", type=Path, help="CSV describing the prompted clips")
    prompted.set_defaults(action=run_prompted)

    options = vars(parser.parse_args())
    action = options.pop("action")
    try:
        action(**{key: value.expanduser().resolve() if isinstance(value, Path) else value
                  for key, value in options.items()})
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
