"""Run reusable analyses or reproduce a historical experiment report."""

import argparse
import importlib
from pathlib import Path

from .io import write_json

REPRODUCTIONS = {
    "pair-400": ("ppo", "analyze_pair", (400,)),
    "pair-800": ("ppo", "analyze_pair", (800,)),
    "pair-1200": ("ppo", "analyze_pair", (1200,)),
    "pair-2200": ("continuations", "analyze_pair_continuation", ()),
    "boosted-outcome-pretrain": ("supervised", "reproduce_pretraining", ("joint",)),
    "boosted-outcome-wide-pretrain": (
        "supervised",
        "reproduce_pretraining",
        ("width",),
    ),
    "boosted-snapshot": ("supervised", "analyze_boosted_snapshot", ()),
    "wide-ppo-5400": ("continuations", "analyze_wide_continuation", ()),
    "wide-adamw-400": ("continuations", "analyze_adamw", ()),
    "critic-calibration-lag": ("calibration", "analyze_calibration", ()),
    "psro-thirteen-5000": ("population", "analyze_population", ()),
    "recipe-matrix": ("population", "analyze_common_opponents", ()),
    "teacher-distribution": ("corpora", "analyze_teachers", ()),
    "misty-selfplay-corpus": ("corpora", "analyze_misty", ()),
    "terminal-tactics": ("replays", "analyze_tactics", ()),
    "terminal-policy-risk": ("replays", "analyze_policy_risk", ()),
}
ARGUMENT_RECIPES = {
    "teacher-distribution",
    "misty-selfplay-corpus",
    "terminal-tactics",
    "terminal-policy-risk",
}


def window_spec(value):
    """Parse an inclusive update range; omitted bounds include all updates."""
    try:
        (name, start, stop) = value.split(":")
        bounds = (int(start) if start else None, int(stop) if stop else None)
        if not name or any((n is not None and n < 1 for n in bounds)):
            raise ValueError
        if all((n is not None for n in bounds)) and bounds[0] > bounds[1]:
            raise ValueError
        return (name, bounds)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "Expected NAME:FIRST:LAST, with positive inclusive updates"
        ) from None


def invoke(module, function, *args):
    return getattr(importlib.import_module(f"analysis.{module}"), function)(*args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("catalog", help="Inventory existing evaluation evidence")
    ppo = commands.add_parser("ppo", help="Summarize any PPO run directories")
    ppo.add_argument("runs", type=Path, nargs="+")
    ppo.add_argument("--output", type=Path, required=True)
    ppo.add_argument("--window", action="append", type=window_spec, default=[])
    ppo.add_argument("--include-pretraining", action="store_true")
    supervised = commands.add_parser(
        "supervised", help="Compare matched supervised runs"
    )
    supervised.add_argument("run", type=Path)
    supervised.add_argument("--baseline", type=Path, required=True)
    supervised.add_argument("--kind", choices=("joint", "width"), required=True)
    supervised.add_argument("--output", type=Path, required=True)
    supervised.add_argument("--expected-epochs", type=int)
    for family, choices in (
        ("replay", ("tactics", "policy-risk")),
        ("corpus", ("teachers", "misty")),
    ):
        subparser = commands.add_parser(family, help=f"Run {family} diagnostics")
        subparser.add_argument("kind", choices=choices)
        subparser.add_argument("arguments", nargs=argparse.REMAINDER)
    reproduce = commands.add_parser(
        "reproduce", help="Run a retained historical recipe"
    )
    reproduce.add_argument("recipe", choices=REPRODUCTIONS)
    reproduce.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "catalog":
        return invoke("catalog", "main")
    if args.command == "ppo":
        from .ppo import summarize_run

        windows = dict(args.window)
        if len(windows) != len(args.window):
            parser.error("Window names must be unique")
        labels = [p.name for p in args.runs]
        if len(set(labels)) != len(labels):
            parser.error("Run directories must have distinct names")
        result = {
            p.name: summarize_run(p, windows, args.include_pretraining)
            for p in args.runs
        }
        write_json(args.output, result)
        print(args.output)
        return result
    if args.command == "supervised":
        from .supervised import compare_pretraining

        return compare_pretraining(
            args.kind,
            args.run,
            args.baseline,
            args.output,
            expected_epochs=args.expected_epochs,
        )
    if args.command in ("replay", "corpus"):
        (module, functions) = {
            "replay": (
                "replays",
                {"tactics": "analyze_tactics", "policy-risk": "analyze_policy_risk"},
            ),
            "corpus": (
                "corpora",
                {"teachers": "analyze_teachers", "misty": "analyze_misty"},
            ),
        }[args.command]
        return invoke(module, functions[args.kind], args.arguments)
    (module, function, positional) = REPRODUCTIONS[args.recipe]
    if args.recipe in ARGUMENT_RECIPES:
        return invoke(module, function, args.arguments)
    if args.arguments:
        parser.error(f"Recipe {args.recipe!r} takes no extra arguments")
    return invoke(module, function, *positional)


if __name__ == "__main__":
    main()
