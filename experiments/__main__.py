"""Inspect or run experiment recipes, including model training and fitting."""

import argparse
import os
import sys
from experiments.registry import RECIPES


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="family", required=True)
    families = sorted({key.split("/", 1)[0] for key in RECIPES})
    for family in families:
        command = commands.add_parser(
            family, help=f"{family.capitalize()} experiment recipes"
        )
        command.add_argument(
            "recipe",
            choices=sorted(
                key.split("/", 1)[1] for key in RECIPES if key.startswith(family + "/")
            ),
        )
        command.add_argument("arguments", nargs=argparse.REMAINDER)
    listing = commands.add_parser(
        "list", help="List recipes without importing model or engine code"
    )
    listing.add_argument("group", nargs="?", choices=families)
    args = parser.parse_args(argv)
    if args.family == "list":
        for key, item in sorted(RECIPES.items()):
            if args.group is None or key.startswith(args.group + "/"):
                print(f"{key}: {item['description'].splitlines()[0]}")
        return
    key = args.family + "/" + args.recipe
    recipe = RECIPES[key]
    if "--help" in args.arguments or "-h" in args.arguments:
        print(recipe["description"])
        print(f"\nRun: python -m experiments {args.family} {args.recipe} [arguments]")
        print("Implementation:", recipe["module"])
        if recipe["defaults"]:
            print("Preset:", " ".join(recipe["defaults"]))
        print("\nArguments:")
        for flags, help_ in recipe["arguments"]:
            print("  " + ", ".join(flags) + ((": " + str(help_)) if help_ else ""))
        if not recipe["arguments"]:
            print("  Fixed historical protocol; no additional arguments.")
        return
    # Execute the selected module as Python's real main module. This preserves
    # multiprocessing spawn behavior and module-level worker initialization.
    os.execv(
        sys.executable,
        [sys.executable, "-m", recipe["module"], *recipe["defaults"], *args.arguments],
    )


if __name__ == "__main__":
    main()
