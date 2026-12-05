"""Machine-local pick_move golden trace for the Obscuro-parity baseline gate.

The vendored ``tests/fixtures/golden_pick_trace.json`` is a same-machine,
same-Stockfish characterization (see its test docstring); it does not hold on
other hardware or Stockfish builds. This records the identical harness from
``tests/regen_golden_pick_trace.py`` to a machine-local file under ``out/`` and
checks later builds against it, so "every new toggle off => baseline unchanged"
can be verified on this machine without overwriting the vendored fixture.

    python -m experiments.obscuro.local_golden record
    python -m experiments.obscuro.local_golden check
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "vendor/misty/tests"
DEFAULT_OUT = ROOT / "out/obscuro/golden/pick_trace_local.json"


def _stockfish_id() -> str:
    out = subprocess.run(
        [shutil.which("stockfish")], input="uci\nquit\n",
        capture_output=True, text=True, timeout=30,
    ).stdout
    return next((l[8:] for l in out.splitlines() if l.startswith("id name ")), "unknown")


def _trace() -> list[dict]:
    sys.path.insert(0, str(TESTS))
    import regen_golden_pick_trace as regen
    from game_corpus import resolve_source_game

    regen._GAME = resolve_source_game(
        "feedback/mirror-fow-eval-seed1/games/game-0007-L-tier1-black.jsonl"
    )
    return json.loads(json.dumps(regen.build_trace()))  # tuples -> lists


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("record", "check"))
    ap.add_argument("--path", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if shutil.which("stockfish") is None:
        print("ERROR: stockfish not on PATH", file=sys.stderr)
        return 2
    from fow_chess import rust_health
    rust_health.require()

    sf = _stockfish_id()
    trace = _trace()
    if args.mode == "record":
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.write_text(json.dumps({"stockfish": sf, "trace": trace}, indent=2))
        print(f"wrote {args.path} ({len(trace)} rows, {sf})")
        return 0

    golden = json.loads(args.path.read_text())
    if golden["stockfish"] != sf:
        print(f"ERROR: golden recorded with {golden['stockfish']}, running {sf}")
        return 2
    if golden["trace"] != trace:
        for want, got in zip(golden["trace"], trace):
            if want != got:
                print(f"ply {want['ply']}: expected {want}\n          got {got}")
        if len(golden["trace"]) != len(trace):
            print(f"trace length {len(golden['trace'])} -> {len(trace)}")
        print("FAIL: local golden trace diverged")
        return 1
    print(f"OK: {len(trace)} decisions match local golden ({sf})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
