"""Run the cumulative Obscuro reference test gate without native dependencies.

Missing stages, skipped tests, expected failures and unexpected successes all
fail this gate. Independent semantic review and native/strength verification
are separate; passing this runner does not certify either of those.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STAGES = (
    ("P1", "obscuro_oracle"), ("P2", "obscuro_kluss"),
    ("P3", "obscuro_reuse"), ("P4", "obscuro_resolve"),
    ("P5", "obscuro_maxmargin"), ("P6", "obscuro_commit"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=[s for s, _ in STAGES], default="P6")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    selected = STAGES[:next(i for i, (s, _) in enumerate(STAGES) if s == args.through)+1]
    sources = [ROOT / "analysis" / f"{name}.py" for _, name in selected]
    tests = [ROOT / "analysis" / f"test_{name}.py" for _, name in selected]
    missing = [str(p.relative_to(ROOT)) for p in sources+tests if not p.is_file()]
    report = dict(through=args.through, python=sys.version, native_verified=False,
                  strength_verified=False, semantic_review="not assessed by this test runner")
    if missing:
        report.update(test_gate="not ready", missing=missing)
        code = 2
    else:
        suite = unittest.TestSuite()
        for _, name in selected:
            module = importlib.import_module(f"analysis.test_{name}")
            suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        passed = bool(result.testsRun and result.wasSuccessful() and not result.skipped
                      and not result.expectedFailures and not result.unexpectedSuccesses)
        report.update(test_gate="passed" if passed else "failed", tests_run=result.testsRun,
                      failures=[t.id() for t, _ in result.failures],
                      errors=[t.id() for t, _ in result.errors],
                      skipped=[(t.id(), why) for t, why in result.skipped],
                      expected_failures=[t.id() for t, _ in result.expectedFailures],
                      unexpected_successes=[t.id() for t in result.unexpectedSuccesses],
                      source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sources+tests+[Path(__file__)]})
        code = 0 if passed else 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
