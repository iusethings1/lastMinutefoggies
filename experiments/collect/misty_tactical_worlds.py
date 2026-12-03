"""Collect compatible boards for the hidden-attack training partitions."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rl.storage import training_lock
from experiments.collect import misty_world_contrast as contrast
from experiments.common import digest, save

OUT = contrast.OUT / "tactical"
SOURCE = contrast.TEACHER / "tactical-roots"


def run(part):
    os.environ["FOW_BOTTOMK_EXPANSION"] = "1"
    source = SOURCE / part / "manifest.json"
    roots = json.loads(source.read_text())["roots"]
    target = OUT / part
    manifest = dict(
        roots=roots,
        source_sha256=digest(source),
        worlds=contrast.WORLDS,
        seed=contrast.SEED,
        belief_cap=contrast.BELIEF_CAP,
        misty_commit=contrast.MISTY_COMMIT,
        files={
            str(file.relative_to(ROOT)): digest(file)
            for file in (
                Path(__file__),
                Path(contrast.__file__),
                contrast.SITE / "fow_rust.so",
                ROOT / "referee.py",
                ROOT / "experiments/collect/misty_tactical_roots.py",
                ROOT / "experiments/collect/misty_teacher.py",
            )
        },
    )
    path = target / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == manifest
    else:
        save(path, manifest)
    records, status = {}, Counter()
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, row in enumerate(
            pool.map(contrast.collect, ((root, target) for root in roots))
        ):
            name = f"{row['index']:05}.json"
            records[name] = digest(target / name)
            status[row["status"]] += 1
            if (i + 1) % 32 == 0:
                print(part, i + 1, dict(status), flush=True)
    save(
        target / "collection.json",
        dict(records=records, statuses=dict(status), manifest_sha256=digest(path)),
    )
    print(part, dict(status), flush=True)


if __name__ == "__main__":
    for part in ("validation", "train"):
        with training_lock(OUT / part):
            run(part)
