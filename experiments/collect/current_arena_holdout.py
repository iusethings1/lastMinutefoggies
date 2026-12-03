"""Collect recent public replays of frozen active arena versions for evaluation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.common import digest
from download_games import Client, save_json, utc_now, valid_replay
from rl.storage import training_lock

OUT = ROOT / "out/experiments/current-arena-holdout-20261112"
COLORS = ("white", "black")
MIN_RATING = 1800
MIN_DATE = "2026-10-26"
QUOTA = 10
PAGE_LIMIT = 30


def run(output):
    client = Client()
    snapshot_path = output / "leaderboard.json"
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text())
    else:
        snapshot = dict(fetched_at=utc_now(), data=client.get("/api/leaderboard"))
        save_json(snapshot_path, snapshot)
    rated = {p["id"]: p for p in snapshot["data"]["players"] if p["rating"] is not None}
    top = sorted(rated.values(), key=lambda p: (-p["rating"], p["id"]))[:8]
    focus = {p["id"]: p["activeVersion"] for p in top}
    assert len(focus) == 8 and all(v is not None for v in focus.values())
    counts, rows, seen = Counter(), [], set()
    cursor = None
    freeze = output / "selection.json"
    if freeze.exists():
        selection = json.loads(freeze.read_text())
        assert selection["leaderboard_sha256"] == digest(snapshot_path)
        assert selection["collector_sha256"] == digest(Path(__file__))
        rows, counts = selection["games"], Counter(selection["counts"])
    else:
        for _ in range(PAGE_LIMIT):
            parameters = dict(sort="played", order="desc", limit=100)
            if cursor is not None:
                parameters["cursor"] = cursor
            page = client.get("/api/games", parameters)
            for game in page["games"]:
                game_id = game["id"]
                if game_id in seen or game["createdAt"] < MIN_DATE:
                    continue
                assert re.fullmatch(r"[a-z0-9]{8}", game_id)
                seen.add(game_id)
                teams = {color: game.get(color + "PlayerId") for color in COLORS}
                if any(
                    team not in rated or rated[team]["rating"] < MIN_RATING
                    for team in teams.values()
                ):
                    continue
                if game["result"] not in ("1-0", "0-1", "1/2-1/2"):
                    continue
                if (ROOT / "game_data" / f"{game_id}.json").exists():
                    continue
                perspectives = []
                for color, team in teams.items():
                    key = f"{team}:{color}"
                    if (
                        team in focus
                        and game.get(color + "Version") == focus[team]
                        and counts[key] < QUOTA
                    ):
                        perspectives.append(
                            dict(color=color, team=team, version=focus[team])
                        )
                        counts[key] += 1
                if perspectives:
                    rows.append(dict(game=game, perspectives=perspectives))
            next_cursor = page["nextCursor"]
            if next_cursor is None or sum(counts.values()) == 2 * QUOTA * len(focus):
                break
            if next_cursor == cursor:
                raise RuntimeError("Archive pagination did not advance")
            cursor = next_cursor
        save_json(
            freeze,
            dict(
                leaderboard_sha256=digest(snapshot_path),
                collector_sha256=digest(Path(__file__)),
                snapshot_at=snapshot["fetched_at"],
                cutoff=MIN_DATE,
                quota=QUOTA,
                min_opponent_rating=MIN_RATING,
                counts=dict(counts),
                games=rows,
            ),
        )
    files, unavailable = [], []
    for row in rows:
        game = row["game"]
        game_id = game["id"]
        path = output / "replays" / f"{game_id}.json"
        if path.exists():
            replay = json.loads(path.read_text())
        else:
            try:
                replay = client.get(f"/api/games/{game_id}")
            except HTTPError as error:
                if error.code != 404:
                    raise
                unavailable.append(game_id)
                continue
        assert valid_replay(replay, game_id)
        assert all(
            replay.get(color + key) == game.get(color + key)
            for color in COLORS
            for key in ("PlayerId", "Version")
        )
        assert (
            replay["result"] == game["result"]
            and replay["createdAt"] == game["createdAt"]
        )
        if not path.exists():
            save_json(path, replay)
        files.append(
            dict(
                file=str(path.relative_to(output)),
                sha256=digest(path),
                perspectives=row["perspectives"],
            )
        )
    obtained = Counter(
        (p["team"], p["color"]) for row in files for p in row["perspectives"]
    )
    coverage = [
        dict(
            name=p["name"],
            rating=p["rating"],
            version=p["activeVersion"],
            games={color: obtained[p["id"], color] for color in COLORS},
        )
        for p in top
    ]
    save_json(
        output / "manifest.json",
        dict(
            selection_sha256=digest(freeze),
            coverage=coverage,
            replays=files,
            unavailable=unavailable,
        ),
    )
    print(
        json.dumps(
            dict(games=len(files), coverage=coverage, unavailable=len(unavailable)),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    output = parser.parse_args().output
    with training_lock(output):
        run(output)
