"""Replay, sequence and disk-cached history datasets with causal targets."""

import hashlib
import json
import os
from pathlib import Path

import random
import re

import chess
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm
from starters.shared.observation_history import ObservationHistory
from starters.shared.boosted_features import (
    BoostedHistory,
    ROW_SIZE,
    RECORD_SIZE,
    TURNS,
    MAGIC,
)
from starters.shared.moves import ObservationTracker


SYMBOLS = "PNBRQKpnbrqk?-"
TOKEN = {symbol: index for index, symbol in enumerate(SYMBOLS)}
MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?")


def replay_examples(replay):
    """Use the BEFORE-move view; frame t+1 stores the move from frame t.

    Never read the full-board field. Both colors retain the starter's absolute
    coordinates and piece colors. Promotions share a from/to class.
    """
    result = replay.get("result")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return
    frames = replay["frames"]
    for before, after in zip(frames, frames[1:]):
        ply = before["ply"]
        if after["ply"] != ply + 1:
            raise ValueError("Replay frames must have consecutive ply numbers")
        white = ply % 2 == 0
        observation = before["white" if white else "black"]
        if len(observation) != 64 or any(s not in TOKEN for s in observation):
            raise ValueError("Invalid observation")
        uci = after["move"]
        if not isinstance(uci, str) or MOVE.fullmatch(uci) is None:
            raise ValueError(f"Invalid recorded move: {uci!r}")
        origin = ord(uci[0]) - ord("a") + 8 * (int(uci[1]) - 1)
        destination = ord(uci[2]) - ord("a") + 8 * (int(uci[3]) - 1)
        own_pieces = "PNBRQK" if white else "pnbrqk"
        if observation[origin] not in own_pieces:
            raise ValueError("Recorded move does not start on a visible own piece")
        yield [TOKEN[s] for s in observation], origin * 64 + destination


def observation_planes(tokens, device):
    from starters.shared.boosted_features import TOKEN_COUNT, boosted_planes

    if tokens.shape[-1] == TOKEN_COUNT:
        return boosted_planes(tokens, device)
    tokens = tokens.to(device=device, dtype=torch.long)
    if tokens.shape[-1] < 64 or tokens.shape[-1] % 64:
        raise ValueError("Tokens must contain complete 64-square observation frames")
    frames = tokens.shape[-1] // 64
    shaped = tokens.reshape(*tokens.shape[:-1], frames, 64)
    return (
        nn.functional.one_hot(shaped, len(SYMBOLS))
        .transpose(-1, -2)
        .reshape(*tokens.shape[:-1], 14 * frames, 8, 8)
        .float()
    )


def history_examples(replay, frames):
    examples = list(replay_examples(replay))
    histories = [ObservationHistory(frames), ObservationHistory(frames)]
    for before, (_, target) in zip(replay["frames"], examples):
        histories[0].observe(before["white"])
        histories[1].observe(before["black"])
        side = before["ply"] % 2
        yield [TOKEN[c] for c in histories[side].encoded_view()], target


class ReplayDataset(Dataset):
    """Store 64 uint8 tokens per position; expand to planes only per batch."""

    def __init__(self, paths, history_frames=1):
        observations, targets = [], []
        self.games = 0
        for path in tqdm(paths, desc="Read replays", unit="game"):
            try:
                replay = json.loads(path.read_text(encoding="utf-8"))
                examples = (
                    list(history_examples(replay, history_frames))
                    if history_frames > 1
                    else list(replay_examples(replay))
                )
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Bad replay {path}: {error}") from error
            if examples:
                views, moves = zip(*examples)
                observations.append(np.asarray(views, dtype=np.uint8))
                targets.append(np.asarray(moves, dtype=np.int64))
                self.games += 1
        if not observations:
            raise ValueError("No training examples in this split")
        self.observations = np.concatenate(observations)
        self.targets = np.concatenate(targets)
        self.positions = len(self.targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        # Both datasets expose [time, squares] inputs and [time] labels.
        return self.observations[index][None], self.targets[index : index + 1]


def split_games(paths, fraction, seed):
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Need at least two replay files for a game-level split")
    count = max(1, min(len(paths) - 1, round(len(paths) * fraction)))
    return paths[count:], paths[:count]


class SequenceDataset(Dataset):
    """One ordered trajectory per player per game, including opponent turns."""

    def __init__(self, paths):
        self.sequences = []
        self.games = self.positions = 0
        for path in tqdm(paths, desc="Read sequences", unit="game"):
            try:
                replay = json.loads(path.read_text(encoding="utf-8"))
                examples = list(replay_examples(replay))
                if not examples:
                    continue
                frames = replay["frames"][:-1]
                for white, side in ((True, "white"), (False, "black")):
                    views = [[TOKEN[s] for s in frame[side]] for frame in frames]
                    if any(len(view) != 64 for view in views):
                        raise ValueError("Invalid observation length")
                    labels = [
                        target if (frame["ply"] % 2 == 0) == white else -100
                        for frame, (_, target) in zip(frames, examples)
                    ]
                    self.sequences.append(
                        (
                            np.asarray(views, dtype=np.uint8),
                            np.asarray(labels, dtype=np.int64),
                        )
                    )
                self.games += 1
                self.positions += len(examples)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Bad replay {path}: {error}") from error
        if not self.sequences:
            raise ValueError("No training examples in this split")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index]


def collate_sequences(sequences):
    views, labels = zip(*sequences)
    return (
        pad_sequence(
            [torch.from_numpy(view) for view in views],
            batch_first=True,
            padding_value=TOKEN["?"],
        ),
        pad_sequence(
            [torch.from_numpy(label) for label in labels],
            batch_first=True,
            padding_value=-100,
        ),
    )


def boosted_rows(replay):
    examples = list(replay_examples(replay))
    if not examples:
        return
    trackers = [ObservationTracker(True), ObservationTracker(False)]
    histories = [BoostedHistory(True), BoostedHistory(False)]
    for frame, after, (_, target) in zip(
        replay["frames"], replay["frames"][1:], examples
    ):
        for side, color in enumerate(["white", "black"]):
            trackers[side].observe(frame[color])
            histories[side].observe(frame[color], frame["ply"])
        side = frame["ply"] % 2
        yield histories[side].compact_row(trackers[side].rights), target
        # Happens after yield: the action target is never an input to itself.
        move = chess.Move.from_uci(after["move"])
        histories[side].record_move(move)
        trackers[side].record_move(move)


class BoostedReplayDataset(Dataset):
    def __init__(self, paths, cache_dir=None):
        import fcntl

        paths = [Path(p).resolve() for p in paths]
        cache_dir = Path(
            cache_dir
            or os.environ.get(
                "FOW_BOOSTED_CACHE_DIR",
                Path(__file__).resolve().parents[1] / "out/cache/boosted-v1",
            )
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        source = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
        key = hashlib.sha256(
            json.dumps(["boosted-v1-turn20-row203", source]).encode()
        ).hexdigest()[:24]
        self.directory = cache_dir / key
        self.directory.mkdir(exist_ok=True)
        manifest = self.directory / "manifest.json"
        with (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not manifest.exists():
                self._build(paths, manifest)
        m = json.loads(manifest.read_text())
        self.games = m["games"]
        self.positions = m["positions"]
        self.rows = np.memmap(
            self.directory / "rows.bin",
            dtype=np.uint8,
            mode="r",
            shape=(self.positions, ROW_SIZE),
        )
        self.targets = np.memmap(
            self.directory / "targets.bin",
            dtype=np.uint16,
            mode="r",
            shape=(self.positions,),
        )
        self.starts = np.memmap(
            self.directory / "starts.bin",
            dtype=np.uint32,
            mode="r",
            shape=(self.positions,),
        )
        self.offsets = 2 * np.arange(TURNS)

    def _build(self, paths, manifest):
        count = games = 0
        with (
            (self.directory / "rows.bin").open("wb") as rows,
            (self.directory / "targets.bin").open("wb") as targets,
            (self.directory / "starts.bin").open("wb") as starts,
        ):
            for path in tqdm(paths, desc="Encode boosted replays", unit="game"):
                try:
                    replay = json.loads(path.read_text())
                    examples = list(boosted_rows(replay))
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"Bad replay {path}: {error}") from error
                if not examples:
                    continue
                records, labels = zip(*examples)
                np.asarray(records, dtype=np.uint8).tofile(rows)
                np.asarray(labels, dtype=np.uint16).tofile(targets)
                np.full(len(labels), count, dtype=np.uint32).tofile(starts)
                count += len(labels)
                games += 1
        if not count:
            raise ValueError("No training examples in boosted split")
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                dict(
                    schema="boosted_v1",
                    positions=count,
                    games=games,
                    selected_files=len(paths),
                    compact_row_bytes=ROW_SIZE,
                ),
                indent=2,
            )
        )
        temporary.replace(manifest)

    def __len__(self):
        return self.positions

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += self.positions
        if not 0 <= index < self.positions:
            raise IndexError(index)
        ids = index - self.offsets
        valid = ids >= int(self.starts[index])
        records = np.zeros((TURNS, RECORD_SIZE), dtype=np.uint8)
        records[valid] = self.rows[ids[valid], :RECORD_SIZE]
        packed = np.concatenate(
            (
                np.asarray(MAGIC, dtype=np.uint8),
                records.reshape(-1),
                self.rows[index, RECORD_SIZE:],
            )
        )
        return packed[None], np.asarray([self.targets[index]], dtype=np.int64)


GAMEPLAY_REASONS = {
    "King capturable",
    "No legal moves",
    "Threefold repetition",
    "50-move rule",
    "Move limit reached",
}


def outcome_label(replay, white):
    if (
        replay.get("rulesVersion") != "fow-v1"
        or replay.get("failedSide")
        or replay.get("reason") not in GAMEPLAY_REASONS
    ):
        return 0.0, False
    result = replay.get("result")
    if result == "1/2-1/2":
        return 0.1, True
    if result not in ("1-0", "0-1"):
        return 0.0, False
    return (1.0 if (result == "1-0") == white else -1.0), True


class BoostedOutcomeDataset(BoostedReplayDataset):
    """Reuse the exact policy-only cache and split; mask unreliable outcome labels."""

    def __init__(self, paths, cache_dir=None):
        import fcntl

        paths = list(paths)
        super().__init__(paths, cache_dir)
        directory = self.directory / "outcome-v1"
        directory.mkdir(exist_ok=True)
        manifest = directory / "manifest.json"
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not manifest.exists():
                self._build_outcomes(paths, directory, manifest)
        self.outcome_metadata = json.loads(manifest.read_text())
        self.outcome_positions = self.outcome_metadata["valid_positions"]
        self.outcomes = np.memmap(
            directory / "values.bin",
            dtype=np.float32,
            mode="r",
            shape=(self.positions,),
        )
        self.outcome_valid = np.memmap(
            directory / "valid.bin", dtype=np.uint8, mode="r", shape=(self.positions,)
        )

    def _build_outcomes(self, paths, directory, manifest):
        offset = valid_count = 0
        total = squares = 0.0
        excluded_games = 0
        with (
            (directory / "values.tmp").open("wb") as values,
            (directory / "valid.tmp").open("wb") as validity,
        ):
            for path in tqdm(paths, desc="Read outcome labels", unit="game"):
                replay = json.loads(Path(path).read_text())
                if replay.get("result") not in ("1-0", "0-1", "1/2-1/2"):
                    continue
                frames = replay["frames"][:-1]
                n = len(frames)
                if not n:
                    continue
                if offset >= self.positions or int(self.starts[offset]) != offset:
                    raise ValueError(
                        "Outcome and boosted move cache game boundaries disagree"
                    )
                labels = [outcome_label(replay, f["ply"] % 2 == 0) for f in frames]
                y = np.asarray([a for a, b in labels], dtype=np.float32)
                mask = np.asarray([b for a, b in labels], dtype=np.uint8)
                y.tofile(values)
                mask.tofile(validity)
                valid_count += int(mask.sum())
                total += float(y[mask.astype(bool)].astype(np.float64).sum())
                squares += float(
                    np.square(y[mask.astype(bool)].astype(np.float64)).sum()
                )
                excluded_games += int(not mask.any())
                offset += n
        if offset != self.positions:
            raise ValueError("Outcome count does not match boosted observations")
        (directory / "values.tmp").replace(directory / "values.bin")
        (directory / "valid.tmp").replace(directory / "valid.bin")
        report = dict(
            schema="boosted_outcome_v1",
            positions=offset,
            valid_positions=valid_count,
            masked_positions=offset - valid_count,
            masked_games=excluded_games,
            target_mean=total / valid_count if valid_count else None,
            target_second_moment=squares / valid_count if valid_count else None,
            targets="own-side terminal outcome: win+1,loss-1,draw+0.1; undiscounted",
            eligibility="fow-v1, recognized gameplay termination, no bot failure",
        )
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(manifest)

    def __getitem__(self, index):
        tokens, moves = super().__getitem__(index)
        return tokens, dict(
            moves=moves,
            outcome=np.asarray([self.outcomes[index]], dtype=np.float32),
            outcome_valid=np.asarray([self.outcome_valid[index]], dtype=bool),
        )
