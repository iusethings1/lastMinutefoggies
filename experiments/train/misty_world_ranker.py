"""Fit recurrent square attention to rank compatible FoW boards."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

import chess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from rl.storage import training_lock
from starters.shared.boosted_features import RECORD_SIZE, TURNS, UNKNOWN
from experiments.common import digest, save

SOURCE = ROOT / "out/experiments/misty-action-teacher-20261112/world-contrast"
OUT = SOURCE / "fits"
CONFIG = dict(
    width=96,
    world_width=48,
    history=8,
    history_blocks=4,
    world_blocks=2,
    heads=4,
    negatives=12,
    epochs=16,
    batch=8,
    lr=3e-4,
    wd=1e-3,
    piece_loss=0.15,
)
SEEDS = (2545237, 2545239)
MODES = ("marginal", "joint")


def encode_board(fen, side):
    board = chess.Board(fen)
    encoded = [13] * 64
    for square, piece in board.piece_map().items():
        encoded[square] = piece.piece_type - 1 + (0 if piece.color == side else 6)
    return tuple(encoded if side else [encoded[square ^ 56] for square in range(64)])


def orient_tokens(tokens, side):
    records = np.asarray(tokens[2 : 2 + TURNS * RECORD_SIZE], dtype=np.int64).reshape(
        TURNS, RECORD_SIZE
    )
    records = records[: CONFIG["history"]][::-1].copy()
    aux = np.asarray(tokens[-130:], dtype=np.int64)
    coords = np.arange(64)
    if not side:
        swap = np.array([*range(6, 12), *range(6), 12, 13])
        records[:, :64] = swap[records[:, coords ^ 56]]
        for field in (64, 66, 67, 68):
            records[:, field] = np.where(
                records[:, field] < 64, records[:, field] ^ 56, 64
            )
        aux[2:66] = swap[aux[2 + (coords ^ 56)]]
        aux[66:] = aux[66 + (coords ^ 56)]
    return records, aux


def load(partition):
    directory = SOURCE / partition
    manifest = directory / "manifest.json"
    source = directory / "collection.json"
    collection = json.loads(source.read_text())
    assert collection["manifest_sha256"] == digest(manifest)
    roots = json.loads(manifest.read_text())["roots"]
    rows, dropped = [], Counter()
    for root in roots:
        filename = f"{root['index']:05}.json"
        path = directory / filename
        assert digest(path) == collection["records"][filename]
        data = json.loads(path.read_text())
        assert data["index"] == root["index"]
        if data["status"] != "ok":
            dropped[data["status"]] += 1
            continue
        side = data["side"] == "white"
        true = encode_board(data["truth"], side)
        negatives = sorted(
            {encode_board(fen, side) for fen in data["negatives"]} - {true}
        )
        if not negatives:
            dropped["same_placement"] += 1
            continue
        records, aux = orient_tokens(data["tokens"], side)
        shown = records[-1, :64] != UNKNOWN
        worlds = np.asarray([true, *negatives], dtype=np.int64)
        assert (worlds[:, shown] == records[-1, :64][shown]).all()
        rows.append(
            dict(
                records=records,
                aux=aux,
                boards=worlds,
                trajectory=root["source"]["trajectory"],
            )
        )
    return rows, dict(
        roots=len(rows),
        dropped=dict(dropped),
        collection_sha256=digest(source),
        manifest_sha256=digest(manifest),
    )


def collate(rows, rng=None):
    candidates = []
    for row in rows:
        boards = row["boards"]
        if rng is not None and len(boards) > 1 + CONFIG["negatives"]:
            indices = rng.choice(
                np.arange(1, len(boards)), size=CONFIG["negatives"], replace=False
            )
            boards = boards[np.r_[0, indices]]
        candidates.append(boards)
    b = len(rows)
    n = max(len(worlds) for worlds in candidates)
    boards, valid = (
        np.full((b, n, 64), 13, dtype=np.int64),
        np.zeros((b, n), dtype=bool),
    )
    for i, worlds in enumerate(candidates):
        boards[i, : len(worlds)] = worlds
        valid[i, : len(worlds)] = True
    return tuple(
        torch.from_numpy(x)
        for x in (
            np.stack([row["records"] for row in rows]),
            np.stack([row["aux"] for row in rows]),
            boards,
            valid,
        )
    )


def attention(width, layers):
    block = nn.TransformerEncoderLayer(
        width,
        CONFIG["heads"],
        3 * width,
        dropout=0.05,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(block, layers, enable_nested_tensor=False)


class WorldRanker(nn.Module):
    def __init__(self, joint):
        super().__init__()
        width, world_width = CONFIG["width"], CONFIG["world_width"]
        self.piece = nn.Embedding(14, width)
        self.event = nn.Linear(5, width)
        self.move = nn.Embedding(74, width)
        self.history = nn.GRU(width, width, batch_first=True)
        self.age_rights = nn.Linear(3, width)
        self.position = nn.Parameter(torch.randn(64, width) * 0.02)
        self.context = attention(width, CONFIG["history_blocks"])
        self.marginal = nn.Linear(width, 14)
        if joint:
            self.world_context = nn.Linear(width, world_width)
            self.world_pieces = nn.Embedding(14, world_width)
            self.world_attention = attention(world_width, CONFIG["world_blocks"])
            self.world_energy = nn.Linear(world_width, 1)
            nn.init.zeros_(self.world_energy.weight)
            nn.init.zeros_(self.world_energy.bias)
        else:
            self.world_energy = None

    def observation(self, records, aux):
        batch, turns = records.shape[:2]
        squares = torch.arange(64, device=records.device)
        mask = records[:, :, 72].bool()
        events = (
            records[:, :, [64, 66, 67, 68]][:, :, None, :]
            == squares[None, None, :, None]
        )
        flags = torch.cat(
            (events, mask[:, :, None, None].expand(-1, -1, 64, -1)), dim=3
        )
        stream = self.piece(records[:, :, :64]) + self.event(flags.float())
        stream = (
            stream + self.move(records[:, :, 65])[:, :, None, :] * events[:, :, :, :1]
        )
        stream = stream.masked_fill(~mask[:, :, None, None], 0.0)
        seq = stream.transpose(1, 2).reshape(batch * 64, turns, -1)
        state = self.history(seq)[1][0].reshape(batch, 64, -1)
        age = aux[:, 66:].float().log1p() / math.log(256.0)
        aux_values = torch.cat(
            (age[:, :, None], aux[:, None, :2].expand(-1, 64, -1).float()), dim=2
        )
        stale = self.piece(aux[:, 2:66])
        return self.context(state + stale + self.age_rights(aux_values) + self.position)

    def forward(self, records, aux, boards, valid):
        context = self.observation(records, aux)
        hidden = records[:, -1, :64] == UNKNOWN
        logits = self.marginal(context)
        cell_score = logits[:, None].expand(-1, boards.shape[1], -1, -1)
        cell_score = cell_score.gather(3, boards[:, :, :, None]).squeeze(3)
        scores = (cell_score * hidden[:, None]).sum(2) / hidden.sum(1).clamp_min(
            1
        ).sqrt()[:, None]
        if self.world_energy is not None:
            candidates = (
                self.world_pieces(boards) + self.world_context(context)[:, None]
            )
            b, n, squares, width = candidates.shape
            joined = self.world_attention(candidates.reshape(b * n, squares, width))
            correction = self.world_energy(joined.mean(1)).reshape(b, n)
            scores = scores + correction
        return scores.masked_fill(~valid, -torch.inf), logits, hidden


def loss(model, batch):
    records, aux, boards, valid = batch
    scores, logits, hidden = model(records, aux, boards, valid)
    truth = boards[:, 0]
    target = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
    contrast = F.cross_entropy(scores, target)
    pieces = F.cross_entropy(logits[hidden], truth[hidden])
    return contrast + CONFIG["piece_loss"] * pieces


@torch.inference_mode()
def validate(model, rows):
    model.eval()
    nll, uniform, top, rank = [], [], [], []
    for start in range(0, len(rows), 4):
        records, aux, boards, valid = collate(rows[start : start + 4])
        scores, _, _ = model(records, aux, boards, valid)
        nll.extend((-scores.log_softmax(1)[:, 0]).tolist())
        uniform.extend(valid.sum(1).float().log().tolist())
        tied = (scores == scores[:, :1]).sum(1)
        above = (scores > scores[:, :1]).sum(1)
        top.extend(((above == 0).float() / tied).tolist())
        rank.extend((1 + above + 0.5 * (tied - 1)).tolist())
    return dict(
        nll=float(np.mean(nll)),
        uniform_nll=float(np.mean(uniform)),
        top1=float(np.mean(top)),
        mean_rank=float(np.mean(rank)),
    )


def train(mode, seed, train_rows, validation):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WorldRanker(mode == "joint")
    opt = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["wd"]
    )
    best, checkpoint, trace = None, None, []
    for epoch in range(CONFIG["epochs"] + 1):
        record = dict(epoch=epoch, **validate(model, validation))
        trace.append(record)
        if best is None or record["nll"] < best["nll"]:
            best = record
            checkpoint = {
                key: val.detach().clone() for key, val in model.state_dict().items()
            }
        if epoch in (0, 4, 8, 12, 16):
            print(mode, seed, record, flush=True)
        if epoch == CONFIG["epochs"]:
            break
        model.train()
        order = rng.permutation(len(train_rows))
        for start in range(0, len(order), CONFIG["batch"]):
            rows = [train_rows[i] for i in order[start : start + CONFIG["batch"]]]
            target = loss(model, collate(rows, rng))
            update_parameters(target, opt, model.parameters(), 1.0, set_to_none=True)
    path = OUT / f"{mode}-{seed}.pt"
    torch.save(
        dict(state_dict=checkpoint, config=CONFIG, mode=mode, selected=best), path
    )
    return dict(
        mode=mode,
        seed=seed,
        selected=best,
        trace=trace,
        file=path.name,
        sha256=digest(path),
    )


def run():
    torch.set_num_threads(2)
    train_rows, train_id = load("train")
    validation, validation_id = load("validation")
    assert len({row["trajectory"] for row in train_rows + validation}) == len(
        train_rows
    ) + len(validation)
    manifest = dict(
        config=CONFIG,
        seeds=SEEDS,
        modes=MODES,
        train=train_id,
        validation=validation_id,
        runner_sha256=digest(Path(__file__)),
    )
    save(OUT / "manifest.json", manifest)
    results = [
        train(mode, seed, train_rows, validation) for mode in MODES for seed in SEEDS
    ]
    save(
        OUT / "results.json",
        dict(results=results, manifest_sha256=digest(OUT / "manifest.json")),
    )


if __name__ == "__main__":
    with training_lock(OUT):
        run()
