"""Fit calibrated root danger heads with observation-only king attack geometry."""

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
from rl.policy import load_policy
from rl.storage import training_lock
from search.root_update import kl_reweight
from starters.shared.boosted_features import SYMBOLS, TOKEN_COUNT
from analysis.replays import actor_inputs
from experiments.statistics import score_delta
from experiments.audit.misty_action_student import MATCHES, terminal_roots
from experiments.components.risk_labels import average_precision
from experiments.common import digest, save
from experiments.components.risk_model import RiskHead
from experiments.train.misty_action_student import (
    ACTOR,
    ACTOR_HASH,
    OUT as TEACHER,
    load,
    prepare,
)

OUT = TEACHER / "tactical-risk"
SEEDS = (2468121, 2468137)
EPOCHS, BATCH, LR = 20, 32, 3e-4
PAIR_GAP, PAIR_WEIGHT = 0.10, 0.15
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
EMPTY, FOG = SYMBOLS.index("-"), SYMBOLS.index("?")
FEATURES = 8 * 3 + 3 * 3 + 3


def ray(square, dx, dy):
    x, y = chess.square_file(square), chess.square_rank(square)
    while True:
        x, y = x + dx, y + dy
        if not (0 <= x < 8 and 0 <= y < 8):
            return
        yield chess.square(x, y)


RAYS = tuple(
    tuple(tuple(ray(square, dx, dy)) for dx, dy in DIRECTIONS)
    for square in chess.SQUARES
)


def danger_features(tokens, actions):
    # The latest view and explicitly stale sightings precede every candidate.
    assert len(tokens) == TOKEN_COUNT
    white = bool(tokens[2 + 69])
    current = tokens[2:66]
    stale = tokens[-128:-64]
    ages = tokens[-64:]
    ours = SYMBOLS.index("K" if white else "k")
    enemy_offset = 6 if white else 0
    king = current.index(ours)
    outputs = []
    for action in actions:
        origin, target = divmod(action, 64)
        after = list(current)
        mover = after[origin]
        after[origin] = EMPTY
        after[target] = mover
        castled = mover == ours and abs(target - origin) == 2
        if castled:
            rook_from = chess.square(
                7 if target > origin else 0, chess.square_rank(origin)
            )
            rook_to = (target + origin) // 2
            after[rook_to], after[rook_from] = after[rook_from], EMPTY
        ep = (
            mover == (0 if white else 6)
            and target % 8 != origin % 8
            and current[target] == EMPTY
        )
        if ep:
            after[chess.square(target % 8, origin // 8)] = EMPTY
        royal = target if mover == ours else king

        def cues(squares, attackers, stop=False):
            fog = direct = memory = 0.0
            for square in squares:
                piece = after[square]
                if piece == FOG:
                    fog += 1
                    if stale[square] in attackers:
                        memory = max(memory, math.exp(-ages[square] / 12))
                elif piece in attackers:
                    direct = 1.0
                if stop and piece not in (EMPTY, FOG):
                    break
            return [fog / 8, memory, direct]

        info = []
        for i, squares in enumerate(RAYS[royal]):
            attackers = (enemy_offset + 4, enemy_offset + (3 if i < 4 else 2))
            info.extend(cues(squares, attackers, stop=True))
        knight = chess.SquareSet(chess.BB_KNIGHT_ATTACKS[royal])
        pawn = chess.SquareSet(chess.BB_PAWN_ATTACKS[white][royal])
        adjacent = chess.SquareSet(chess.BB_KING_ATTACKS[royal])
        for squares, kind in ((knight, 1), (pawn, 0), (adjacent, 5)):
            info.extend(cues(squares, (enemy_offset + kind,)))
        info.extend((float(mover == ours), float(castled), float(ep)))
        outputs.append(info)
    return torch.tensor(outputs, dtype=torch.float32)


class Head(nn.Module):
    def __init__(self, dim, prevalence, geometry):
        super().__init__()
        self.base = RiskHead(dim, True)
        self.geometry = (
            nn.Sequential(nn.Linear(FEATURES, 48), nn.SiLU(), nn.Linear(48, 1))
            if geometry
            else None
        )
        nn.init.zeros_(self.base.out[-1].weight)
        nn.init.constant_(
            self.base.out[-1].bias, math.log(prevalence / (1 - prevalence))
        )
        if self.geometry is not None:
            nn.init.zeros_(self.geometry[-1].weight)
            nn.init.zeros_(self.geometry[-1].bias)

    def forward(self, data, ids):
        row, slot = data["valid"][ids].nonzero(as_tuple=True)
        actions = data["moves"][ids][row, slot]
        result = self.base(data["x"][ids], data["board"][ids], row, actions)
        if self.geometry is not None:
            result = result + self.geometry(data["geometry"][ids[row], slot]).flatten()
        dense = result.new_zeros(data["moves"][ids].shape)
        dense[row, slot] = result
        return dense


def attach(data, rows, mean, std):
    data["x"] = ((data["x"] - mean) / std).clamp(-10, 10)
    data["geometry"] = torch.zeros((*data["moves"].shape, FEATURES))
    for i, row in enumerate(rows):
        data["geometry"][i, : len(row["moves"])] = danger_features(
            row["tokens"], row["moves"]
        )


def ranking_loss(logits, risk, valid):
    gaps = risk[:, :, None] - risk[:, None, :]
    pairs = (gaps >= PAIR_GAP) & valid[:, :, None] & valid[:, None, :]
    differences = logits[:, :, None] - logits[:, None, :]
    weighted = (F.softplus(-differences) * gaps).masked_fill(~pairs, 0.0)
    n = gaps.masked_fill(~pairs, 0.0).sum((1, 2))
    return (weighted.sum((1, 2)) / n.clamp_min(PAIR_GAP)).sum() / (
        n > 0
    ).sum().clamp_min(1)


@torch.inference_mode()
def probabilities(model, data):
    return torch.cat(
        [
            model(data, batch).sigmoid()
            for batch in torch.arange(len(data["moves"])).split(64)
        ]
    )


def metrics(p, y):
    return dict(
        bce=float(F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y)),
        brier=float((p - y).square().mean()),
        mean_prediction=float(p.mean()),
    )


def fit(train, dev, prevalence, geometry, ranking, seed):
    torch.manual_seed(seed)
    model = Head(train["x"].shape[1], prevalence, geometry)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    trace, best, state = [], float("inf"), None
    for epoch in range(EPOCHS + 1):
        model.eval()
        p = probabilities(model, dev)[dev["valid"]]
        val = dict(epoch=epoch, **metrics(p, dev["risk"][dev["valid"]]))
        trace.append(val)
        if val["bce"] < best:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best, selected = val["bce"], val
        if epoch == EPOCHS:
            break
        model.train()
        for ids in torch.randperm(len(train["moves"])).split(BATCH):
            logits = model(train, ids)
            target, valid = train["risk"][ids], train["valid"][ids]
            loss = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
            if ranking:
                loss = loss + PAIR_WEIGHT * ranking_loss(logits, target, valid)
            update_parameters(loss, opt, model.parameters(), 1.0, set_to_none=True)
    model.load_state_dict(state)
    return model.eval(), selected, trace


def true_roots():
    source = TEACHER / "risk-audit.json"
    audited = json.loads(source.read_text())
    manifest = TEACHER / "manifest.json"
    assert digest(manifest) == audited["manifest_sha256"]
    by_index = {r["index"]: r for r in json.loads(manifest.read_text())["roots"]}
    rows = []
    for row in audited["rows"]:
        root = by_index[row["index"]]
        path = ROOT / "game_data" / root["source"]["file"]
        assert digest(path) == root["source"]["sha256"]
        tokens, moves = actor_inputs(
            json.loads(path.read_text()), root["ply"], root["side"] == "white"
        )
        n = len(moves)
        assert n == len(row["actual"])
        rows.append(
            dict(
                tokens=tokens,
                moves=[m.from_square * 64 + m.to_square for m in moves],
                value=[0.0] * n,
                chosen=[0.0] * n,
                risk=row["actual"],
                teacher=row["risk"],
            )
        )
    return rows


def audit(prediction, data, rows):
    before, after, targets, estimates = [], [], [], []
    for i, row in enumerate(rows):
        valid = data["valid"][i]
        risk = prediction[i, valid].numpy()
        actual = np.asarray(row["risk"], dtype=np.float64)
        # prepare() keeps a uniform floor for policy fitting. Recover the original
        # frozen actor distribution so the risk experiment changes only the tilt.
        prior = (
            data["prior"][i, valid].double().exp().numpy() - 0.05 / len(actual)
        ) / 0.95
        prior = prior.clip(0.0)
        prior /= prior.sum()
        tilted, _ = kl_reweight(prior, -risk, 0.05, max_inverse_temperature=4.0)
        before.append(prior @ actual)
        after.append(tilted @ actual)
        targets.extend(actual)
        estimates.extend(risk)
    y, p = np.asarray(targets), np.asarray(estimates)
    return dict(
        average_precision=average_precision(y, p),
        brier=float(np.mean((y - p) ** 2)),
        prior_fatal_mass=float(np.mean(before)),
        tilted_fatal_mass=float(np.mean(after)),
        reduction=score_delta(np.asarray(before) - after),
    )


def run():
    torch.set_num_threads(1)
    assert digest(ACTOR) == ACTOR_HASH
    actor, _ = load_policy(ACTOR)
    actor.requires_grad_(False)
    train_rows, train_id = load(TEACHER / "train", "train")
    dev_rows, dev_id = load(TEACHER / "validation", "validation")
    locked = true_roots()
    terminal, _ = terminal_roots(MATCHES / "terminal-audit.json")
    all_rows = (train_rows, dev_rows, locked, terminal)
    train, dev, true, losses = (prepare(actor, rows) for rows in all_rows)
    mean, std = train["x"].mean(0), train["x"].std(0).clamp_min(0.05)
    for data, rows in zip((train, dev, true, losses), all_rows):
        attach(data, rows, mean, std)
    prevalence = float(train["risk"][train["valid"]].mean())
    constant = metrics(
        torch.full_like(dev["risk"][dev["valid"]], prevalence),
        dev["risk"][dev["valid"]],
    )
    teacher = torch.zeros_like(true["risk"])
    for i, row in enumerate(locked):
        teacher[i, : len(row["teacher"])] = torch.tensor(row["teacher"])
    result = {}
    for geometry in (False, True):
        for ranking in (False, True):
            name = ("geometry" if geometry else "generic") + (
                "-rank" if ranking else "-bce"
            )
            history, predictions, terminal_predictions = [], [], []
            for seed in SEEDS:
                model, selected, trace = fit(
                    train, dev, prevalence, geometry, ranking, seed
                )
                path = OUT / f"{name}-{seed}.pt"
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        geometry=geometry,
                        mean=mean,
                        std=std,
                        actor_sha256=ACTOR_HASH,
                        prevalence=prevalence,
                        epoch=selected["epoch"],
                    ),
                    path,
                )
                history.append(
                    dict(
                        seed=seed,
                        selected=selected,
                        trace=trace,
                        file=path.name,
                        sha256=digest(path),
                    )
                )
                predictions.append(
                    (probabilities(model, dev), probabilities(model, true))
                )
                terminal_predictions.append(probabilities(model, losses))
            dev_p, true_p = (torch.stack(arms).mean(0) for arms in zip(*predictions))
            result[name] = dict(
                runs=history,
                validation=metrics(dev_p[dev["valid"]], dev["risk"][dev["valid"]]),
                locked=audit(true_p, true, locked),
                terminal=audit(
                    torch.stack(terminal_predictions).mean(0), losses, terminal
                ),
            )
            print(
                name, {k: v for k, v in result[name].items() if k != "runs"}, flush=True
            )
    save(
        OUT / "results.json",
        dict(
            results=result,
            prevalence=prevalence,
            constant=constant,
            sampled_teacher=audit(teacher, true, locked),
            train=train_id,
            validation=dev_id,
            settings=dict(
                seeds=list(SEEDS),
                epochs=EPOCHS,
                batch=BATCH,
                lr=LR,
                pair_gap=PAIR_GAP,
                pair_weight=PAIR_WEIGHT,
            ),
            actor_sha256=ACTOR_HASH,
            runner_sha256=digest(Path(__file__)),
            locked_sha256=digest(TEACHER / "risk-audit.json"),
            terminal_sha256=digest(MATCHES / "terminal-audit.json"),
        ),
    )


if __name__ == "__main__":
    with training_lock(OUT):
        run()
