"""Fit paired full-board FoW value models with and without a Stockfish auxiliary."""

from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from experiments.learning import atomic_checkpoint as write_checkpoint
from rl.storage import training_lock
from experiments.collect.fow_board_value import OUT, board_features
from experiments.common import digest, save

CONFIG = dict(
    seed=127,
    epochs=6,
    batch=256,
    learning_rate=0.0003,
    weight_decay=0.0001,
    clip=1.0,
    teacher_weight=0.5,
    warmup=100,
    width=32,
)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class BoardValue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(20, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            ResidualBlock(width),
            ResidualBlock(width),
            nn.Conv2d(width, 16, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 64, 96),
            nn.SiLU(),
        )
        self.outcome = nn.Linear(96, 3)
        self.stockfish = nn.Linear(96, 1)

    def forward(self, boards):
        hidden = self.encoder(boards)
        return self.outcome(hidden), self.stockfish(hidden).squeeze(1).tanh()


def planes(pieces, visible, rights, ep, clock):
    units = F.one_hot(pieces.long(), 13)[:, :, 1:].transpose(1, 2).float()
    castling = rights.float().unsqueeze(2).expand(-1, -1, 64)
    en_passant = F.one_hot(ep.long(), 65)[:, :64].unsqueeze(1).float()
    halfmove = (clock.float()[:, None, None] / 100).expand(-1, 1, 64)
    return torch.cat(
        (units, visible.float(), castling, en_passant, halfmove), 1
    ).reshape(-1, 20, 8, 8)


class ValueLeaf:
    """Evaluate hypothetical leaves from full boards produced by the simulator."""

    def __init__(self, path):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.model = BoardValue(checkpoint["width"])
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, encoded, boards):
        features = (
            torch.as_tensor(np.asarray(items))
            for items in zip(*(board_features(b) for b in boards))
        )
        probabilities = self.model(planes(*features))[0].softmax(1)
        return probabilities[:, 2] - probabilities[:, 0]


def load_data(source):
    data = defaultdict(list)
    for name, sha in source["files"].items():
        path = OUT / name
        assert digest(path) == sha
        part = name.split("-")[0]
        with np.load(path, allow_pickle=False) as array:
            x = planes(
                *(
                    torch.from_numpy(array[key])
                    for key in ("pieces", "visible", "rights", "ep", "clock")
                )
            )
            data[part].append(
                (x, torch.from_numpy(array["target"]), torch.from_numpy(array["cp"]))
            )
    return {
        part: tuple(torch.cat(items) for items in zip(*chunks))
        for part, chunks in data.items()
    }


def metrics(probabilities, targets):
    value, outcome = probabilities[:, 2] - probabilities[:, 0], targets.float() - 1
    return dict(
        wdl_nll=float(F.nll_loss(probabilities.clamp_min(1e-8).log(), targets)),
        score_rmse=float((value - outcome).square().mean().sqrt()),
        score_corr=float(torch.corrcoef(torch.stack((value, outcome)))[0, 1]),
    )


def fit(name, datasets, teacher_weight):
    torch.manual_seed(CONFIG["seed"])
    x, y, cp = datasets["train"]
    eval_x, eval_y, _ = datasets["validation"]
    model = BoardValue(CONFIG["width"])
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    batch = CONFIG["batch"]
    total = CONFIG["epochs"] * math.ceil(len(y) / batch)
    warmup = CONFIG["warmup"]
    teacher = (cp / 500).tanh()
    logs, step, best = [], 0, None
    for epoch in range(CONFIG["epochs"]):
        model.train()
        for ids in torch.randperm(len(y)).split(batch):
            step += 1
            rate = (
                step / warmup
                if step <= warmup
                else 0.1
                + 0.9
                * (0.5 + 0.5 * math.cos(math.pi * (step - warmup) / (total - warmup)))
            )
            opt.param_groups[0]["lr"] = CONFIG["learning_rate"] * rate
            logits, prediction = model(x[ids])
            loss = F.cross_entropy(logits, y[ids])
            if teacher_weight:
                target = teacher[ids]
                available = torch.isfinite(target)
                if available.any():
                    loss += teacher_weight * F.smooth_l1_loss(
                        prediction[available], target[available], beta=0.2
                    )
            update_parameters(
                loss, opt, model.parameters(), CONFIG["clip"], set_to_none=True
            )
        with torch.inference_mode():
            prob = torch.cat(
                [model.eval()(block)[0].softmax(1) for block in eval_x.split(batch)]
            )
        stats = dict(epoch=epoch + 1, **metrics(prob, eval_y))
        logs.append(stats)
        if best is None or stats["wdl_nll"] < best["wdl_nll"]:
            best = stats
            path = OUT / f"{name}.pt"
            write_checkpoint(
                path,
                dict(
                    state_dict=model.state_dict(),
                    width=CONFIG["width"],
                    epoch=epoch + 1,
                    arm=name,
                    teacher_weight=teacher_weight,
                ),
                suffix=".tmp",
            )
        print(name, stats, flush=True)
    return dict(best=best, history=logs, sha256=digest(path))


def run():
    torch.set_num_threads(3)
    source_path = OUT / "collection.json"
    source = json.loads(source_path.read_text())
    assert digest(OUT / "manifest.json") == source["manifest_sha256"]
    datasets = load_data(source)
    train_y, eval_y = datasets["train"][1], datasets["validation"][1]
    base = torch.bincount(train_y, minlength=3).float()
    baseline = float(
        F.nll_loss((base / base.sum()).log().expand(len(eval_y), -1), eval_y)
    )
    arms = {
        "fow": fit("fow", datasets, 0.0),
        "fow-stockfish": fit("fow-stockfish", datasets, CONFIG["teacher_weight"]),
    }
    save(
        OUT / "fit.json",
        dict(
            settings=CONFIG,
            arms=arms,
            constant_wdl_nll=baseline,
            collection_sha256=digest(source_path),
            runner_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    with training_lock(OUT):
        run()
