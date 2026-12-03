"""Fit outcome-aligned fog-only and sampled-state leaf heads."""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.learning import update_parameters
from rl.policy import load_policy
from starters.shared.boosted_features import boosted_planes
from experiments.collect.leaf_value import ACTOR, ACTOR_HASH, OUT, SYMBOLS, board_tokens
from experiments.common import digest, save

SEEDS = (11, 23, 47)


class LeafHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(46, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(dimension + 128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 3),
        )

    def forward(self, features, boards):
        return self.head(torch.cat([features, self.spatial(boards)], 1))


def board_planes(encoded):
    return F.one_hot(encoded.long(), 13).transpose(1, 2).reshape(-1, 13, 8, 8).float()


def encode(actor, tokens):
    features, boards, critic = [], [], []
    with torch.no_grad():
        for batch in tokens.split(48):
            planes = boosted_planes(batch)
            _, value, hidden = actor(planes)
            features.append(hidden)
            boards.append(torch.cat([planes[:, :14], planes[:, -19:]], 1))
            critic.append(value.flatten())
    return torch.cat(features), torch.cat(boards), torch.cat(critic)


def open_data(part, actor, collection):
    path = OUT / f"{part}.npz"
    assert digest(path) == collection["partition_hashes"][part]
    with np.load(path, allow_pickle=False) as archive:
        data = {k: torch.from_numpy(archive[k]) for k in archive.files}
    data["features"], data["fog"], data["critic"] = encode(actor, data["tokens"])
    data["full"] = board_planes(data["board"])
    return data


def statistics(probabilities, data):
    target = data["wdl"]
    actual = target.float() - 1
    values = probabilities[:, 2] - probabilities[:, 0]
    return dict(
        positions=len(target),
        games=len(torch.unique(data["game"])),
        nll=float(F.nll_loss(probabilities.clamp_min(1e-9).log(), target)),
        accuracy=float((probabilities.argmax(1) == target).float().mean()),
        centered_rmse=float((values - actual).square().mean().sqrt()),
        centered_corr=float(torch.corrcoef(torch.stack([values, actual]))[0, 1]),
    )


class LeafEnsemble:
    """Search callback. Full boards are hypothetical simulator states."""

    def __init__(self, actor, paths):
        self.actor = actor
        self.heads = []
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert saved["actor_sha256"] == ACTOR_HASH
            head = LeafHead(saved["feature_dim"])
            head.load_state_dict(saved["state_dict"])
            self.heads.append(head.eval())
            if len(self.heads) == 1:
                self.mean, self.std, self.privileged = (
                    saved["mean"],
                    saved["std"],
                    saved["privileged"],
                )
            else:
                assert self.privileged == saved["privileged"]
                assert torch.equal(self.mean, saved["mean"]) and torch.equal(
                    self.std, saved["std"]
                )

    @torch.inference_mode()
    def __call__(self, encoded, boards):
        h, fog, _ = encode(self.actor, encoded)
        if self.privileged:
            characters = [
                "".join(
                    board.piece_at(sq).symbol() if board.piece_at(sq) else "-"
                    for sq in range(64)
                )
                for board in boards
            ]
            full = board_planes(
                torch.tensor(
                    [
                        board_tokens(chars, b.turn)
                        for chars, b in zip(characters, boards)
                    ]
                )
            )
        else:
            full = fog.new_zeros((len(fog), 13, 8, 8))
        x = torch.cat([fog, full], 1)
        h = ((h - self.mean) / self.std).clamp(-10, 10)
        p = torch.stack([head(h, x).softmax(1) for head in self.heads]).mean(0)
        return p[:, 2] - p[:, 0]


def main():
    torch.set_num_threads(3)
    assert digest(ACTOR) == ACTOR_HASH
    actor, meta = load_policy(ACTOR)
    assert meta["update"] == 320
    collection = json.loads((OUT / "collection.json").read_text())
    train, val = [
        open_data(part, actor, collection) for part in ("train", "validation")
    ]
    assert not set(train["game"].tolist()) & set(val["game"].tolist())
    mean, std = train["features"].mean(0), train["features"].std(0).clamp_min(0.05)
    for data in (train, val):
        data["features"] = ((data["features"] - mean) / std).clamp(-10, 10)
    constant = torch.bincount(train["wdl"], minlength=3).float()
    constant = (constant / constant.sum()).expand(len(val["wdl"]), -1)
    actual = val["wdl"].float() - 1
    baseline = statistics(constant, val)
    baseline["centered_corr"] = None
    raw = dict(
        rmse=float((val["critic"] - actual).square().mean().sqrt()),
        corr=float(torch.corrcoef(torch.stack([val["critic"], actual]))[0, 1]),
    )
    runs = []
    for privileged in (False, True):
        for data in (train, val):
            full = data["full"] if privileged else torch.zeros_like(data["full"])
            data["boards"] = torch.cat([data["fog"], full], 1)
        predictions, identities = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = LeafHead(len(mean))
            optimizer = torch.optim.AdamW(
                head.parameters(), lr=0.0003, weight_decay=0.0001
            )
            for _ in range(8):
                for batch in torch.randperm(len(train["wdl"])).split(128):
                    loss = F.cross_entropy(
                        head(train["features"][batch], train["boards"][batch]),
                        train["wdl"][batch],
                    )
                    update_parameters(loss, optimizer, head.parameters(), 1.0)
            with torch.inference_mode():
                predictions.append(
                    head.eval()(val["features"], val["boards"]).softmax(1)
                )
            path = OUT / f"leaf{int(privileged)}-{seed}.pt"
            torch.save(
                dict(
                    state_dict=head.state_dict(),
                    privileged=privileged,
                    feature_dim=len(mean),
                    actor_sha256=ACTOR_HASH,
                    mean=mean,
                    std=std,
                ),
                path,
            )
            identities.append(dict(file=path.name, sha256=digest(path)))
        probability = torch.stack(predictions).mean(0)
        run = dict(
            privileged=privileged,
            metrics=statistics(probability, val),
            checkpoints=identities,
        )
        runs.append(run)
        print(json.dumps(run), flush=True)
    save(
        OUT / "fit-results.json",
        dict(
            runs=runs,
            baseline_constant=baseline,
            inherited_critic=raw,
            settings=dict(
                seeds=list(SEEDS), epochs=8, batch=128, lr=0.0003, decay=0.0001, clip=1
            ),
            source_hashes=collection["partition_hashes"],
            runner_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
