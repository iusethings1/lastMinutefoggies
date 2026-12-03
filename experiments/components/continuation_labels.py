"""Forced-prefix agents and paired terminal-label rollout workers."""

import hashlib


import json


from pathlib import Path


import chess


ROOT = Path(__file__).resolve().parents[2]


from rl.game import play_game


from experiments.components.policy_agent import Agent


from experiments.common import save


OUT = ROOT / "out/experiments/action-value-pilot-20261111"


SEED = 720031


MODELS = []


class PrefixAgent(Agent):
    def __init__(self, model, temperature, seed, forced):
        super().__init__(model, temperature, seed)
        self.forced = forced

    def observe(self, view, ply):
        super().observe(view, ply)
        self.ply = ply

    def act(self, remaining):
        if self.ply >= len(self.forced):
            return super().act(remaining)
        if self.ply == len(self.forced) - 1:
            tokens = self.boosted_history.encoded_tokens(self.tracker.rights)
            self.root_hash = hashlib.sha256(bytes(tokens)).hexdigest()
        move = chess.Move.from_uci(self.forced[self.ply])
        self.boosted_history.record_move(move)
        self.tracker.record_move(move)
        return move.uci()


def run_root(root, directory, seed_base=SEED, samples=4):
    path = directory / f"root-{root['index']:03}.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    tasks = [
        (candidate, opponent, sample)
        for candidate in range(4)
        for opponent in range(len(MODELS))
        for sample in range(samples)
    ]
    assert len(rows) <= len(tasks)
    for candidate, opponent, sample in tasks[len(rows) :]:
        forced = [*root["prefix"], root["actions"][candidate]]
        seed = seed_base + 100 * root["index"] + samples * opponent + sample
        player = PrefixAgent(*MODELS[0], 2 * seed, forced)
        other = PrefixAgent(*MODELS[opponent], 2 * seed + 1, forced)
        white, black = (player, other) if root["side"] == "white" else (other, player)
        replay = play_game(
            lambda: white, lambda: black, max_plies=1000, base=180.0, increment=2.0
        )
        if replay.get("failedSide") or replay["result"] not in (
            "1-0",
            "0-1",
            "1/2-1/2",
        ):
            save(directory / f"failure-{root['index']}.json", replay)
            raise RuntimeError(replay["reason"])
        assert [f["move"] for f in replay["frames"][1 : len(forced) + 1]] == forced
        assert player.root_hash == root["tokens_sha256"]
        result = replay["result"]
        score = (
            0.5
            if result == "1/2-1/2"
            else float(result == ("1-0" if root["side"] == "white" else "0-1"))
        )
        rows.append(
            dict(
                candidate=candidate,
                opponent=opponent,
                sample=sample,
                seed=seed,
                score=score,
                result=result,
                reason=replay["reason"],
                plies=len(replay["frames"]) - 1,
            )
        )
        save(path, rows)
    print(
        f"Root {root['index']:02} {root['partition']}: {len(rows)} continuations",
        flush=True,
    )
    return rows
