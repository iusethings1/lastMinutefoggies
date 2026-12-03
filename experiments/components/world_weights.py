"""Compatible-world weighting used by retained Misty fits."""

import numpy as np


import torch


from experiments.train.misty_world_ranker import SOURCE, encode_board, orient_tokens


OUT = SOURCE / "strong-holdout"


WORLDS, SEED, FLOOR = 256, 2550533, 0.25


@torch.inference_mode()
def weights(row, networks):
    side = row["side"]
    records, aux = orient_tokens(row["tokens"], side)
    boards = torch.tensor(
        [encode_board(fen, side) for fen in row["boards"]], dtype=torch.long
    )
    obs = torch.from_numpy(records)[None]
    extra = torch.from_numpy(aux)[None]
    distributions = dict(uniform=np.full(len(boards), 1.0 / len(boards)))
    for mode, ensemble in networks.items():
        estimates = []
        for network in ensemble:
            scores = []
            for batch in boards.split(64):
                valid = torch.ones((1, len(batch)), dtype=torch.bool)
                scores.append(network(obs, extra, batch[None], valid)[0][0])
            estimates.append(torch.cat(scores).double().softmax(0).numpy())
        distributions[mode] = FLOOR * distributions["uniform"] + (1 - FLOOR) * np.mean(
            estimates, axis=0
        )
    return boards.numpy(), distributions
