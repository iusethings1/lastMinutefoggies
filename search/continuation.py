"""Batched fixed-policy continuation search over sampled legal histories."""
from copy import deepcopy
from dataclasses import dataclass

import chess
import numpy as np
import torch

from referee import observation, position_key
from search.two_ply import check_time, reconstruct, record, terminal_value, tokens, update_context
from starters.shared.boosted_features import boosted_planes


@dataclass
class Branch:
    sample: int
    action: int
    board: chess.Board
    repetitions: dict
    contexts: dict
    ply: int

    def advance(self, move, root_side, draw_value):
        record(self.contexts[self.board.turn], move)
        self.board.push(move)
        self.ply += 1
        self.repetitions[position_key(self.board)] += 1
        value = terminal_value(self.board, self.repetitions, root_side, self.ply, draw_value)
        if value is None:
            for side, context in self.contexts.items():
                update_context(context, observation(self.board, side), self.ply)
        return value


def sample_move(logits, context, quantile, temperature):
    candidates = [move for move in context[0].legal_moves() if move.promotion in (None, chess.QUEEN)]
    if not candidates:
        raise ValueError('Nonterminal hypothetical position has no candidate moves')
    ids = [move.from_square * 64 + move.to_square for move in candidates]
    cumulative = (logits[ids].double() / temperature).softmax(0).numpy().cumsum()
    return candidates[min(int(np.searchsorted(cumulative, quantile)), len(candidates) - 1)]


@torch.inference_mode()
def estimate_continuation(model, states, moves, root_tokens, rng, deadline, *,
                          depth, samples, temperature=.9, leaf_evaluator=None,
                          predict_tokens=None):
    """Roll out up to depth plies including the forced root move.

    Each player samples from its own simulated view. Shared state draws and
    shared action quantiles pair candidate comparisons. The optional leaf
    evaluator uses the centered, undiscounted convention from two_ply.
    A token predictor can supply the same policy and value with a different
    inference backend.
    """
    if depth < 2 or depth % 2 or samples < 1:
        raise ValueError('Use an even depth >= 2 and at least one sample')
    check_time(deadline)
    weights = np.asarray([state.weight for state in states], dtype=float)
    cumulative = np.cumsum(weights / weights.sum())
    indices = np.minimum(np.searchsorted(cumulative, (rng.random() + np.arange(samples)) / samples),
                         len(states) - 1)
    quantiles = rng.random((depth - 1, samples))
    gamma, draw_value = (.99, .1) if leaf_evaluator is None else (1., 0.)
    values = np.empty((samples, len(moves)))
    contexts = {}
    branches = []
    root_side = states[0].board.turn
    for sample, index in enumerate(indices):
        check_time(deadline)
        state = states[index]
        if index not in contexts:
            contexts[index] = reconstruct(state.history, deadline)
            assert tokens(contexts[index][root_side]) == root_tokens
        for action, move in enumerate(moves):
            check_time(deadline)
            branch = Branch(sample, action, state.board.copy(stack=False), state.repetitions.copy(),
                            deepcopy(contexts[index]), len(state.history))
            result = branch.advance(move, root_side, draw_value)
            if result is None:
                branches.append(branch)
            else:
                values[sample, action] = result

    for step in range(1, depth + 1):
        if not branches:
            break
        check_time(deadline)
        encoded = torch.tensor([tokens(b.contexts[b.board.turn]) for b in branches], dtype=torch.uint8)
        if step == depth:
            if leaf_evaluator is None:
                output = model(boosted_planes(encoded)) if predict_tokens is None else predict_tokens(encoded)
                leaf = output[1].flatten()
            else:
                leaf = leaf_evaluator(encoded, [b.board for b in branches])
            for branch, value in zip(branches, leaf):
                values[branch.sample, branch.action] = gamma ** (step // 2) * float(value)
            break
        output = model(boosted_planes(encoded)) if predict_tokens is None else predict_tokens(encoded)
        logits = output[0]
        surviving = []
        for branch, row in zip(branches, logits):
            check_time(deadline)
            move = sample_move(row, branch.contexts[branch.board.turn],
                               quantiles[step - 1, branch.sample], temperature)
            result = branch.advance(move, root_side, draw_value)
            if result is None:
                surviving.append(branch)
            else:
                values[branch.sample, branch.action] = gamma ** (step // 2) * result
        branches = surviving
    check_time(deadline)
    return values.mean(0)
