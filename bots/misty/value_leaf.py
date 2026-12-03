"""Full-board WDL evaluation at Misty's Stockfish-compatible search boundary."""

from collections import OrderedDict
import time

import chess
import fow_rust
import numpy as np
import torch

from experiments.collect.fow_board_value import SYMBOLS
from experiments.train.fow_board_value import ValueLeaf, planes

BITS = np.arange(64, dtype=np.uint64)


def native_board_features(board):
    if board.turn == chess.BLACK:
        board = board.copy(stack=False)
        board.apply_mirror()
    pieces = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        pieces[square] = SYMBOLS.index(piece.symbol())
    ep = 64 if board.ep_square is None else board.ep_square
    common = (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[True],
        board.occupied_co[False],
        board.castling_rights,
        ep,
    )
    masks = [fow_rust.visible_squares_bb(*common, side) for side in (True, False)]
    visible = (np.asarray(masks, dtype=np.uint64)[:, None] >> BITS) & 1
    rights = [int(board.has_kingside_castling_rights(side)) for side in (True, False)]
    rights += [int(board.has_queenside_castling_rights(side)) for side in (True, False)]
    return pieces, visible.astype(np.uint8), rights, ep, min(100, board.halfmove_clock)


class MistyValueLeaf:
    def __init__(self, checkpoint, stockfish, weight):
        self.model = ValueLeaf(checkpoint).model
        self.stockfish = stockfish
        self.weight = weight
        self._children_cache = OrderedDict()
        self.children_cache_hits = self.children_cache_misses = 0
        self.children_wall_ns = self.eval_wall_ns = 0

    @property
    def fallback_count(self):
        return self.stockfish.fallback_count

    @torch.inference_mode()
    def values(self, boards, perspective):
        features = [
            torch.as_tensor(np.asarray(items))
            for items in zip(*(native_board_features(b) for b in boards))
        ]
        probability = self.model(planes(*features))[0].softmax(1)
        values = probability[:, 2] - probability[:, 0]
        return [
            float(value) if board.turn == perspective else -float(value)
            for board, value in zip(boards, values)
        ]

    def evaluate(self, board, perspective):
        started = time.monotonic_ns()
        try:
            score = self.values([board], perspective)[0]
            if self.weight == 1.0:
                return score
            return self.weight * score + (1 - self.weight) * self.stockfish.evaluate(
                board, perspective
            )
        finally:
            self.eval_wall_ns += time.monotonic_ns() - started

    def evaluate_children(self, board, perspective):
        started = time.monotonic_ns()
        try:
            return self._evaluate_children(board, perspective)
        finally:
            self.children_wall_ns += time.monotonic_ns() - started

    def _evaluate_children(self, board, perspective):
        key = (board.fen(en_passant="fen"), perspective)
        if key in self._children_cache:
            self._children_cache.move_to_end(key)
            self.children_cache_hits += 1
            return self._children_cache[key]
        self.children_cache_misses += 1
        prior = (
            self.stockfish.evaluate_children(board, perspective)
            if self.weight < 1.0
            else None
        )
        moves = list(prior) if prior is not None else list(board.legal_moves)
        if not moves:
            return {}
        children = []
        for move in moves:
            child = board.copy(stack=False)
            child.push(move)
            children.append(child)
        scores = self.values(children, perspective)
        values = dict(zip(moves, scores))
        if prior is not None:
            values = {
                move: self.weight * score + (1 - self.weight) * prior[move]
                for move, score in values.items()
            }
        self._children_cache[key] = values
        if len(self._children_cache) > 100_000:
            self._children_cache.popitem(last=False)
        return values

    def close(self):
        self.stockfish.close()
