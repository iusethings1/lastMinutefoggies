"""Ground-truth label and average-precision calculations for Misty audits."""

import numpy as np


from referee import outcome, position_key


def truth_labels(board, repetitions, moves):
    result = "0-1" if board.turn else "1-0"
    labels = []
    for move in moves:
        board.push(move)
        key = position_key(board)
        repetitions[key] += 1
        labels.append(outcome(board, repetitions) == (result, "King capturable"))
        repetitions[key] -= 1
        board.pop()
    return np.array(labels, dtype=np.float64)


def average_precision(y, probability):
    order = np.argsort(-probability, kind="stable")
    counts = y[order].cumsum()
    ends = np.r_[np.flatnonzero(np.diff(probability[order]) != 0), len(order) - 1]
    tp = counts[ends]
    return float((np.diff(np.r_[0, tp]) * tp / (ends + 1)).sum() / counts[-1])
