"""Causal actor inputs and terminal replay diagnostics. Full boards are labels only."""

import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

from referee import FowBoard, fow_moves, observation, outcome, position_key
from rl.policy import load_policy
from starters.shared.boosted_features import BoostedHistory
from starters.shared.moves import ObservationTracker, candidates, visibly_attacked
from training.datasets import observation_planes

from .io import ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def board_text(board):
    return "".join(
        (board.piece_at(sq).symbol() if board.piece_at(sq) else "-" for sq in range(64))
    )


def action_sets(board, tracker, repetitions):
    """Availability from observations; labels on separate full-board copies."""
    side = board.turn
    (visible_board, raw) = candidates(
        tracker.current, side, tracker.rights, tracker.previous, apply_king_safety=False
    )
    true_legal = set(fow_moves(board))
    require(
        set(raw) == true_legal, "observation/full-board legal candidate sets differ"
    )
    strict_safe = []
    for move in raw:
        visible_board.push(move)
        king = visible_board.king(side)
        safe = king is not None and (
            not visibly_attacked(visible_board, king, not side, tracker.current)
        )
        visible_board.pop()
        if safe:
            strict_safe.append(move)
    deployed = strict_safe or raw
    queen_only = [m for m in deployed if m.promotion in (None, chess.QUEEN)]
    fatal = []
    for move in raw:
        labeled_board = board.copy(stack=False)
        labeled_board.push(move)
        counts = repetitions.copy()
        counts[position_key(labeled_board)] += 1
        terminal = outcome(labeled_board, counts)
        losing_result = "0-1" if side else "1-0"
        if terminal == (losing_result, "King capturable"):
            fatal.append(move)
    return dict(
        raw=raw,
        strict_visible_safe=strict_safe,
        deployed=deployed,
        deployed_queen_only=queen_only,
        fatal=fatal,
    )


def audit(path):
    raw_bytes = path.read_bytes()
    replay = json.loads(raw_bytes)
    base = dict(
        file=path.name,
        replay_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        replay_id=replay.get("id"),
        reason=replay.get("reason"),
        result=replay.get("result"),
    )
    frames = replay.get("frames", [])
    if replay.get("result") not in ("1-0", "0-1", "1/2-1/2") or len(frames) < 2:
        return dict(base, status="unusable")
    if replay.get("reason") != "King capturable":
        return dict(base, status="other_terminal_reason")
    try:
        require(replay.get("rulesVersion") == "fow-v1", "incompatible rulesVersion")
        require(not replay.get("failedSide"), "King capturable replay has failedSide")
        board = FowBoard()
        trackers = {
            chess.WHITE: ObservationTracker(chess.WHITE),
            chess.BLACK: ObservationTracker(chess.BLACK),
        }
        repetitions = Counter({position_key(board): 1})
        last_decision = None
        verified_frames = 0
        for index, frame in enumerate(frames):
            require(frame["ply"] == index, f"nonconsecutive ply at {index}")
            require(frame["board"] == board_text(board), f"board mismatch at {index}")
            for side, label in ((chess.WHITE, "white"), (chess.BLACK, "black")):
                view = observation(board, side)
                require(
                    frame[label] == view, f"{label} observation mismatch at {index}"
                )
                trackers[side].observe(view)
            verified_frames += 1
            terminal = outcome(board, repetitions)
            if index == len(frames) - 1:
                require(
                    terminal == (replay["result"], replay["reason"]),
                    "final terminal result/reason mismatch",
                )
                break
            require(
                terminal is None, f"premature referee terminal at {index}: {terminal}"
            )
            move = chess.Move.from_uci(frames[index + 1]["move"])
            require(
                move in fow_moves(board), f"illegal recorded move at {index}: {move}"
            )
            if index == len(frames) - 2:
                side = board.turn
                losing_result = "0-1" if side else "1-0"
                require(replay["result"] == losing_result, "last mover is not loser")
                tracker = trackers[side]
                sets = action_sets(board, tracker, repetitions)
                require(
                    move in sets["raw"] and move in sets["fatal"],
                    "final action not raw-legal and fatal",
                )
                after = board.copy(stack=False)
                after.push(move)
                king = after.king(side)
                require(king is not None, "losing king missing")
                attackers = list(after.attackers(not side, king))
                checker_rows = [
                    dict(
                        square=chess.square_name(sq),
                        piece=after.piece_at(sq).symbol(),
                        visible_before_move=tracker.current[sq] != "?",
                    )
                    for sq in attackers
                ]
                visible_count = sum(
                    (row["visible_before_move"] for row in checker_rows)
                )
                visibility = (
                    "all_hidden"
                    if not visible_count
                    else "all_visible"
                    if visible_count == len(checker_rows)
                    else "mixed"
                )
                fatal = set(sets["fatal"])
                summaries = {}
                for name in (
                    "raw",
                    "strict_visible_safe",
                    "deployed",
                    "deployed_queen_only",
                ):
                    available = sets[name]
                    n = len(available)
                    nfatal = sum((m in fatal for m in available))
                    summaries[name] = dict(
                        count=n,
                        fatal=nfatal,
                        surviving=n - nfatal,
                        uniform_fatal_fraction=nfatal / n if n else None,
                        actual_action_eligible=move in available,
                    )
                side_name = "white" if side else "black"
                last_decision = dict(
                    decision_ply=index,
                    actual_action=move.uci(),
                    losing_side=side_name,
                    losing_teacher=replay.get(side_name),
                    losing_teacher_id=replay.get(side_name + "PlayerId"),
                    losing_version=replay.get(side_name + "Version"),
                    safety_fallback=not sets["strict_visible_safe"],
                    checker_visibility=visibility,
                    checkers=checker_rows,
                    action_summary=summaries,
                    actions={
                        name: [m.uci() for m in moves] for (name, moves) in sets.items()
                    },
                )
            trackers[board.turn].record_move(move)
            board.push(move)
            repetitions[position_key(board)] += 1
        require(last_decision is not None, "no final decision")
        return dict(
            base, status="included", verified_frames=verified_frames, **last_decision
        )
    except (ValueError, KeyError, TypeError, AssertionError) as error:
        return dict(base, status="excluded", error=str(error))


def summarize_tactics(rows):
    result = dict(games=len(rows))
    result["checker_visibility"] = dict(
        Counter((r["checker_visibility"] for r in rows))
    )
    result["safety_fallback_games"] = sum((r["safety_fallback"] for r in rows))
    result["action_sets"] = {}
    for key in ("raw", "strict_visible_safe", "deployed", "deployed_queen_only"):
        measurements = [r["action_summary"][key] for r in rows]
        valid = [m for m in measurements if m["count"]]
        eligible = [
            r for r in rows if r["action_summary"][key]["actual_action_eligible"]
        ]
        eligible_surviving = [
            r for r in eligible if r["action_summary"][key]["surviving"]
        ]
        total = sum((m["count"] for m in valid))
        result["action_sets"][key] = dict(
            nonempty_games=len(valid),
            candidate_actions=total,
            fatal_actions=sum((m["fatal"] for m in valid)),
            pooled_uniform_action_fatal_fraction=sum((m["fatal"] for m in valid))
            / total
            if total
            else None,
            mean_per_game_uniform_fatal_fraction=sum(
                (m["uniform_fatal_fraction"] for m in valid)
            )
            / len(valid)
            if valid
            else None,
            games_with_surviving_candidate=sum(
                (m["surviving"] > 0 for m in measurements)
            ),
            actual_fatal_action_eligible_games=len(eligible),
            eligible_games_with_surviving_candidate=len(eligible_surviving),
            eligible_surviving_checker_visibility=dict(
                Counter((r["checker_visibility"] for r in eligible_surviving))
            ),
        )
    return result


def check_synthetic():
    board = FowBoard("k3r3/8/8/8/8/8/P7/4K3 w - - 0 1")
    tracker = ObservationTracker(chess.WHITE, rights=0)
    tracker.observe(observation(board, chess.WHITE))
    require(tracker.current[chess.E8] == "?", "synthetic rook should be hidden")
    sets = action_sets(board, tracker, Counter({position_key(board): 1}))
    require(
        chess.Move.from_uci("a2a3") in sets["deployed"],
        "hidden threat must not leak into availability",
    )
    require(
        chess.Move.from_uci("a2a3") in sets["fatal"],
        "missed rook threat must label immediate loss",
    )
    require(
        chess.Move.from_uci("e1f1") not in sets["fatal"], "king escape must survive"
    )
    board = FowBoard("k7/8/8/8/8/8/P3r3/4K3 w - - 0 1")
    tracker = ObservationTracker(chess.WHITE, rights=0)
    tracker.observe(observation(board, chess.WHITE))
    sets = action_sets(board, tracker, Counter({position_key(board): 1}))
    require(
        chess.Move.from_uci("a2a3") not in sets["strict_visible_safe"],
        "visible threat must be filtered",
    )


def analyze_tactics(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline, terminal-conditioned audit of historical king-loss decisions.\n\nNo model inference, new matches, or training. Full boards are labels only."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "game_data")
    parser.add_argument(
        "--split",
        type=Path,
        default=ROOT
        / "out/experiments/boosted-outcome-wide-cnn-28107503/data_split.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "out/experiments/recipe-audit-20261110/terminal-tactics.json",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    check_synthetic()
    split_bytes = args.split.read_bytes()
    paths = [
        args.data_dir / Path(p).name for p in json.loads(split_bytes)["validation"]
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for index, row in enumerate(executor.map(audit, paths, chunksize=20), 1):
            rows.append(row)
            if index % 500 == 0:
                print(f"Audited {index:,}/{len(paths):,} validation files", flush=True)
    included = [r for r in rows if r["status"] == "included"]
    fingerprint = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["file"]):
        fingerprint.update(
            row["file"].encode() + b"\x00" + bytes.fromhex(row["replay_sha256"])
        )
    report = dict(
        schema="terminal_tactics_v1",
        provenance=dict(
            split=str(args.split.resolve()),
            split_sha256=hashlib.sha256(split_bytes).hexdigest(),
            validation_replay_fingerprint_sha256=fingerprint.hexdigest(),
            fingerprint_definition="Sorted basename + NUL + raw-content SHA256 digest",
            files=len(rows),
            usable_games=sum((r["status"] != "unusable" for r in rows)),
            status_counts=dict(Counter((r["status"] for r in rows))),
            terminal_reasons=dict(Counter((r["reason"] for r in rows))),
            verification="Every frame of included King capturable games: initial standard board, plies, full board, both observations, move legality, no premature terminal, final referee result/reason; raw observation availability equals full-board legality",
            verified_frames=sum((r["verified_frames"] for r in included)),
            synthetic_checks="Hidden-rook loss and escape; visible-rook strict filter",
        ),
        definitions=dict(
            sample="Last pre-loss decision in historical validation King capturable games only",
            raw="Legal actions generated only from causal player observations and own move history",
            strict_visible_safe="Raw actions not visibly exposing own king; may be empty",
            deployed="Strict visible-safe actions, or all raw actions if strict set is empty",
            deployed_queen_only="Deployed set with underpromotions removed as in current neural inference",
            fatal="Exact opponent King capturable terminal immediately after candidate own move, labeled with full board",
            surviving="Avoids that immediate terminal only; does not imply winning or lasting safety",
            checker_visibility="Attacker origins visible in decision-time observation, before losing move",
            pooled_uniform_action_fatal_fraction="Fatal candidate count / candidate count pooled across selected decisions",
            mean_per_game_uniform_fatal_fraction="Average of each selected decision fatal-count/candidate-count, not an actual policy probability",
        ),
        summary=summarize_tactics(included),
        by_losing_color={
            color: summarize_tactics([r for r in included if r["losing_side"] == color])
            for color in ("white", "black")
        },
        exclusions=[r for r in rows if r["status"] == "excluded"],
        games=rows,
        limitations=[
            "Terminal-conditioned retrospective sample, not representative decision frequency or playing strength.",
            "Full-board alternative labels are unavailable to the actor; existence of a surviving move does not establish achievable foresight.",
            "Teacher selection and repeatedly reused validation split are not a new untouched test.",
            "One-ply survival cannot distinguish long-term losses from recoverable positions.",
            "No policy probabilities, model predictions, training, or new matches were used.",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(args.output),
                provenance=report["provenance"],
                summary=report["summary"],
                exclusions=report["exclusions"][:10],
            ),
            indent=2,
        )
    )


def actor_inputs(replay, decision_ply, side):
    """Read only own views and already completed own moves, up to the root."""
    (tracker, history) = (ObservationTracker(side), BoostedHistory(side))
    for ply in range(decision_ply + 1):
        frame = replay["frames"][ply]
        assert frame["ply"] == ply
        view = frame["white" if side else "black"]
        tracker.observe(view)
        history.observe(view, ply)
        if ply < decision_ply and (ply % 2 == 0) == side:
            move = chess.Move.from_uci(replay["frames"][ply + 1]["move"])
            tracker.record_move(move)
            history.record_move(move)
    assert (decision_ply % 2 == 0) == side
    moves = [m for m in tracker.legal_moves() if m.promotion in (None, chess.QUEEN)]
    return (history.encoded_tokens(tracker.rights), moves)


def summarize_policy_risk(rows):
    out = {"positions": len(rows)}
    if not rows:
        return out
    for key in (
        "policy_fatal_probability",
        "uniform_fatal_probability",
        "top1_survives",
        "top8_contains_survivor",
        "random8_contains_survivor_probability",
    ):
        out["mean_" + key] = float(np.mean([r[key] for r in rows]))
    ranks = [
        r["first_survivor_rank"] for r in rows if r["first_survivor_rank"] is not None
    ]
    out["positions_with_surviving_candidate"] = len(ranks)
    out["median_first_survivor_rank_when_available"] = (
        float(np.median(ranks)) if ranks else None
    )
    return out


def analyze_policy_risk(argv=None):
    parser = argparse.ArgumentParser(
        description="Frozen-policy inference on historical terminal decisions, not new games."
    )
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT
        / "out/experiments/top-eleven-policies-round-robin-5400-20261107/snapshots/06.pt",
    )
    args = parser.parse_args(argv)
    source = ROOT / "out/experiments/recipe-audit-20261110/terminal-tactics.json"
    raw = source.read_bytes()
    audit = json.loads(raw)
    available = sorted(
        [r for r in audit["games"] if r["status"] == "included"],
        key=lambda r: r["file"],
    )
    selected = random.Random(args.seed).sample(
        available, min(args.sample_size, len(available))
    )
    torch.set_num_threads(1)
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    (model, saved) = load_policy(args.checkpoint)
    assert model.boosted and (not hasattr(model, "memory"))
    temperature = float(saved.get("inference_temperature", 0.9))
    assert temperature == 0.9
    (rows, tokens, candidate_moves) = ([], [], [])
    for row in selected:
        path = ROOT / "game_data" / row["file"]
        replay_bytes = path.read_bytes()
        assert hashlib.sha256(replay_bytes).hexdigest() == row["replay_sha256"]
        replay = json.loads(replay_bytes)
        side = row["losing_side"] == "white"
        (packed, moves) = actor_inputs(replay, row["decision_ply"], side)
        assert {m.uci() for m in moves} == set(row["actions"]["deployed_queen_only"])
        altered = copy.deepcopy(replay)
        altered["result"] = "changed label"
        altered["frames"] = altered["frames"][: row["decision_ply"] + 1]
        for frame in altered["frames"]:
            frame["board"] = "hidden labels removed"
            frame["black" if side else "white"] = "other private history removed"
        (altered_tokens, altered_moves) = actor_inputs(
            altered, row["decision_ply"], side
        )
        assert packed == altered_tokens and moves == altered_moves
        tokens.append(packed)
        candidate_moves.append(moves)
    with torch.inference_mode():
        for start in range(0, len(selected), 16):
            (logits, _, _) = model(
                observation_planes(
                    torch.tensor(tokens[start : start + 16], dtype=torch.uint8), "cpu"
                )
            )
            for offset, row in enumerate(selected[start : start + 16]):
                moves = candidate_moves[start + offset]
                indices = [m.from_square * 64 + m.to_square for m in moves]
                assert len(indices) == len(set(indices))
                probabilities = (
                    torch.softmax(logits[offset, indices] / temperature, 0)
                    .double()
                    .numpy()
                )
                assert (
                    np.isfinite(probabilities).all()
                    and abs(probabilities.sum() - 1) < 1e-05
                )
                fatal_set = set(row["actions"]["fatal"])
                fatal = np.array([m.uci() in fatal_set for m in moves])
                order = np.argsort(-probabilities, kind="stable")
                (n, unsafe, k) = (len(moves), int(fatal.sum()), min(8, len(moves)))
                safe_ranks = [i + 1 for (i, j) in enumerate(order) if not fatal[j]]
                rows.append(
                    dict(
                        file=row["file"],
                        replay_sha256=row["replay_sha256"],
                        decision_ply=row["decision_ply"],
                        losing_side=row["losing_side"],
                        token_sha256=hashlib.sha256(
                            bytes(tokens[start + offset])
                        ).hexdigest(),
                        candidates=n,
                        fatal_candidates=unsafe,
                        policy_fatal_probability=float(probabilities[fatal].sum()),
                        uniform_fatal_probability=unsafe / n,
                        top1_survives=not bool(fatal[order[0]]),
                        top8_contains_survivor=bool((~fatal[order[:k]]).any()),
                        random8_contains_survivor_probability=1
                        - (
                            math.comb(unsafe, k) / math.comb(n, k) if unsafe >= k else 0
                        ),
                        first_survivor_rank=min(safe_ranks) if safe_ranks else None,
                        actions=[
                            dict(move=m.uci(), probability=float(p), fatal=bool(f))
                            for (m, p, f) in zip(moves, probabilities, fatal)
                        ],
                    )
                )
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == checkpoint_hash
    report = dict(
        schema="terminal_policy_risk_v1",
        source=str(source.relative_to(ROOT)),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        seed=args.seed,
        sample_method="Uniform sample without replacement from filename-sorted included terminal decisions; fixed before inference",
        checkpoint=str(args.checkpoint.relative_to(ROOT)),
        checkpoint_sha256=checkpoint_hash,
        checkpoint_update=saved.get("update"),
        temperature=temperature,
        checkpoint_unchanged=True,
        causal_feature_and_mask_intervention_checks=len(rows),
        full=summarize_policy_risk(rows),
        recoverable=summarize_policy_risk(
            [r for r in rows if r["first_survivor_rank"] is not None]
        ),
        games=rows,
        limitations=[
            "Historical teacher-terminal-conditioned positions, not incumbent-policy trajectories or a general blunder rate.",
            "Full-board labels measure immediate survival only, not future winning chances or history-inferable safety.",
            "Top1 is an offline ranking diagnostic, not the deployed sampled action.",
            "Top8 and uniform random8 coverage are candidate-set diagnostics, not search outcome guarantees.",
            "No actions were sampled/executed, no new games/training, and no checkpoint was changed.",
        ],
    )
    out = source.parent / "terminal-policy-risk.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "checkpoint_update",
                    "checkpoint_sha256",
                    "full",
                    "recoverable",
                    "causal_feature_and_mask_intervention_checks",
                )
            },
            indent=2,
        )
    )
