"""Local king-safety correction to Misty v1.6's final catastrophe prune.

Derived from brianhliou/misty, revision 5ba2c31e52868ba79e34e3eb2e042e14847ab4a9,
src/fow_chess/engine_v2.py. SPDX-License-Identifier: GPL-3.0-or-later.
The upstream source and historical campaign snapshots remain unchanged.
"""

import os
import random
from types import MethodType

from fow_chess.engine_v2 import _GUARD_SEED_PRUNE

PATCH_ID = "king-safe-prune-v1"
GUARD_POLICIES = (PATCH_ID, "upstream")


def install(engine):
    """Install only on this engine; a later reset creates a fresh engine."""
    if getattr(engine, "guard_policy", None) == PATCH_ID:
        return
    engine._catastrophe_prune = MethodType(catastrophe_prune, engine)
    engine.guard_policy = PATCH_ID


def catastrophe_prune(self, move, action_values, frac, strategy):
    """Retain native material checks without increasing sampled king-loss risk.

    Redirects use the same belief sample as upstream. Material filtering may
    only choose moves at least as king-safe as the incoming move. The existing
    king-risk floor and value band remain; material safety breaks ties between
    equally king-safe candidates. A failed check retains the incoming move.
    """
    incoming_move = move
    try:
        if not action_values:
            return incoming_move
        from fow_chess.cfr.gt_cfr import _max_opponent_material_gain as _mmg, _SEE_VAL
        from fow_chess.cfr.leaf_eval import king_capture_imminent
        import chess as _c
        nmax = int(os.environ.get("FOW_HV_PRUNE_WORLDS", "1000"))
        n = min(self.enumerator.size, nmax)
        if n == 0:
            return move
        fens = self.enumerator.sample_root_fens(n=n, rng=random.Random(_GUARD_SEED_PRUNE))
        worlds = [_c.Board(f) for f in fens]
        cp = float(os.environ.get("FOW_HV_PRUNE_CP", "500"))  # Q/R-level loss
        # King is handled threshold-FREE (a 3% king-suicide is below any flat bar
        # yet above the safe moves' ~0%; a flat bar over-prunes the opening's
        # incidental king-risk). king_gap = the value-band the relative step
        # compares king-risk within.
        king_gap = float(os.environ.get("FOW_HV_PRUNE_KING_GAP", "0.2"))
        # NET-HANG floor (2026-08-21, prod game 42b652b6 move 24): the legacy
        # hang test nets the victim credit against the recapture
        # (loss = gross - cap_val >= cp), so queen-takes-DEFENDED-rook nets
        # 400cp and slips UNDER the 500cp floor — the prune scored the
        # game-losing Qxe8 at 0.0cp risk, and worse, its STEP-1 redirect moved
        # the commit BACK onto Qxe8 after _commit_material_check had correctly
        # switched away (the guard saves, the prune un-saves; the prune runs
        # last by design so its blind spot wins). With the floor set (>0):
        # ALSO flag a move when a policed piece is at stake (gross >= cp) and
        # the net SEE deficit is >= net_floor. 300 mirrors the material
        # guard's own FOW_COMMIT_MATERIAL_CP bar. Winning captures stay safe
        # (RxQ recaptured nets -400 < floor); exchange sacs stay playable
        # (R-for-minor nets ~170 < 300). 0 = OFF, byte-identical legacy.
        net_floor = float(os.environ.get("FOW_HV_PRUNE_NET_FLOOR", "0"))
        cache: dict[str, tuple[float, float, float]] = {}

        def hv_risk(m):
            key = m.uci()
            if key in cache:
                return cache[key]
            kf = mf = used = 0
            em = 0.0  # expected centipawn loss (severity), >= cp hangs only
            for w in worlds:
                if m not in w.pseudo_legal_moves and m not in w.legal_moves:
                    continue
                used += 1
                victim = w.piece_at(m.to_square)
                cap_val = _SEE_VAL[victim.piece_type] if victim else 0
                w2 = w.copy()
                try:
                    w2.push(m)
                except Exception:
                    pc = w2.piece_at(m.from_square)
                    if pc is None:
                        used -= 1
                        continue
                    w2.remove_piece_at(m.from_square)
                    w2.set_piece_at(m.to_square, pc)
                    w2.turn = not w2.turn
                if king_capture_imminent(w2, self.perspective) is not None:
                    kf += 1
                else:
                    gross = _mmg(w2, self.perspective, cp)
                    loss = gross - cap_val
                    if loss >= cp or (
                        net_floor > 0 and gross >= cp and loss >= net_floor
                    ):
                        mf += 1
                        em += loss
            r = (kf / used, mf / used, em / used) if used else (1.0, 1.0, 1.0e4)
            cache[key] = r
            return r

        def _resample(cands):
            """Keep the mix: re-sample among cands by their strategy weight
            (sampling regime), else the highest-value candidate."""
            if len(strategy) > 1:
                wts = [max(strategy.get(m, 0.0), 0.0) for m in cands]
                tot = sum(wts)
                if tot > 0:
                    r = self.rng.random() * tot
                    cum = 0.0
                    for m, wt in zip(cands, wts):
                        cum += wt
                        if r < cum:
                            return m
            return max(cands, key=lambda m: action_values.get(m, -2.0))

        # A material redirect must never undo king safety established by search
        # or the preceding guard. King-death worlds contribute to kf, not em,
        # so em alone incorrectly treats certain king loss as material-safe.
        incoming_king_risk = hv_risk(incoming_move)[0]
        king_compatible = [m for m in action_values
                           if hv_risk(m)[0] <= incoming_king_risk + 1e-9]

        # STEP 1 — MATERIAL. Default: flat hard veto on hang-FRACTION (>= frac).
        # Adaptive (FOW_HV_PRUNE_ADAPTIVE=1): veto on severity-weighted EXPECTED
        # loss (prob x material centipawns) against a threshold that LOOSENS with
        # |P| — tight when belief is sharp (opening/endgame, where the catastrophes
        # cluster), loose in heavy fog (large |P|) where every move hangs in some
        # worlds and a flat bar would paralyze. NOT value-gated: the opening hangs
        # are +EV (a 3% queen loss barely dents EV), so only a hard veto on
        # prob x severity catches them. Two measured signals (severity, |P|); one
        # base scalar (tau). Default OFF -> static path, byte-identical.
        _adaptive = (self._hv_prune_adaptive if self._hv_prune_adaptive is not None
                     else os.environ.get("FOW_HV_PRUNE_ADAPTIVE") == "1")
        if _adaptive:
            tau = (self._hv_prune_tau if self._hv_prune_tau is not None
                   else float(os.environ.get("FOW_HV_PRUNE_TAU", "20")))     # base cp floor
            pref = (self._hv_prune_pref if self._hv_prune_pref is not None
                    else float(os.environ.get("FOW_HV_PRUNE_PREF", "100")))  # |P| reference
            pmax = (self._hv_prune_pmax if self._hv_prune_pmax is not None
                    else float(os.environ.get("FOW_HV_PRUNE_PMAX", "8")))    # max loosening
            tau_eff = tau * min(max(self.enumerator.size / pref, 1.0), pmax)
            mat_safe = [m for m in king_compatible if hv_risk(m)[2] < tau_eff]
            if mat_safe and hv_risk(move)[2] >= tau_eff:
                move = _resample(mat_safe)
        else:
            mat_safe = [m for m in king_compatible if hv_risk(m)[1] < frac]
            if mat_safe and hv_risk(move)[1] >= frac:
                move = _resample(mat_safe)
        # STEP 2 — KING. Redirect to the lowest-king-risk value-comparable move ONLY
        # if the picked move's king-risk exceeds the FLOOR. The legacy threshold-free
        # step (floor=0) shaved a negligible 1.2% king-risk for a materially-worse move
        # (exd5 -> Qxd5, game 81fa6bda, a LOSS). Above the floor (the ~3% d7d5 suicide)
        # the validated threshold-free redirect still fires. floor=0 = byte-identical.
        king_floor = (self._hv_prune_king_floor if self._hv_prune_king_floor is not None
                      else float(os.environ.get("FOW_HV_PRUNE_KING_FLOOR", "0")))
        best_v = max(action_values.values())
        # Compare king safety before preferring material safety. Otherwise a
        # sacrifice that saves the king can disappear from the candidate pool.
        band = [m for m in king_compatible
                if best_v - action_values.get(m, -2.0) <= king_gap]
        if band and hv_risk(move)[0] > king_floor:
            min_kr = min(hv_risk(m)[0] for m in band)
            if hv_risk(move)[0] > min_kr + 1e-9:
                safest = [m for m in band if hv_risk(m)[0] <= min_kr + 1e-9]
                material_ties = [m for m in safest if m in mat_safe]
                move = _resample(material_ties or safest)
        return move
    except Exception:
        return incoming_move  # never undo the preceding guard after an error

