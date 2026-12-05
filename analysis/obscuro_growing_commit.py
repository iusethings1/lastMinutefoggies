"""Authorized append-only tree revisions within one growing search epoch.

Topology may grow only by promoting explicit boundary leaves. Historical gadget
roots, utilities at old terminal nodes and private information never change.
Receipts from another controller or arbitrary changed game remain inadmissible.
"""
from analysis.obscuro_maxmargin import GadgetSearch, _current_policy, continuation_fingerprint
from analysis.obscuro_resolve import SharedContinuation, ResolveGadget
from analysis.obscuro_maxmargin import MaxmarginGadget
from analysis.obscuro_partial import PartialBlueprint


class GrowingGadgetSearch(GadgetSearch):
    def __init__(self, continuation, boundary_actors, current_policy=None):
        self._partial = PartialBlueprint(continuation.snapshot, boundary_actors)
        super().__init__(continuation, current_policy)
        self._revision_ids = (self.game_id,)
        self._step_revision = ()

    partial = property(lambda self: self._partial)
    revision_ids = property(lambda self: self._revision_ids)

    def rebind(self, partial):
        if not isinstance(partial, PartialBlueprint):
            raise ValueError('Typed partial game required for growing-tree revision')
        old, new = self.partial.snapshot, partial.snapshot
        a, b = old.forest.indexed_nodes, new.forest.indexed_nodes
        if not set(a) <= set(b) or old.root_weights != new.root_weights:
            raise ValueError('A growing revision cannot remove nodes or alter root chance')
        if self.partial.prefix_reach != partial.prefix_reach:
            raise ValueError('Growing revisions cannot replace historical prefix reach')
        if old.objective != new.objective:
            raise ValueError('A growing revision cannot change the search objective')
        ae, be = old.evidence_map(), new.evidence_map()
        old_boundary, new_boundary = dict(self.partial.boundary_actors), dict(partial.boundary_actors)
        promoted = set()
        for h, node in a.items():
            nxt = b[h]
            if (node.state != nxt.state or node.infosets != nxt.infosets or ae[h] != be[h]):
                raise ValueError('Existing history identity/private information changed')
            if node.role != 'leaf':
                if node != nxt:
                    raise ValueError('Only explicit boundary leaves may be promoted')
            elif nxt.role == 'leaf':
                if node != nxt or old_boundary[h] != new_boundary[h]:
                    raise ValueError('Unexpanded boundary value/actor changed')
            else:
                expected = 'us' if old_boundary[h] == 0 else 'opponent'
                if nxt.role != expected:
                    raise ValueError('Boundary promotion changed its acting player')
                promoted.add(h)
        added = set(b)-set(a)
        descendants = new.forest.descendants(promoted) if promoted else frozenset()
        if added != descendants-set(a):
            raise ValueError('New histories must descend exclusively from promoted boundaries')
        if not promoted and added:
            raise ValueError('Unattached additions are not a growing revision')
        # Keep the SAME historical grouping, conditional chance, alternates and
        # gift provenance; only the shared continuation's frontier grows.
        continuation = SharedContinuation(new, self.continuation.groups)
        self._partial = partial
        self._continuation = continuation
        self._resolve = ResolveGadget(continuation)
        self._maxmargin = MaxmarginGadget(continuation)
        self._game_id = continuation_fingerprint(continuation)
        active = new.forest.descendants(h for group in continuation.groups for h in group.histories)
        required = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                    for h, n in b.items() if h in active and n.role in ('us', 'opponent')}
        policy = {key: value for key, value in new.policy_map().items() if key in required}
        self._current_policy = _current_policy(continuation, policy)
        self._revision_ids += (self.game_id,)
        return continuation

    def step(self, resolve_enter, maxmargin_policy, *, current_policy=None, expected_game_id=None):
        receipt = super().step(resolve_enter, maxmargin_policy, current_policy=current_policy,
                               expected_game_id=expected_game_id)
        self._step_revision += (len(self.revision_ids)-1,)
        return receipt

    def valid_history(self):
        return (len(self.history) == len(self._step_revision)
            and all(step.transition.game_id == self.revision_ids[revision]
                    for step, revision in zip(self.history, self._step_revision))
            and all(a <= b for a, b in zip(self._step_revision, self._step_revision[1:]))
            and bool(self.history)
            and self.history[-1].transition.game_id == self.game_id)
