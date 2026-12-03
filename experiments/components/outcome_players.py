"""Frozen continuation opponents used by Misty outcome collection."""

import torch


from rl.policy import load_policy


from experiments.components import continuation_labels as rollout
from experiments.components.misty_config import PSRO_PANEL as PANEL


from experiments.train.misty_action_student import ACTOR


PSRO = PANEL / "snapshots/psro3900.pt"


def initialize():
    torch.set_num_threads(1)
    for path in (ACTOR, PSRO):
        model, meta = load_policy(path)
        rollout.MODELS.append(
            (
                model.eval().requires_grad_(False),
                float(meta.get("inference_temperature", 0.9)),
            )
        )
