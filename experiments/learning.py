"""Shared optimization and checkpoint mechanics; objectives stay in their recipes."""

from pathlib import Path
import torch

_DEFAULT = object()


def update_parameters(
    loss,
    optimizer,
    parameters=None,
    max_norm=1.0,
    *,
    set_to_none=_DEFAULT,
    **clip_options,
):
    """Apply an already-computed objective with the recipe's exact update settings.

    An omitted set_to_none preserves optimizer.zero_grad()'s own default.
    max_norm=None preserves recipes that intentionally do not clip gradients.
    Parameter subsets and clip options such as error_if_nonfinite stay explicit.
    """
    if set_to_none is _DEFAULT:
        optimizer.zero_grad()
    else:
        optimizer.zero_grad(set_to_none=set_to_none)
    loss.backward()
    norm = None
    if max_norm is not None:
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm, **clip_options)
    optimizer.step()
    return norm


def atomic_checkpoint(path, state, *, suffix=".tmp"):
    """Preserve the checkpoint payload and temporary filename before replacement."""
    path = Path(path)
    temporary = path.with_suffix(suffix)
    torch.save(state, temporary)
    temporary.replace(path)
