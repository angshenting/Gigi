"""Checkpoint state-dict migration across architectural revisions.

Apply once at load time so old checkpoints continue to work with the current
``BridgeModel``. Always called via ``model.load_state_dict(..., strict=False)``
because removed keys (e.g. ``policy.card_cond.*`` after Move 2) are dropped
without a destination.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def migrate_state_dict(state_dict: dict) -> dict:
    """In-place migrate a checkpoint state_dict to the current model layout.

    Returns the same dict for chaining.
    """
    # ---- Run-18 era: card_hidden was an experimental block; just drop it.
    if 'policy.card_hidden.weight' in state_dict:
        logger.info("Migration: dropping policy.card_hidden.{weight,bias}")
        state_dict.pop('policy.card_hidden.weight', None)
        state_dict.pop('policy.card_hidden.bias', None)

    # ---- Pre-run-12 era: card_head → card_out (rename only; same shape).
    if ('policy.card_head.weight' in state_dict
            and 'policy.card_out.weight' not in state_dict):
        logger.info("Migration: card_head → card_out")
        state_dict['policy.card_out.weight'] = state_dict.pop('policy.card_head.weight')
        state_dict['policy.card_out.bias'] = state_dict.pop('policy.card_head.bias')

    # ---- Move 2: card_out → 8 gated card_heads. Broadcast the single head
    # to all 8 so initial behavior matches the pre-Move-2 model exactly.
    if ('policy.card_out.weight' in state_dict
            and 'policy.card_heads.0.weight' not in state_dict):
        w = state_dict.pop('policy.card_out.weight')
        b = state_dict.pop('policy.card_out.bias')
        n_heads = 8
        logger.info(f"Migration: broadcasting card_out to {n_heads} card_heads")
        for i in range(n_heads):
            state_dict[f'policy.card_heads.{i}.weight'] = w.clone()
            state_dict[f'policy.card_heads.{i}.bias'] = b.clone()

    # ---- Move 2: drop role_strain conditioning path (card_cond removed).
    if 'policy.card_cond.weight' in state_dict:
        logger.info("Migration: dropping policy.card_cond.{weight,bias}")
        state_dict.pop('policy.card_cond.weight', None)
        state_dict.pop('policy.card_cond.bias', None)

    return state_dict
