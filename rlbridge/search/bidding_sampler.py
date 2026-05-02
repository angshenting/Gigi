"""Bidding-consistent world sampler — Move 1 v2.

Replaces uniform rejection sampling with importance sampling guided by BEN's
Info model: for each card-play decision, query ``binfo_model`` to get the
predicted HCP and suit-length distribution per hidden hand given the auction,
then oversample uniform worlds and keep the ones whose hidden-hand HCP/shape
match the prediction best.

Cheap end-game variant: per (player, auction) we cache the Info-model output
once — it doesn't change during card play — so the per-decision overhead is
just the scoring of candidate worlds.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

import numpy as np

from rlbridge.search.world_sampler import reconstruct_state, sample_worlds

logger = logging.getLogger(__name__)

# Add BEN src for binary/sample imports (idempotent).
_SRC = os.path.join(os.path.dirname(__file__), '..', '..', 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


# ---------------------------------------------------------------------------
# HCP table for 52-card encoding (suit*13 + rank, rank 0=A..12=2)
# ---------------------------------------------------------------------------
_HCP = np.zeros(52, dtype=np.int8)
for suit in range(4):
    _HCP[suit * 13 + 0] = 4   # Ace
    _HCP[suit * 13 + 1] = 3   # King
    _HCP[suit * 13 + 2] = 2   # Queen
    _HCP[suit * 13 + 3] = 1   # Jack


def _hand_hcp(card_set) -> int:
    return int(sum(_HCP[c] for c in card_set))


def _hand_shape(card_set) -> tuple:
    """Return suit lengths (S, H, D, C) for a set of card52 ids."""
    counts = [0, 0, 0, 0]
    for c in card_set:
        counts[c // 13] += 1
    return tuple(counts)


# ---------------------------------------------------------------------------
# Info-model query — caches (player, auction_tuple) → (c_hcp, c_shp)
# ---------------------------------------------------------------------------

_RANKS52 = 'AKQJT98765432'


def _reconstruct_original_hand_str(obs: dict) -> str:
    """Rebuild obs['player']'s 13-card hand at auction time, as a PBN string."""
    hand = obs['hand'].copy()
    me = obs['player']
    for trick, leader in zip(obs['tricks'], obs['trick_leaders']):
        for k, c in enumerate(trick):
            if (leader + k) % 4 == me:
                hand[int(c)] = 1.0
    leader = obs.get('current_leader')
    if leader is not None:
        for k, c in enumerate(obs['current_trick']):
            if (leader + k) % 4 == me:
                hand[int(c)] = 1.0
    suits = ['', '', '', '']
    for i, x in enumerate(hand):
        if x > 0.5:
            suits[i // 13] += _RANKS52[i % 13]
    return '.'.join(suits)


def query_bidding_info(obs: dict, ben_models, sample_helper) -> tuple:
    """Call BEN's Info model to get (c_hcp, c_shp) for the 3 non-self seats.

    Returns:
        c_hcp: np.ndarray (3,) — predicted HCP for [LHO, partner, RHO]
        c_shp: np.ndarray (12,) — predicted suit lengths (S,H,D,C) for the
               same three seats, concatenated.
    """
    from binary import calculate_step_bidding_info, parse_hand_f

    me = obs['player']
    auction_list = [b for b in obs['auction'] if b != 'PAD_START']
    n_steps = max(calculate_step_bidding_info(auction_list), 1)

    hand_str = _reconstruct_original_hand_str(obs)
    hand_b = parse_hand_f(ben_models.n_cards_bidding)(hand_str)
    vuln = [obs['vuln_ns'], obs['vuln_ew']]

    c_hcp, c_shp = sample_helper.get_bidding_info(
        n_steps, auction_list, me, hand_b, vuln, ben_models
    )
    # get_bidding_info returns (1, 3) and (1, 12); squeeze the leading dim.
    return c_hcp[0], c_shp[0]


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

def bidding_consistent_sample_worlds(
    obs: dict,
    n_worlds: int,
    rng: np.random.RandomState,
    *,
    c_hcp: np.ndarray,
    c_shp: np.ndarray,
    oversample: int = 5,
    hcp_weight: float = 1.0,
    shp_weight: float = 0.5,
) -> list:
    """Oversample uniform worlds, keep the n_worlds closest to (c_hcp, c_shp).

    Distance is a weighted L1 over per-hand HCP and per-hand suit-length
    deviations from the predicted values, computed only over hidden seats.

    Args:
        obs: card-play observation dict.
        n_worlds: number of worlds to return (top by score).
        rng: RNG used for the underlying uniform draws.
        c_hcp: (3,) predicted HCP for [LHO, partner, RHO] of obs['player'].
        c_shp: (12,) predicted suit lengths for the same three seats.
        oversample: draw ``n_worlds * oversample`` candidates before scoring.
        hcp_weight, shp_weight: relative weights for HCP vs shape distance.

    Returns:
        list of world dicts (same shape as ``world_sampler.sample_worlds``),
        length n_worlds.
    """
    me = obs['player']
    info = reconstruct_state(obs)

    candidates = sample_worlds(obs, n_worlds * oversample, rng)

    # For each hidden seat, identify which slot in c_hcp/c_shp it corresponds
    # to. From obs['player']'s perspective:
    #   LHO = (me + 1) % 4 -> slot 0
    #   Partner = (me + 2) % 4 -> slot 1
    #   RHO = (me + 3) % 4 -> slot 2
    seat_to_slot = {
        (me + 1) % 4: 0,
        (me + 2) % 4: 1,
        (me + 3) % 4: 2,
    }
    hidden_seats = info['hidden_seats']
    # Slots we will score (skip the dummy slot when dummy is visible).
    scored_slots = [(seat, seat_to_slot[seat]) for seat in hidden_seats]
    # c_hcp / c_shp predict the auction-time (full 13-card) hand. world[seat]
    # is the *remaining* cards after some have been played, so we augment with
    # each seat's already-played cards before scoring against the prediction.
    played = info['played']

    distances = np.zeros(len(candidates), dtype=np.float32)
    for i, world in enumerate(candidates):
        d = 0.0
        for seat, slot in scored_slots:
            cards = set(world[seat]) | played[seat]
            actual_hcp = _hand_hcp(cards)
            d += hcp_weight * abs(actual_hcp - float(c_hcp[slot]))
            actual_shp = _hand_shape(cards)
            for k in range(4):
                d += shp_weight * abs(actual_shp[k] - float(c_shp[slot * 4 + k]))
        distances[i] = d

    keep_idx = np.argsort(distances)[:n_worlds]
    return [candidates[int(i)] for i in keep_idx]
