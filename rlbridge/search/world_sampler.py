"""Uniform world sampling for PIMC.

Given a card-play observation, reconstructs which cards each hidden seat must
hold (based on hand size after subtracting their played cards), then samples
``n_worlds`` uniform assignments of unseen cards to those seats.

v1: no constraints from observed play (no suit-length inference from ruffs etc.).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


_RANKS = 'AKQJT98765432'  # rank index 0..12 == A..2


def _binary_to_set(arr: np.ndarray) -> set:
    """Convert (52,) 0/1 array to set of card52 IDs."""
    return {int(i) for i in np.flatnonzero(arr > 0.5)}


def _played_per_seat(obs: dict) -> list:
    """Return [set(card52), ...] of cards each seat (0-3) has played so far."""
    played = [set(), set(), set(), set()]
    for trick, leader in zip(obs['tricks'], obs['trick_leaders']):
        for k, card in enumerate(trick):
            played[(leader + k) % 4].add(int(card))
    leader = obs['current_leader']
    if leader is not None:
        for k, card in enumerate(obs['current_trick']):
            played[(leader + k) % 4].add(int(card))
    return played


def reconstruct_state(obs: dict):
    """Derive bookkeeping from a card-play observation.

    Returns:
        dict with keys:
          ``me`` (int seat), ``declarer`` (int seat), ``dummy_seat`` (int),
          ``dummy_visible`` (bool),
          ``my_remaining`` (frozenset), ``dummy_remaining`` (frozenset, empty if not visible),
          ``played`` (list[set]) — cards each seat has played,
          ``hidden_seats`` (list[int]) — seats whose hands must be sampled,
          ``hidden_sizes`` (list[int]) — required remaining-hand size per hidden seat,
          ``unseen`` (frozenset) — cards not visible to us.
    """
    me = obs['player']
    declarer = obs['declarer']
    dummy_seat = (declarer + 2) % 4
    dummy_visible = bool(obs['dummy_visible'])

    my_remaining = frozenset(_binary_to_set(obs['hand']))
    dummy_remaining = frozenset(_binary_to_set(obs['dummy'])) if dummy_visible else frozenset()

    played = _played_per_seat(obs)

    hidden_seats = [s for s in range(4) if s != me and not (dummy_visible and s == dummy_seat)]
    hidden_sizes = [13 - len(played[s]) for s in hidden_seats]

    seen = set(my_remaining) | set(dummy_remaining)
    for s in range(4):
        seen |= played[s]
    unseen = frozenset(set(range(52)) - seen)

    # Sanity: total unseen must equal sum of hidden_sizes
    if sum(hidden_sizes) != len(unseen):
        raise ValueError(
            f"world reconstruction inconsistent: {sum(hidden_sizes)} unseen needed "
            f"but {len(unseen)} unseen cards (me={me}, dummy_visible={dummy_visible}, "
            f"played sizes={[len(p) for p in played]})"
        )

    return {
        'me': me,
        'declarer': declarer,
        'dummy_seat': dummy_seat,
        'dummy_visible': dummy_visible,
        'my_remaining': my_remaining,
        'dummy_remaining': dummy_remaining,
        'played': played,
        'hidden_seats': hidden_seats,
        'hidden_sizes': hidden_sizes,
        'unseen': unseen,
    }


def sample_worlds(
    obs: dict,
    n_worlds: int,
    rng: Optional[np.random.RandomState] = None,
) -> list:
    """Sample ``n_worlds`` uniform assignments of unseen cards to hidden seats.

    Returns:
        list of dicts ``{seat: frozenset(card52), ...}`` covering all 4 seats.
        Visible seats (me, dummy if applicable) hold their actual remaining cards;
        hidden seats are sampled.
    """
    if rng is None:
        rng = np.random.RandomState()

    info = reconstruct_state(obs)
    unseen_arr = np.array(sorted(info['unseen']), dtype=np.int64)

    worlds = []
    for _ in range(n_worlds):
        perm = rng.permutation(unseen_arr)
        world = {info['me']: info['my_remaining']}
        if info['dummy_visible']:
            world[info['dummy_seat']] = info['dummy_remaining']
        offset = 0
        for seat, size in zip(info['hidden_seats'], info['hidden_sizes']):
            world[seat] = frozenset(int(c) for c in perm[offset:offset + size])
            offset += size
        worlds.append(world)
    return worlds


def world_to_pbn(world: dict) -> str:
    """Convert a world (seat -> frozenset[card52]) to BEN/DDS PBN string.

    Format: ``'N:S.H.D.C S.H.D.C S.H.D.C S.H.D.C'`` for seats N, E, S, W
    (DDS reads the leading 'N:' as "first hand listed is North").
    """
    hand_strs = []
    for seat in range(4):
        suits = ['', '', '', '']
        cards = sorted(world[seat])
        for card in cards:
            suit_i = card // 13
            rank_i = card % 13
            suits[suit_i] += _RANKS[rank_i]
        hand_strs.append('.'.join(suits))
    return 'N:' + ' '.join(hand_strs)
