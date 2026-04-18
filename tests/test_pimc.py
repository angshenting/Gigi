"""Tests for PimcAgent and the world sampler."""

from __future__ import annotations

import numpy as np
import pytest

from rlbridge.engine.agents import RandomAgent
from rlbridge.engine.dds import get_solver
from rlbridge.search.pimc import PimcAgent
from rlbridge.search.world_sampler import (
    reconstruct_state,
    sample_worlds,
    world_to_pbn,
)


# ---------------------------------------------------------------------------
# Card-encoding helpers (card52 = suit*13 + rank, suit order S,H,D,C, rank
# order A,K,Q,J,T,9,...,2)
# ---------------------------------------------------------------------------

_SUITS = 'SHDC'
_RANKS = 'AKQJT98765432'
_SUIT_IDX = {s: i for i, s in enumerate(_SUITS)}
_RANK_IDX = {r: i for i, r in enumerate(_RANKS)}


def card(name: str) -> int:
    """Parse 'SA' -> spade ace card52 = 0; 'C2' -> 51."""
    return _SUIT_IDX[name[0]] * 13 + _RANK_IDX[name[1]]


def cards(names) -> list:
    return [card(n) for n in names]


def hand_to_binary(card_list) -> np.ndarray:
    arr = np.zeros(52, dtype=np.float32)
    for c in card_list:
        arr[c] = 1.0
    return arr


# ---------------------------------------------------------------------------
# Constructed-observation helper — bypasses Game so we can probe specific states
# ---------------------------------------------------------------------------

def make_play_obs(
    *,
    me_seat: int,
    declarer: int,
    strain_i: int,
    my_remaining,
    dummy_remaining,
    leader_seat: int,
    current_trick=(),
    completed_tricks=(),
    completed_leaders=(),
    vuln_ns=False,
    vuln_ew=False,
):
    """Construct a card-play observation dict matching GameState.observation()."""
    return {
        'phase': 'play',
        'hand': hand_to_binary(my_remaining),
        'dummy': hand_to_binary(dummy_remaining),
        'dummy_visible': True,
        'auction': (),
        'tricks': tuple(tuple(t) for t in completed_tricks),
        'trick_leaders': tuple(completed_leaders),
        'current_trick': tuple(current_trick),
        'current_leader': leader_seat,
        'contract': None,
        'vuln_ns': vuln_ns,
        'vuln_ew': vuln_ew,
        'player': me_seat,
        'dealer': 0,
        'legal_actions': [],  # PimcAgent uses the explicit legal_actions arg
        'declarer': declarer,
        'strain_i': strain_i,
    }


# ---------------------------------------------------------------------------
# world_sampler tests
# ---------------------------------------------------------------------------

def test_world_sampler_assigns_correct_sizes_opening_lead():
    """Pre-opening-lead: dummy hidden. Three hidden seats, each gets 13."""
    me_hand = list(range(13))  # arbitrary 13 cards
    obs = {
        'phase': 'play',
        'hand': hand_to_binary(me_hand),
        'dummy': np.zeros(52, dtype=np.float32),
        'dummy_visible': False,
        'tricks': (),
        'trick_leaders': (),
        'current_trick': (),
        'current_leader': 1,
        'player': 3,                 # West on lead vs North declarer
        'declarer': 0,
        'strain_i': 0,
    }
    rng = np.random.RandomState(0)
    worlds = sample_worlds(obs, n_worlds=5, rng=rng)
    assert len(worlds) == 5
    for w in worlds:
        assert sum(len(w[s]) for s in range(4)) == 52
        assert all(len(w[s]) == 13 for s in range(4))
        assert w[3] == frozenset(me_hand)


def test_world_sampler_respects_played_cards():
    """After one completed trick, every seat has 12 remaining; sampler must reflect that."""
    me = 0       # North
    declarer = 0
    dummy = 2    # South

    # One completed trick; E led; cards in play order are E,S,W,N.
    t0 = cards(['H5', 'H6', 'H7', 'H8'])
    completed_leaders = (1,)

    # Each seat played one card from t0:
    #   E -> H5, S(dummy) -> H6, W -> H7, N(me) -> H8
    # me_remaining and dummy_remaining therefore have 12 cards each (H8 / H6 removed).
    me_remaining = cards(['SA', 'SK', 'S2', 'HA', 'HK', 'H2', 'DA', 'DK', 'D2', 'CA', 'CK', 'C2'])
    dummy_remaining = cards(['SQ', 'SJ', 'S3', 'HQ', 'HJ', 'H3', 'DQ', 'DJ', 'D3', 'CJ', 'CT', 'C3'])

    obs = make_play_obs(
        me_seat=me,
        declarer=declarer,
        strain_i=0,  # NT (BEN convention)
        my_remaining=me_remaining,
        dummy_remaining=dummy_remaining,
        leader_seat=0,  # N won the trick (H8 high in NT) and leads next, but
                         # current_trick is empty for this sizing test.
        completed_tricks=(t0,),
        completed_leaders=completed_leaders,
    )

    info = reconstruct_state(obs)
    assert info['hidden_seats'] == [1, 3]
    # E and W each played one card
    assert info['hidden_sizes'] == [12, 12]
    # 52 - 12(me) - 12(dummy) - 4(trick) = 24 unseen cards
    assert len(info['unseen']) == 24

    rng = np.random.RandomState(7)
    worlds = sample_worlds(obs, n_worlds=4, rng=rng)
    for w in worlds:
        assert len(w[me]) == 12
        assert len(w[dummy]) == 12
        assert len(w[1]) == 12
        assert len(w[3]) == 12
        all_cards = set()
        for s in range(4):
            all_cards |= set(w[s])
        # 4 hands × 12 = 48 distinct cards remaining
        assert len(all_cards) == 48


def test_world_to_pbn_round_trip():
    world = {
        0: frozenset(cards(['SA', 'SK', 'SQ', 'HA', 'HK', 'HQ', 'DA', 'DK', 'DQ', 'CA', 'CK', 'CQ', 'CJ'])),
        1: frozenset(cards(['SJ', 'ST', 'S9', 'HJ', 'HT', 'H9', 'DJ', 'DT', 'D9', 'CT', 'C9', 'C8', 'C7'])),
        2: frozenset(cards(['S8', 'S7', 'S6', 'H8', 'H7', 'H6', 'D8', 'D7', 'D6', 'C6', 'C5', 'C4', 'C3'])),
        3: frozenset(cards(['S5', 'S4', 'S3', 'S2', 'H5', 'H4', 'H3', 'H2', 'D5', 'D4', 'D3', 'D2', 'C2'])),
    }
    pbn = world_to_pbn(world)
    assert pbn.startswith('N:')
    parts = pbn[2:].split(' ')
    assert len(parts) == 4
    # North has top three of each suit + CJ
    assert parts[0] == 'AKQ.AKQ.AKQ.AKQJ'


# ---------------------------------------------------------------------------
# PimcAgent tests
# ---------------------------------------------------------------------------

def _trivial_bid_agent():
    return RandomAgent(np.random.RandomState(0))


def test_single_legal_card_short_circuits_dds():
    """One legal card => return it immediately, no DDS call needed."""
    me = 0
    obs = make_play_obs(
        me_seat=me,
        declarer=me,
        strain_i=0,
        my_remaining=[card('SA')],
        dummy_remaining=[card('SK')],
        leader_seat=me,
        current_trick=(),
    )
    # Note: real obs would have many remaining cards. But because legal_actions
    # has length 1, PimcAgent returns immediately without sampling.
    agent = PimcAgent(bid_agent=_trivial_bid_agent(), n_worlds=20,
                      rng=np.random.RandomState(0))
    chosen = agent.act(obs, [card('SA')])
    assert chosen == card('SA')


def test_pimc_cashes_winner_in_two_card_endgame():
    """Two-card endgame in NT: leading the ace cashes a trick; the deuce loses.

    All 4 seats have 2 cards left. Strain = NT. Me (N) on lead.
      N (me):  SA, S2
      S (dummy): D3, D4
      E + W (hidden): hold {SK, SQ, S3, ...} between them — but the spade SA
                       is the master after these two are visible-only. Actually
                       we keep things simple: every other suit honor is held
                       elsewhere so the only winner I can cash is SA.

    Concretely: deck — visible cards (4) and the 4 unseen cards split 2/2.
    PIMC must choose SA over S2: leading SA wins the trick (no higher spade
    can beat it because we constructed the unseen set to contain none).
    """
    me = 0           # North on lead
    declarer = 0
    dummy = 2        # South

    me_remaining = cards(['SA', 'S2'])
    dummy_remaining = cards(['D3', 'D4'])

    # Cards "played" by each seat so far = 11 (so each has 2 left). For the
    # sampler to be consistent we say the completed_tricks contain exactly the
    # other 44 cards. We don't care about *which* tricks, only that the set
    # accounts for everyone's missing cards.
    visible_cards = set(me_remaining) | set(dummy_remaining)
    # We need 2 unseen spades to give E+W something to play in spades. They must
    # be lower than SA — so let the unseen spades be S3 and S4.
    unseen_target = {card('S3'), card('S4'), card('D5'), card('D6')}
    # Played-and-discarded set = everything else
    discarded = set(range(52)) - visible_cards - unseen_target

    # Distribute the 44 discarded cards across 4 fake completed tricks of 11
    # cards each — wait, tricks are size 4. We need 44 / 4 = 11 tricks.
    discarded_list = sorted(discarded)
    completed_tricks = tuple(
        tuple(discarded_list[4 * i:4 * (i + 1)])
        for i in range(11)
    )
    # Leader of each trick: rotate so each seat leads ~equally; but the only
    # constraint that matters for sizing is that each seat plays one card per
    # trick. With trick size 4 and 11 tricks, each seat plays exactly 11 cards
    # iff every trick has all 4 seats represented (which is automatic given the
    # game's structure). Pick alternating leaders:
    completed_leaders = tuple((i % 4) for i in range(11))

    obs = make_play_obs(
        me_seat=me,
        declarer=declarer,
        strain_i=0,        # NT
        my_remaining=me_remaining,
        dummy_remaining=dummy_remaining,
        leader_seat=me,
        current_trick=(),
        completed_tricks=completed_tricks,
        completed_leaders=completed_leaders,
    )

    info = reconstruct_state(obs)
    # Confirm we set up the hidden seats correctly.
    assert info['hidden_sizes'] == [2, 2]
    assert info['unseen'] == frozenset(unseen_target)

    legal = me_remaining
    agent = PimcAgent(bid_agent=_trivial_bid_agent(), n_worlds=4,
                      rng=np.random.RandomState(0))
    chosen = agent.act(obs, legal)

    assert chosen == card('SA'), (
        f"expected SA, got card52={chosen}; scores={agent._last_scores}"
    )


def test_pimc_n_worlds_1_matches_direct_dds():
    """With n_worlds=1, PIMC should pick argmax of solver.solve on the sampled world."""
    me = 0       # N to lead
    declarer = 0
    dummy = 2    # South
    # Use the same big hand from previous test, swapped to N as declarer
    north = cards(['SA', 'SK', 'S5', 'S4', 'S3', 'S2', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7', 'H8'])
    south = cards(['SQ', 'SJ', 'ST', 'S9', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'CT'])
    obs = make_play_obs(
        me_seat=me,
        declarer=declarer,
        strain_i=1,  # spades
        my_remaining=north,
        dummy_remaining=south,
        leader_seat=me,
    )
    legal = north
    seed = 4242

    # Sample one world ourselves with the same RNG sequence PimcAgent will use,
    # then call DDS directly and find argmax over legal cards.
    rng_a = np.random.RandomState(seed)
    [world] = sample_worlds(obs, n_worlds=1, rng=rng_a)
    pbn = world_to_pbn(world)
    direct = get_solver().solve(obs['strain_i'], obs['current_leader'],
                                list(obs['current_trick']), [pbn], 3)
    legal_set = set(legal)
    direct_scores = {c: float(np.mean(v)) for c, v in direct.items() if c in legal_set and v}
    direct_best = max(direct_scores, key=direct_scores.get)

    # Now call PimcAgent with a fresh RNG seeded the same way
    rng_b = np.random.RandomState(seed)
    agent = PimcAgent(bid_agent=_trivial_bid_agent(), n_worlds=1, rng=rng_b)
    chosen = agent.act(obs, legal)

    assert chosen == direct_best, (
        f"PIMC chose {chosen} but direct DDS argmax was {direct_best}; "
        f"direct={direct_scores}, pimc={agent._last_scores}"
    )


def test_pimc_delegates_bidding_to_bid_agent():
    """PimcAgent.act in 'bidding' phase must delegate to bid_agent."""
    class _FixedBid:
        def __init__(self, action):
            self.action = action
            self.calls = 0
        def act(self, obs, legal):
            self.calls += 1
            return self.action
        def get_action_info(self):
            return {'log_prob': 0.0, 'value': 0.0}

    bidder = _FixedBid(action=0)  # PASS
    agent = PimcAgent(bid_agent=bidder, n_worlds=1, rng=np.random.RandomState(0))
    obs = {'phase': 'bidding'}
    out = agent.act(obs, [0, 1, 2])
    assert out == 0
    assert bidder.calls == 1
