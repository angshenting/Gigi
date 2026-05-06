"""BBA-style bidding rollout agent.

For each bid decision, instead of taking the NNAgent's raw softmax argmax:
1. Get top-K candidate bids from the NNAgent softmax.
2. If the top candidate's probability >= insta_threshold, return it directly.
3. Sample N random deals (our 13-card hand fixed, others uniform).
4. For each candidate bid: roll the auction to completion using BEN's
   bidder_model / opponent_model (the same path BEN's BotBid uses when
   use_bba_rollout=False).
5. Score each completed auction via DDS (double-dummy tricks → contract score).
6. Return the candidate with the highest mean expected score.

Card-play decisions are always delegated to the wrapped bid_agent (or the
outer PimcAgent if this is nested inside one).

Platform: Linux/WSL-safe. No BBA (EPBot64.dll) dependency.
"""

from __future__ import annotations

import os
import sys
import logging
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from rlbridge.engine.agents import Agent
from rlbridge.engine.ben_agent import hand52_to_hand32
from rlbridge.search.world_sampler import world_to_pbn
from rlbridge.engine.bidding_phase import action_to_bid

import deck52

logger = logging.getLogger(__name__)

# BEN imports — available after sys.path insert
from bidding import bidding
import scoring


def _cards52_to_bid_hand(cards52: frozenset, n_cards: int) -> np.ndarray:
    """Convert a set of card52 IDs to BEN's bidding hand vector of length n_cards.

    n_cards=32: suit*8 + min(7, rank), collapsing pips 7..12 into slot 7.
    n_cards=24: suit*6 + min(5, rank32%8), further collapsing pips T..2 into slot 5.
    """
    hand = np.zeros(n_cards, dtype=np.float32)
    for c52 in cards52:
        c32 = deck52.card52to32(c52)
        if n_cards == 32:
            hand[c32] += 1.0
        else:  # n_cards == 24
            hand[deck52.card32to24(c32)] += 1.0
    return hand


def _get_bid_number_for_player_to_bid(auction: list, seat: int) -> int:
    """How many bid-rounds seat has had (or will have next) given auction.

    Replicates BotBid.get_bid_number_for_player_to_bid but parameterised
    on an explicit target seat rather than self.seat.  The auction list
    should have length such that ``len(auction) % 4 == seat``.
    """
    hand_i = seat
    i = hand_i
    while i < len(auction) and auction[i] == 'PAD_START':
        i += 4
    if i >= len(auction):
        return 1
    return 1 + (len(auction) - i) // 4


def _compute_n_steps_vals(auction_so_far: list) -> list:
    """Compute n_steps_vals[0..3] for the four seats following auction_so_far.

    Mirrors the BotBid rollout preamble:
        n_steps_vals[(len(auction_so_far) % 4 + i) % 4] =
            get_bid_number_for_player_to_bid(auction_so_far + ['?'] * i)
    for i in 1..4.
    """
    n_steps_vals = [0, 0, 0, 0]
    L = len(auction_so_far)
    for i in range(1, 5):
        seat_i = (L % 4 + i) % 4
        dummy = list(auction_so_far) + ['?'] * i
        # hand_i = len(dummy) % 4 == seat_i after the extension
        n_steps_vals[seat_i] = _get_bid_number_for_player_to_bid(dummy, seat_i)
    return n_steps_vals


def _rollout_auction(
    auction_so_far: list,
    candidate_bid_str: str,
    hands_np: np.ndarray,
    ben_models,
    vuln: tuple,
) -> np.ndarray:
    """Roll an auction to completion using BEN's bidder/opponent NNs.

    Mirrors botbidder.py:bidding_rollout (use_bba_rollout=False branch).

    Args:
        auction_so_far: list of bid strings up to (not including) the
            candidate bid, in BEN format ('PAD_START', 'PASS', '1C', ...).
        candidate_bid_str: the candidate bid to evaluate (e.g. '1C').
        hands_np: (N, 4, n_cards_bidding) float32 hands for N worlds.
        ben_models: BEN Models object with bidder_model / opponent_model.
        vuln: (vuln_ns, vuln_ew) booleans.

    Returns:
        auction_np: (N, 64) int32 array of completed auctions (PAD_END-padded).
    """
    import binary

    n_samples = hands_np.shape[0]
    auction = list(auction_so_far) + [candidate_bid_str]
    auction_length = len(auction)

    auction_np = np.ones((n_samples, 64), dtype=np.int32) * bidding.BID2ID['PAD_END']
    for j, bid in enumerate(auction):
        auction_np[:, j] = bidding.BID2ID[bid]

    n_steps_vals = _compute_n_steps_vals(auction_so_far)

    bid_i = 0
    turn_i = auction_length % 4

    while not np.all(auction_np[:, auction_length - 1 + bid_i] == bidding.BID2ID['PAD_END']):
        X = binary.get_auction_binary_sampling(
            n_steps_vals[turn_i],
            auction_np,
            turn_i,
            hands_np[:, turn_i, :],
            vuln,
            ben_models,
            ben_models.n_cards_bidding,
        )

        if bid_i % 2 == 0:
            x_bid_np, _ = ben_models.opponent_model.pred_fun_seq(X)
        else:
            x_bid_np, _ = ben_models.bidder_model.pred_fun_seq(X)

        if ben_models.model_version < 3:
            x_bid_np = x_bid_np.reshape((n_samples, n_steps_vals[turn_i], -1))

        bid_np = x_bid_np[:, -1, :]  # (N, 40)
        assert bid_np.shape[1] == 40

        # Handle invalid bids and finished auctions
        for s in range(n_samples):
            sample_auction = bidding.get_auction_as_list(auction_np[s])
            if bidding.auction_over(sample_auction):
                bid_np[s][:] = 0
                bid_np[s][1] = 1  # force PAD_END
            else:
                bid = int(np.argmax(bid_np[s]))
                while bid > 2 and not bidding.can_bid(bidding.ID2BID[bid], sample_auction):
                    bid_np[s][bid] = 0
                    bid = int(np.argmax(bid_np[s]))

        assert auction_length - 1 + bid_i <= 60, (
            f'Auction too long: bid_i={bid_i} auction={auction}'
        )

        auction_np[:, auction_length + bid_i] = np.argmax(bid_np, axis=1)
        bid_i += 1
        n_steps_vals[turn_i] += 1
        turn_i = (turn_i + 1) % 4

    return auction_np


def _score_auctions_dds(
    auction_np: np.ndarray,
    worlds_52: list,
    seat: int,
    vuln: tuple,
    ddsolver,
) -> float:
    """Score N completed auctions via DDS. Returns mean expected score.

    Score is from our side's perspective: positive = good for us.

    Args:
        auction_np: (N, 64) completed auctions.
        worlds_52: list of N dicts {seat: frozenset(card52)} — the worlds.
        seat: our absolute seat (0-3).
        vuln: (vuln_ns, vuln_ew).
        ddsolver: DDSolver instance.

    Returns:
        mean EV over worlds (0.0 if no contract reached in any world).
    """
    ev_total = 0.0
    n_scored = 0

    for i, world in enumerate(worlds_52):
        sample_auction = [
            bidding.ID2BID[b]
            for b in auction_np[i]
            if b != bidding.BID2ID['PAD_END']
        ]
        contract = bidding.get_contract(sample_auction)
        if contract is None:
            # Passed out — treat as 0 score (arguably correct for IMP)
            n_scored += 1
            continue

        pbn = world_to_pbn(world)
        strain = 'NSHDC'.index(contract[1])
        declarer_abs = 'NESW'.index(contract[-1])
        leader_abs = (declarer_abs + 1) % 4

        try:
            dd_result = ddsolver.solve(strain, leader_abs, [], [pbn], 1)
            decl_tricks = 13 - dd_result['max'][0]
        except Exception as exc:
            logger.debug('DDS failed for world %d: %s', i, exc)
            continue

        is_vulnerable = vuln[0] if declarer_abs % 2 == 0 else vuln[1]
        raw_score = scoring.score(contract, is_vulnerable, decl_tricks)

        # Sign from our side: positive if we declare (same side as seat)
        if (seat % 2) == (declarer_abs % 2):
            ev_total += raw_score
        else:
            ev_total -= raw_score

        n_scored += 1

    return ev_total / n_scored if n_scored > 0 else 0.0


class BiddingRolloutAgent(Agent):
    """Wraps NNAgent with BEN-NN-based bidding rollouts + DDS scoring.

    Card-play decisions are delegated unchanged to bid_agent.

    Args:
        bid_agent: NNAgent (must expose .model, .config, .device attributes).
        ben_models: BEN Models object (needs bidder_model, opponent_model,
            n_cards_bidding, model_version).
        ddsolver: DDSolver instance (from rlbridge.engine.dds.get_solver()).
        n_worlds: number of random deal samples per rollout (default 20).
        n_candidates: top-K bids to evaluate (default 2).
        insta_threshold: skip rollout if top bid softmax >= this (default 0.9).
        rng: numpy RandomState for reproducibility.
    """

    def __init__(
        self,
        bid_agent: Agent,
        ben_models,
        ddsolver,
        n_worlds: int = 20,
        n_candidates: int = 2,
        insta_threshold: float = 0.9,
        rng: Optional[np.random.RandomState] = None,
    ):
        self.bid_agent = bid_agent
        self.ben_models = ben_models
        self.ddsolver = ddsolver
        self.n_worlds = n_worlds
        self.n_candidates = n_candidates
        self.insta_threshold = insta_threshold
        self.rng = rng or np.random.RandomState()
        # diagnostics
        self.n_rollouts = 0
        self.n_flipped = 0

    # ------------------------------------------------------------------
    # Agent interface
    # ------------------------------------------------------------------

    def act(self, observation: dict, legal_actions: list) -> int:
        if observation['phase'] != 'bidding':
            return self.bid_agent.act(observation, legal_actions)
        return self._rollout_bid(observation, legal_actions)

    def get_action_info(self) -> dict:
        return self.bid_agent.get_action_info()

    # ------------------------------------------------------------------
    # rollout bid logic
    # ------------------------------------------------------------------

    def _rollout_bid(self, observation: dict, legal_actions: list) -> int:
        candidates = self._get_candidates(observation, legal_actions)

        # Skip rollout if single candidate or confident enough
        if len(candidates) == 1 or candidates[0][1] >= self.insta_threshold:
            return candidates[0][0]

        worlds_52, hands_np = self._sample_worlds_bidding(observation)
        vuln = (observation['vuln_ns'], observation['vuln_ew'])
        seat = observation['player']
        auction_so_far = list(observation['auction'])

        self.n_rollouts += 1
        best_action = candidates[0][0]  # default: NN top choice
        best_ev = float('-inf')

        for action, nn_prob in candidates[:self.n_candidates]:
            bid_str = action_to_bid(action)
            try:
                auction_np = _rollout_auction(
                    auction_so_far, bid_str, hands_np, self.ben_models, vuln
                )
                ev = _score_auctions_dds(
                    auction_np, worlds_52, seat, vuln, self.ddsolver
                )
            except Exception as exc:
                import traceback
                logger.warning(
                    'Rollout failed for candidate %s (prob=%.3f): %s\n%s',
                    bid_str, nn_prob, exc, traceback.format_exc(),
                )
                continue  # skip; best_action stays at NN top

            logger.debug(
                'candidate %s (nn=%.3f) → EV=%.1f over %d worlds',
                bid_str, nn_prob, ev, self.n_worlds,
            )

            if ev > best_ev:
                best_ev = ev
                best_action = action

        if best_action != candidates[0][0]:
            self.n_flipped += 1

        return best_action

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _get_candidates(self, observation: dict, legal_actions: list) -> list:
        """Return [(action_id, softmax_prob), ...] sorted by prob descending."""
        import torch
        from rlbridge.model.encoder import encode_observation, collate_observations

        nn = self.bid_agent
        encoded = encode_observation(observation, nn.config)
        batch = collate_observations([encoded], nn.config)
        batch = {k: v.to(nn.device) for k, v in batch.items()}

        with torch.no_grad():
            bid_logits, _, _ = nn.model.forward(batch)

        logits = bid_logits[0]  # (38,)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

        candidates = sorted(
            [(a, float(probs[a])) for a in legal_actions],
            key=lambda x: -x[1],
        )
        return candidates

    def _sample_worlds_bidding(self, observation: dict):
        """Sample N random complete deals with our 13-card hand fixed.

        Returns:
            worlds_52: list of N dicts {seat: frozenset(card52)}
            hands_np: (N, 4, n_cards_bidding) float32 in BEN's bidding hand format
        """
        n_cards = self.ben_models.n_cards_bidding  # 24 or 32 depending on config
        me = observation['player']
        my_hand52 = observation['hand']  # (52,) float32 binary
        my_cards = frozenset(int(i) for i in np.flatnonzero(my_hand52 > 0.5))

        remaining = np.array(sorted(set(range(52)) - my_cards), dtype=np.int64)
        other_seats = [(me + 1) % 4, (me + 2) % 4, (me + 3) % 4]

        my_hand_bid = _cards52_to_bid_hand(my_cards, n_cards)

        hands_np = np.zeros((self.n_worlds, 4, n_cards), dtype=np.float32)
        hands_np[:, me] = my_hand_bid

        worlds_52 = []
        for i in range(self.n_worlds):
            perm = self.rng.permutation(remaining)
            world = {me: my_cards}
            for k, seat in enumerate(other_seats):
                cards = frozenset(int(c) for c in perm[k * 13:(k + 1) * 13])
                world[seat] = cards
                hands_np[i, seat] = _cards52_to_bid_hand(cards, n_cards)
            worlds_52.append(world)

        return worlds_52, hands_np
