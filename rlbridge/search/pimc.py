"""PimcAgent — wraps a bidding agent with PIMC (Partial Info Monte Carlo) for card play.

For each card decision: sample ``n_worlds`` completions of unseen cards
(uniform v1, bidding-consistent v2), solve each by DDS, average expected
tricks per legal card, play the argmax.
"""

from __future__ import annotations

import time
import logging
from typing import Optional

import numpy as np

from rlbridge.engine.agents import Agent
from rlbridge.engine.dds import get_solver
from rlbridge.search.world_sampler import sample_worlds, world_to_pbn
from rlbridge.search.bidding_sampler import (
    bidding_consistent_sample_worlds,
    query_bidding_info,
)

logger = logging.getLogger(__name__)


class PimcAgent(Agent):
    """Bridge agent using ``bid_agent`` for bidding and PIMC+DDS for card play."""

    def __init__(
        self,
        bid_agent: Agent,
        n_worlds: int = 20,
        dds_solutions: int = 3,
        budget_seconds: float = 2.0,
        sampler: str = 'uniform',
        rng: Optional[np.random.RandomState] = None,
        ben_models=None,
        sample_helper=None,
        oversample: int = 5,
        prior_weight: float = 0.0,
        prior_temperature: float = 1.0,
    ):
        if sampler not in ('uniform', 'bidding_consistent'):
            raise ValueError(f"unknown sampler={sampler!r}")
        if sampler == 'bidding_consistent' and (ben_models is None or sample_helper is None):
            raise ValueError(
                "sampler='bidding_consistent' requires ben_models and sample_helper"
            )
        self.bid_agent = bid_agent
        self.n_worlds = n_worlds
        self.dds_solutions = dds_solutions
        self.budget_seconds = budget_seconds
        self.sampler = sampler
        self.rng = rng or np.random.RandomState()
        self.ben_models = ben_models
        self.sample_helper = sample_helper
        self.oversample = oversample
        self.prior_weight = float(prior_weight)
        self.prior_temperature = float(prior_temperature)
        if self.prior_weight != 0.0 and not hasattr(bid_agent, 'model'):
            raise ValueError(
                "prior_weight!=0 requires bid_agent to expose a torch model "
                "(e.g. NNAgent); got %r" % type(bid_agent).__name__
            )
        # Cache (player, auction_tuple) -> (c_hcp, c_shp). The Info-model
        # output is constant across card play within a single deal, so we
        # query it at most once per (player, auction).
        self._info_cache: dict = {}
        self._last_info = {'log_prob': 0.0, 'value': 0.0}
        self._last_scores = None  # most recent {card52: mean_tricks} for inspection

    def act(self, observation: dict, legal_actions: list) -> int:
        if observation['phase'] == 'bidding':
            return self.bid_agent.act(observation, legal_actions)
        return self._pimc_act(observation, legal_actions)

    def get_action_info(self) -> dict:
        return self._last_info

    def _card_log_probs(self, observation: dict, cards: list) -> dict:
        """Return {card52: log_pi(card)} from the wrapped NN agent's policy.

        Uses temperature ``self.prior_temperature`` (default 1.0 = trained
        distribution), independent of the action-sampling temperature on the
        bid_agent. Distribution is renormalised over legal cards.
        """
        import torch  # local to avoid mandatory torch dep at import time
        from rlbridge.model.encoder import encode_observation, collate_observations

        nn = self.bid_agent
        encoded = encode_observation(observation, nn.config)
        batch = collate_observations([encoded], nn.config)
        batch = {k: v.to(nn.device) for k, v in batch.items()}
        with torch.no_grad():
            _, card_logits, _ = nn.model.forward(batch)
        logits = card_logits[0] / self.prior_temperature
        log_pi = torch.log_softmax(logits, dim=-1).cpu().numpy()
        return {int(c): float(log_pi[c]) for c in cards}

    def _pimc_act(self, observation: dict, legal_actions: list) -> int:
        if not legal_actions:
            raise ValueError("PimcAgent._pimc_act called with no legal actions")
        if len(legal_actions) == 1:
            self._last_scores = {legal_actions[0]: None}
            return legal_actions[0]

        t0 = time.time()
        if self.sampler == 'bidding_consistent':
            key = (observation['player'], tuple(observation['auction']))
            cached = self._info_cache.get(key)
            if cached is None:
                cached = query_bidding_info(observation, self.ben_models, self.sample_helper)
                self._info_cache[key] = cached
            c_hcp, c_shp = cached
            worlds = bidding_consistent_sample_worlds(
                observation, self.n_worlds, self.rng,
                c_hcp=c_hcp, c_shp=c_shp, oversample=self.oversample,
            )
        else:
            worlds = sample_worlds(observation, self.n_worlds, self.rng)
        hands_pbn = [world_to_pbn(w) for w in worlds]

        strain_i = observation['strain_i']
        leader_i = observation['current_leader']
        current_trick = list(observation['current_trick'])

        solver = get_solver()
        results = solver.solve(strain_i, leader_i, current_trick, hands_pbn, self.dds_solutions)

        if not results:
            # DDS failed — fall back to first legal card; surface in logs.
            logger.warning("DDS returned no results; falling back to legal_actions[0]")
            self._last_scores = None
            return legal_actions[0]

        legal_set = set(legal_actions)
        scores = {}
        for card, tricks in results.items():
            if card in legal_set and tricks:
                scores[card] = float(np.mean(tricks))

        if not scores:
            logger.warning(
                "DDS returned no scored legal cards (returned cards=%s legal=%s); "
                "falling back to legal_actions[0]",
                list(results.keys()), legal_actions,
            )
            self._last_scores = None
            return legal_actions[0]

        if self.prior_weight != 0.0:
            log_pi = self._card_log_probs(observation, list(scores.keys()))
            combined = {
                c: scores[c] + self.prior_weight * log_pi.get(c, float('-inf'))
                for c in scores
            }
            best = max(combined, key=combined.get)
        else:
            best = max(scores, key=scores.get)
        self._last_scores = scores

        elapsed = time.time() - t0
        if elapsed > self.budget_seconds:
            logger.info(
                "PimcAgent decision exceeded budget: %.2fs > %.2fs (n_worlds=%d)",
                elapsed, self.budget_seconds, self.n_worlds,
            )

        return best
