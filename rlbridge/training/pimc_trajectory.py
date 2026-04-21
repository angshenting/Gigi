"""PIMC trajectory generation — Move 3.

Plays deals with PimcAgent at all 4 seats and records, at every card-play
decision with 2+ legal cards, the softmaxed expected-tricks vector as a
training target. The NN learns to match this distribution (KL loss) in
addition to the existing BEN distillation signal.

Output format:
    list[dict] — each dict is one decision, with keys:
        'obs'           → the observation dict (same shape as BEN distill)
        'pimc_target'   → np.ndarray (52,) float32, softmax over legal cards
                          (zero on illegal positions; sums to 1)
        'legal_mask'    → np.ndarray (52,) bool, True where legal
        'dds_scores'    → np.ndarray (52,) float32, raw mean expected tricks
                          per legal card (zero elsewhere). Kept for analysis.

Forced moves (single legal card) are NOT recorded — they give no training
signal on top of the legal-mask.
"""

from __future__ import annotations

import logging
import pickle
import time
from typing import Optional

import numpy as np

from rlbridge.engine.agents import Agent
from rlbridge.engine.deal import Deal
from rlbridge.engine.game import Game
from rlbridge.engine.game_state import GameState
from rlbridge.search.pimc import PimcAgent

logger = logging.getLogger(__name__)


def _softmax_over_legal(scores: dict, temperature: float = 1.0) -> tuple:
    """Build (target_52, mask_52, raw_52) from a {card52: mean_tricks} dict.

    ``target`` is softmax over legal positions (illegals are 0). ``mask`` is
    True at legal positions. ``raw`` holds the raw score on legal positions,
    0 elsewhere (for later analysis / re-softmaxing at a different temp).
    """
    target = np.zeros(52, dtype=np.float32)
    mask = np.zeros(52, dtype=bool)
    raw = np.zeros(52, dtype=np.float32)
    cards = list(scores.keys())
    if not cards:
        return target, mask, raw
    tricks = np.array([scores[c] for c in cards], dtype=np.float64)
    # numerically stable softmax at the requested temperature
    logits = tricks / max(temperature, 1e-6)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    for c, p, t in zip(cards, probs, tricks):
        target[c] = p
        mask[c] = True
        raw[c] = t
    return target, mask, raw


class _RecordingPimcAgent(PimcAgent):
    """PimcAgent that captures (obs, scores) after each non-forced card decision.

    Recorded entries are appended to the shared ``records`` list passed to the
    constructor. Bidding and forced moves are not recorded.
    """

    def __init__(self, *args, records: list, temperature: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self._records = records
        self._record_temperature = temperature

    def act(self, observation: dict, legal_actions: list) -> int:
        action = super().act(observation, legal_actions)
        # Only card-play decisions with 2+ legal cards and a real scores dict.
        if (observation.get('phase') == 'play'
                and len(legal_actions) > 1
                and isinstance(self._last_scores, dict)
                and all(v is not None for v in self._last_scores.values())):
            target, mask, raw = _softmax_over_legal(
                self._last_scores, temperature=self._record_temperature
            )
            self._records.append({
                'obs': observation,
                'pimc_target': target,
                'legal_mask': mask,
                'dds_scores': raw,
            })
        return action


def generate_pimc_trajectories(
    bid_agent_factory,
    n_deals: int,
    n_worlds: int = 20,
    softmax_temperature: float = 1.0,
    seed: int = 42,
    opponent_bid_agent_factory=None,
    opponent_use_pimc: bool = True,
    progress_every: int = 10,
) -> list:
    """Play ``n_deals`` self-play-style games with PimcAgent and collect records.

    Args:
        bid_agent_factory: callable() -> Agent for our (NS) seats' bidding.
        n_deals: number of deals to play.
        n_worlds: PIMC world samples per card decision.
        softmax_temperature: temperature for the softmax over expected tricks.
        seed: RNG seed for deal generation (deterministic).
        opponent_bid_agent_factory: callable() -> Agent for EW seats' bidding.
            Defaults to ``bid_agent_factory`` (same as NS).
        opponent_use_pimc: if True, EW also uses PimcAgent for card play; else
            NNAgent only (cheaper but unrealistic).

    Returns:
        list of record dicts (format documented in the module docstring).
    """
    if opponent_bid_agent_factory is None:
        opponent_bid_agent_factory = bid_agent_factory

    records: list = []
    rng_deal = np.random.RandomState(seed)
    t_start = time.time()
    n_deals_done = 0
    n_deals_failed = 0

    for i in range(n_deals):
        deal = Deal.random(rng_deal)

        # Use per-seat RNG streams seeded deterministically from the deal index.
        def make_us(salt):
            return _RecordingPimcAgent(
                bid_agent=bid_agent_factory(),
                n_worlds=n_worlds,
                rng=np.random.RandomState(seed + 1000 * (salt + 1) + i),
                records=records,
                temperature=softmax_temperature,
            )

        def make_them(salt):
            if opponent_use_pimc:
                return _RecordingPimcAgent(
                    bid_agent=opponent_bid_agent_factory(),
                    n_worlds=n_worlds,
                    rng=np.random.RandomState(seed + 2000 * (salt + 1) + i),
                    records=records,
                    temperature=softmax_temperature,
                )
            return opponent_bid_agent_factory()

        agents = [make_us(0), make_them(0), make_us(1), make_them(1)]  # N, E, S, W

        try:
            Game(agents, deal).play()
            n_deals_done += 1
        except Exception as e:
            n_deals_failed += 1
            logger.warning(f"Deal {i} failed: {e}")

        if (i + 1) % progress_every == 0:
            elapsed = time.time() - t_start
            logger.info(
                f"[{i + 1}/{n_deals}] done={n_deals_done} fail={n_deals_failed} "
                f"records={len(records)} elapsed={elapsed:.0f}s "
                f"({elapsed / max(1, i + 1):.2f}s/deal)"
            )

    elapsed = time.time() - t_start
    logger.info(
        f"PIMC trajectory generation complete: {n_deals_done}/{n_deals} deals, "
        f"{n_deals_failed} failed, {len(records)} records, {elapsed:.0f}s"
    )
    return records


def save_records(records: list, path: str) -> None:
    with open(path, 'wb') as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved {len(records)} records to {path}")


def load_records(path: str) -> list:
    with open(path, 'rb') as f:
        return pickle.load(f)
