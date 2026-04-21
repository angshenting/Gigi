#!/usr/bin/env python3
"""Generate PIMC-target training data for Move 3.

Plays deals with PimcAgent at all 4 seats (using the supplied checkpoint for
bidding) and records each non-forced card-play decision as a
``(obs, action, is_bid)`` tuple — same shape as ``ben_distill_10k.pkl`` — so
the existing `PretrainDataset` + `SupervisedTrainer` can consume it without
any changes. The action is the argmax of the DDS expected-tricks vector;
ties (multiple cards with identical mean tricks) are broken uniformly at
random with a fixed seed.

Usage:
    python rlbridge/scripts/generate_pimc_trajectories.py \
        --checkpoint checkpoints_run19_move2/model_distill_complete.pt \
        --games 1000 --output pimc_trajectories_1k.pkl
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Generate PIMC training data')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='NN checkpoint to use for bidding (all 4 seats)')
    parser.add_argument('--games', type=int, default=1000,
                        help='Number of deals to play (default 1000)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output pickle path')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-worlds', type=int, default=20)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--progress-every', type=int, default=20)
    return parser.parse_args()


def _records_to_soft_tuples(records: list) -> list:
    """Convert PIMC records to (obs, dds_scores_52, is_bid=False) tuples.

    The second element is an np.float32 (52,) array of raw mean expected
    tricks per legal card (zero on illegal positions). PretrainDataset
    detects array vs int and routes BEN-style hard CE vs PIMC soft-KL.
    Carrying *raw* scores (not pre-softmaxed) lets us pick the softmax
    temperature at training time without regenerating data.
    """
    out = []
    for r in records:
        out.append((r['obs'], r['dds_scores'].astype(np.float32), False))
    return out


def main():
    args = parse_args()

    from rlbridge.model.nn_agent import NNAgent
    from rlbridge.scripts.evaluate_vs_ben import load_our_model
    from rlbridge.training.pimc_trajectory import generate_pimc_trajectories

    logger.info(f"Loading checkpoint {args.checkpoint}")
    model, cfg = load_our_model(args.checkpoint, args.device)
    logger.info("Checkpoint loaded; bidding temperature will be 0.05 (near-argmax)")

    def bid_factory():
        return NNAgent(model, cfg, temperature=0.05, device=args.device)

    records = generate_pimc_trajectories(
        bid_agent_factory=bid_factory,
        n_deals=args.games,
        n_worlds=args.n_worlds,
        softmax_temperature=1.0,  # unused downstream — we take argmax of raw scores
        seed=args.seed,
        opponent_use_pimc=True,
        progress_every=args.progress_every,
    )

    tuples = _records_to_soft_tuples(records)
    logger.info(f"Converted {len(records)} PIMC records to {len(tuples)} soft-target tuples")

    with open(args.output, 'wb') as f:
        pickle.dump(tuples, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
