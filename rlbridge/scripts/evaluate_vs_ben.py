#!/usr/bin/env python3
"""Evaluate our RL model against BEN's pre-trained neural networks.

Usage:
    python rlbridge/scripts/evaluate_vs_ben.py \
        --checkpoint checkpoints_run7/model_iter_000999.pt \
        --games 100 --device cpu
"""

import argparse
import sys
import os
import logging
import time

# Force TensorFlow to CPU — avoids CUDA errors on unsupported GPU architectures
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import numpy as np
import torch

from configparser import ConfigParser

from rlbridge.engine.deal import Deal
from rlbridge.engine.game import Game
from rlbridge.engine.agents import RandomAgent
from rlbridge.engine.ben_agent import BenAgent
from rlbridge.model.config import ModelConfig
from rlbridge.model.network import BridgeModel
from rlbridge.model.nn_agent import NNAgent
from rlbridge.training.reward import compute_pars_batch, compute_reward

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evaluate RL model vs BEN neural networks'
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to our model checkpoint')
    parser.add_argument('--games', type=int, default=1000,
                        help='Number of deals to play (use 50/200 for quick sampling)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for deal generation')
    parser.add_argument('--temperature', type=float, default=0.05,
                        help='Temperature for our NN agent sampling (near-argmax by default)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device for our model (cpu or cuda)')
    parser.add_argument('--ben-conf', type=str, default=None,
                        help='Path to BEN config (default: src/config/nn_only.conf)')
    parser.add_argument('--compute-par', action='store_true',
                        help='Compute PAR scores via DDS for IMP baselines')
    parser.add_argument('--pimc', action='store_true',
                        help='Wrap our NN agent with PimcAgent (NN bidding + PIMC card play)')
    parser.add_argument('--ben-pimc', action='store_true',
                        help='Wrap BEN with PimcAgent too (BEN bidding + PIMC card play) — for Benchmark-full')
    parser.add_argument('--pimc-worlds', type=int, default=20,
                        help='Number of PIMC world samples per card decision (default 20)')
    parser.add_argument('--pimc-use-bidding', action='store_true',
                        help='Use bidding-consistent sampling on OUR side (PIMC v2). '
                             'Requires BEN Info model loaded via --ben-conf.')
    parser.add_argument('--ben-pimc-use-bidding', action='store_true',
                        help='Use bidding-consistent sampling on BEN side (PIMC v2).')
    parser.add_argument('--pimc-oversample', type=int, default=5,
                        help='Oversample factor for bidding-consistent sampling (default 5)')
    parser.add_argument('--pimc-prior-weight', type=float, default=0.0,
                        help='Weight on NN policy log-prob added to DDS mean tricks '
                             '(our side only). 0.0 = pure DDS (current behavior).')
    parser.add_argument('--pimc-prior-temperature', type=float, default=1.0,
                        help='Softmax temperature for the NN prior (default 1.0; '
                             'independent of --temperature used for action sampling).')
    parser.add_argument('--dump-per-deal', type=str, default=None,
                        help='If set, write per-deal CSV (deal_idx, our_ns_contract, '
                             'our_ns_score, ben_ns_contract, ben_ns_score, imp_paired, '
                             'par_score) to this path after the eval loop.')
    parser.add_argument('--bid-rollout', action='store_true',
                        help='Wrap our NNAgent with BiddingRolloutAgent: for each bid '
                             'decision evaluate top candidates via BEN-NN rollout + DDS '
                             'scoring (BBA-style rollouts in our bidder, Linux-safe).')
    parser.add_argument('--bid-rollout-worlds', type=int, default=20,
                        help='Number of random deal samples per bidding rollout (default 20).')
    parser.add_argument('--bid-rollout-candidates', type=int, default=2,
                        help='Top-K candidate bids to evaluate per rollout (default 2).')
    parser.add_argument('--bid-rollout-threshold', type=float, default=0.9,
                        help='Skip rollout when top bid softmax >= this value (default 0.9).')
    return parser.parse_args()


def load_ben_models(conf_path, base_path):
    """Load BEN's models from config."""
    from nn.models_tf2 import Models
    conf = ConfigParser()
    conf.read(conf_path)
    models = Models.from_conf(conf, base_path=base_path, verbose=True)
    return models


def load_our_model(checkpoint_path, device):
    """Load our RL model from checkpoint."""
    from rlbridge.model.checkpoint import migrate_state_dict
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get('model_config', ModelConfig())
    # Old checkpoints may have a stale model_config without num_card_heads;
    # backfill from the current default so BridgeModel constructor sees it.
    if not hasattr(config, 'num_card_heads'):
        config.num_card_heads = ModelConfig().num_card_heads
    model = BridgeModel(config)
    state_dict = migrate_state_dict(checkpoint['model_state_dict'])
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, config


def play_game(agents, deal):
    """Play one game, returning (score_ns, contract) or None on failure."""
    try:
        result = Game(agents, deal).play()
        return result.score_ns, result.contract or 'passed_out'
    except Exception as e:
        logger.warning(f"Game failed: {e}")
        return None


def main():
    args = parse_args()
    rng = np.random.RandomState(args.seed)

    # Paths
    repo_root = os.path.join(os.path.dirname(__file__), '..', '..')
    repo_root = os.path.abspath(repo_root)
    src_dir = os.path.join(repo_root, 'src')

    if args.ben_conf:
        conf_path = args.ben_conf
    else:
        conf_path = os.path.join(src_dir, 'config', 'nn_only.conf')

    logger.info(f"Loading BEN models from {conf_path}")
    ben_models = load_ben_models(conf_path, base_path=repo_root)

    logger.info(f"Loading our model from {args.checkpoint}")
    our_model, our_config = load_our_model(args.checkpoint, args.device)

    # Generate all deals up front (so both sides see the same deals)
    deals = [Deal.random(rng) for _ in range(args.games)]

    # Compute PAR if requested
    par_scores = None
    if args.compute_par:
        logger.info("Computing PAR scores...")
        par_scores = compute_pars_batch(deals)

    # Results storage — per-deal records keyed by deal_idx.
    # Each entry has the four (score, contract) outcomes from the two-table match.
    # Missing keys mean that table failed (logged as a warning in play_game).
    per_deal = [
        {'deal_idx': i,
         'our_ns_score': None, 'our_ns_contract': None,
         'ben_ns_score': None, 'ben_ns_contract': None}
        for i in range(args.games)
    ]

    # Always build a real Sample helper from the conf. BenAgent uses it
    # whenever the conf enables BBA rollout / sampling (e.g. BEN-21GF-ACE.conf
    # with sample_boards_for_auction>0). For nn_only-style confs the helper
    # ends up reading sample_boards_for_auction=0 and behaves identically to
    # the mock — no behavior change for the nn_only baseline.
    from sample import Sample
    _conf = ConfigParser()
    _conf.read(conf_path)
    sample_helper = Sample.from_conf(_conf, verbose=False)

    us_sampler = 'bidding_consistent' if args.pimc_use_bidding else 'uniform'
    ben_sampler = 'bidding_consistent' if args.ben_pimc_use_bidding else 'uniform'

    from rlbridge.engine.dds import get_solver as _get_dds_solver
    ben_dds = _get_dds_solver()

    def make_us(seat_salt: int):
        nn = NNAgent(our_model, our_config, temperature=args.temperature,
                     device=args.device)
        bid_agent = nn
        if args.bid_rollout:
            from rlbridge.search.bidding_rollout import BiddingRolloutAgent
            bid_agent = BiddingRolloutAgent(
                bid_agent=nn,
                ben_models=ben_models,
                ddsolver=ben_dds,
                n_worlds=args.bid_rollout_worlds,
                n_candidates=args.bid_rollout_candidates,
                insta_threshold=args.bid_rollout_threshold,
                rng=np.random.RandomState(args.seed + 3000 + seat_salt),
            )
        if not args.pimc:
            return bid_agent
        from rlbridge.search.pimc import PimcAgent
        return PimcAgent(
            bid_agent=bid_agent,
            n_worlds=args.pimc_worlds,
            rng=np.random.RandomState(args.seed + 1000 + seat_salt),
            sampler=us_sampler,
            ben_models=ben_models if args.pimc_use_bidding else None,
            sample_helper=sample_helper if args.pimc_use_bidding else None,
            oversample=args.pimc_oversample,
            prior_weight=args.pimc_prior_weight,
            prior_temperature=args.pimc_prior_temperature,
        )

    def make_ben(deal, seat_salt: int):
        ben = BenAgent(ben_models, deal,
                       sample_helper=sample_helper, ddsolver=ben_dds)
        if not args.ben_pimc:
            return ben
        from rlbridge.search.pimc import PimcAgent
        return PimcAgent(
            bid_agent=ben,
            n_worlds=args.pimc_worlds,
            rng=np.random.RandomState(args.seed + 2000 + seat_salt),
            sampler=ben_sampler,
            ben_models=ben_models if args.ben_pimc_use_bidding else None,
            sample_helper=sample_helper if args.ben_pimc_use_bidding else None,
            oversample=args.pimc_oversample,
        )

    t_start = time.time()

    for i, deal in enumerate(deals):
        # --- Match 1: Our NN as NS, BEN as EW ---
        agents_nn_ns = [
            make_us(0),                                     # N
            make_ben(deal, 0),                              # E
            make_us(1),                                     # S
            make_ben(deal, 1),                              # W
        ]
        r1 = play_game(agents_nn_ns, deal)
        if r1 is not None:
            per_deal[i]['our_ns_score'] = r1[0]
            per_deal[i]['our_ns_contract'] = r1[1]

        # --- Match 2: BEN as NS, Our NN as EW ---
        agents_ben_ns = [
            make_ben(deal, 2),                              # N
            make_us(2),                                     # E
            make_ben(deal, 3),                              # S
            make_us(3),                                     # W
        ]
        r2 = play_game(agents_ben_ns, deal)
        if r2 is not None:
            per_deal[i]['ben_ns_score'] = r2[0]
            per_deal[i]['ben_ns_contract'] = r2[1]

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            games_done = i + 1
            rate = elapsed / games_done
            logger.info(
                f"[{games_done}/{args.games}] "
                f"{elapsed:.0f}s elapsed, {rate:.1f}s/deal"
            )

    # ------------------------------------------------------------------
    # Compute per-deal IMP and PAR-vs-actual deltas, aligned by deal_idx.
    # ------------------------------------------------------------------
    from compare import get_imps

    nn_ns_scores = [d['our_ns_score'] for d in per_deal if d['our_ns_score'] is not None]
    nn_ew_scores = [d['ben_ns_score'] for d in per_deal if d['ben_ns_score'] is not None]

    imp_advantages = []
    imp_vs_par_nn = []
    imp_vs_par_ben = []
    for d in per_deal:
        idx = d['deal_idx']
        if d['our_ns_score'] is not None and d['ben_ns_score'] is not None:
            d['imp_paired'] = get_imps(d['our_ns_score'], d['ben_ns_score'])
            imp_advantages.append(d['imp_paired'])
        else:
            d['imp_paired'] = None
        if par_scores is not None:
            d['par_score'] = par_scores[idx]
            if d['our_ns_score'] is not None:
                imp_nn, _ = compute_reward(d['our_ns_score'], par_scores[idx])
                imp_vs_par_nn.append(imp_nn)
            if d['ben_ns_score'] is not None:
                imp_ben, _ = compute_reward(d['ben_ns_score'], par_scores[idx])
                imp_vs_par_ben.append(imp_ben)
        else:
            d['par_score'] = None

    n_paired = len(imp_advantages)

    # ------------------------------------------------------------------
    # Optional per-deal CSV dump
    # ------------------------------------------------------------------
    if args.dump_per_deal:
        import csv
        with open(args.dump_per_deal, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'deal_idx',
                'our_ns_contract', 'our_ns_score',
                'ben_ns_contract', 'ben_ns_score',
                'imp_paired', 'par_score',
            ])
            for d in per_deal:
                writer.writerow([
                    d['deal_idx'],
                    d['our_ns_contract'], d['our_ns_score'],
                    d['ben_ns_contract'], d['ben_ns_score'],
                    d['imp_paired'], d['par_score'],
                ])
        logger.info(f"Wrote per-deal dump to {args.dump_per_deal} ({len(per_deal)} rows)")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print(f"  Evaluation: Our NN vs BEN  ({args.games} deals, seed={args.seed})")
    print(f"{'=' * 70}")

    if nn_ns_scores:
        print(f"\n  Our NN as NS (BEN as EW):")
        print(f"    Raw NS score: mean={np.mean(nn_ns_scores):>8.0f}  "
              f"std={np.std(nn_ns_scores):>8.0f}  "
              f"({len(nn_ns_scores)} games)")

    if nn_ew_scores:
        print(f"\n  BEN as NS (Our NN as EW):")
        print(f"    Raw NS score: mean={np.mean(nn_ew_scores):>8.0f}  "
              f"std={np.std(nn_ew_scores):>8.0f}  "
              f"({len(nn_ew_scores)} games)")

    if imp_advantages:
        mean_imp = np.mean(imp_advantages)
        std_imp = np.std(imp_advantages)
        se_imp = std_imp / np.sqrt(len(imp_advantages))
        print(f"\n  ** IMP Advantage (Our NN - BEN, paired): **")
        print(f"    Mean: {mean_imp:>+.2f} IMP/deal")
        print(f"    Std:  {std_imp:>.2f}")
        print(f"    SE:   {se_imp:>.2f}")
        print(f"    95%CI: [{mean_imp - 1.96*se_imp:>+.2f}, "
              f"{mean_imp + 1.96*se_imp:>+.2f}]")
        print(f"    ({n_paired} paired deals)")

    if imp_vs_par_nn:
        print(f"\n  Our NN vs PAR: {np.mean(imp_vs_par_nn):>+.2f} IMP/deal")
    if imp_vs_par_ben:
        print(f"  BEN vs PAR:    {np.mean(imp_vs_par_ben):>+.2f} IMP/deal")

    elapsed = time.time() - t_start
    print(f"\n  Total time: {elapsed:.0f}s ({elapsed/max(1,args.games):.1f}s/deal)")
    print(f"{'=' * 70}\n")


if __name__ == '__main__':
    main()
