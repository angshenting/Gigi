#!/usr/bin/env python3
"""Pre-flight check for Move 6: measure BBA-vs-BEN-NN bid disagreement rate.

For N deals, plays each with BBA self-play (BEN-21GF-ACE.conf) and records
every bidding decision.  For each position, also asks NN-only what it would
bid at the same auction state.  Reports agreement rate overall and by stage.

Must be run on Windows (BBA = EPBot64.dll).

Usage:
    python rlbridge/scripts/bid_disagreement_check.py \
        --games 100 \
        --bba-conf  src/config/BEN-21GF-ACE.conf \
        --nn-conf   src/config/nn_only.conf \
        --seed 123
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import defaultdict

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--games', type=int, default=100)
    p.add_argument('--bba-conf', type=str, default=None,
                   help='BBA-enabled config (default: BEN-21GF-ACE.conf)')
    p.add_argument('--nn-conf',  type=str, default=None,
                   help='NN-only config (default: nn_only.conf)')
    p.add_argument('--seed', type=int, default=123)
    return p.parse_args()


def load_models(conf_path, repo_root):
    from configparser import ConfigParser
    from nn.models_tf2 import Models
    conf = ConfigParser()
    conf.read(conf_path)
    models = Models.from_conf(conf, base_path=repo_root, verbose=False)
    return models, conf


def make_sample_helper(conf):
    from sample import Sample
    return Sample.from_conf(conf, verbose=False)


def get_nn_bid(observation, nn_models) -> int:
    """Ask NN-only BotBid what it would bid at this observation.

    Creates a fresh BotBid to avoid stale sequence-model state.
    """
    from rlbridge.engine.ben_agent import _make_bot_bid, ben_bid_to_action_id, hand52_to_pbn
    seat = observation['player']
    hand_str = hand52_to_pbn(observation['hand'])
    vuln = [observation['vuln_ns'], observation['vuln_ew']]
    dealer = observation['dealer']
    bot_bid = _make_bot_bid(nn_models, vuln, hand_str, seat, dealer)
    resp = bot_bid.bid(list(observation['auction']))
    return ben_bid_to_action_id(resp.bid)


def auction_stage(auction) -> str:
    """Categorise auction stage: opening / response / rebid / later."""
    n = len([b for b in auction if b != 'PAD_START'])
    if n == 0:
        return 'opening'
    if n == 1:
        return 'response'
    if n == 2:
        return 'rebid'
    return 'later'


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    src_dir = os.path.join(repo_root, 'src')

    bba_conf_path = args.bba_conf or os.path.join(src_dir, 'config', 'BEN-21GF-ACE.conf')
    nn_conf_path  = args.nn_conf  or os.path.join(src_dir, 'config', 'nn_only.conf')

    logger.info(f"Loading BBA models from {bba_conf_path}")
    bba_models, bba_conf = load_models(bba_conf_path, repo_root)
    logger.info(f"Loading NN-only models from {nn_conf_path}")
    nn_models, _         = load_models(nn_conf_path, repo_root)

    bba_sample = make_sample_helper(bba_conf)

    from rlbridge.engine.dds import get_solver
    dds = get_solver()

    from rlbridge.engine.deal import Deal
    from rlbridge.engine.game import Game
    from rlbridge.engine.ben_agent import BenAgent

    rng = np.random.RandomState(args.seed)

    total = 0
    matched = 0
    by_stage: dict[str, list[bool]] = defaultdict(list)
    disagreement_pairs: list[tuple[str, str]] = []

    from rlbridge.engine.bidding_phase import action_to_bid

    t_start = time.time()
    for game_i in range(args.games):
        deal = Deal.random(rng)
        bba_agents = [
            BenAgent(bba_models, deal, sample_helper=bba_sample, ddsolver=dds)
            for _ in range(4)
        ]
        try:
            result = Game(bba_agents, deal).play()
        except Exception as e:
            logger.warning(f"Game {game_i} failed: {e}")
            continue

        for step in result.trajectory:
            if step.observation['phase'] != 'bidding':
                continue
            bba_bid = step.action           # int action id (our encoding)
            obs = step.observation

            try:
                nn_bid = get_nn_bid(obs, nn_models)
            except Exception as e:
                logger.debug(f"NN bid failed at game {game_i}: {e}")
                continue

            agree = (bba_bid == nn_bid)
            total += 1
            if agree:
                matched += 1
            stage = auction_stage(obs['auction'])
            by_stage[stage].append(agree)
            if not agree:
                disagreement_pairs.append((action_to_bid(bba_bid), action_to_bid(nn_bid)))

        if (game_i + 1) % 10 == 0:
            logger.info(f"[{game_i+1}/{args.games}] {total} positions, "
                        f"{matched/max(1,total)*100:.1f}% agreement")

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  BBA-vs-NN BIDDING DISAGREEMENT (n={args.games} deals)")
    print(f"  BBA conf:    {bba_conf_path}")
    print(f"  NN-only:     {nn_conf_path}")
    print(f"{'='*60}")
    print(f"\n  Total bid positions: {total}")
    print(f"  Overall agreement:   {matched}/{total} = {100*matched/max(1,total):.1f}%")
    print(f"  Disagreement rate:   {100*(total-matched)/max(1,total):.1f}%")

    print(f"\n  By auction stage:")
    for stage in ('opening', 'response', 'rebid', 'later'):
        vals = by_stage.get(stage, [])
        if vals:
            rate = sum(vals) / len(vals)
            print(f"    {stage:10s}: {len(vals):4d} positions, {100*rate:.1f}% agreement")

    # Most common disagreement patterns
    from collections import Counter
    pair_counts = Counter(disagreement_pairs)
    print(f"\n  Top 15 disagreement patterns (bba_bid -> nn_bid):")
    for (bba_b, nn_b), cnt in pair_counts.most_common(15):
        print(f"    {bba_b:6s} -> {nn_b:6s}: {cnt}")

    print(f"\n  Elapsed: {elapsed:.0f}s ({elapsed/max(1,args.games):.1f}s/deal)")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
