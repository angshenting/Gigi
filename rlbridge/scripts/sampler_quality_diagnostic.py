#!/usr/bin/env python3
"""Sampler-quality diagnostic — Move 4d Phase 0.3.

For ~20 BEN-vs-BEN deals, captures one card-play observation per deal at a
fixed midpoint (declarer's first decision after 3 completed tricks). Compares
the per-hidden-seat HCP / suit-length distribution under two samplers
against the ground-truth hidden hand:

  (a) uniform                  — rlbridge.search.world_sampler.sample_worlds
  (b) bidding_consistent       — rlbridge.search.bidding_sampler  (PIMC v2)

If (b)'s mean is already within ε of ground truth, BEN's full
sample_cards_auction (the proposed Move 4d sampler, which adds bidder-NN
replay validation on top of HCP/shape rejection) has marginal headroom and
the build can be killed before wiring up the 32<->52 plumbing.

Usage:
    python -m rlbridge.scripts.sampler_quality_diagnostic --deals 20 --seed 42
"""

import argparse
import os
import sys
import time
import logging

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import numpy as np
from configparser import ConfigParser

from rlbridge.engine.deal import Deal
from rlbridge.engine.game import Game
from rlbridge.engine.agents import Agent
from rlbridge.engine.ben_agent import BenAgent
from rlbridge.search.world_sampler import sample_worlds
from rlbridge.search.bidding_sampler import (
    bidding_consistent_sample_worlds,
    query_bidding_info,
    _hand_hcp,
    _hand_shape,
)


logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Capturing wrapper
# ---------------------------------------------------------------------------

class CapturingAgent(Agent):
    """Delegates to wrapped agent; records the first obs matching a predicate."""

    def __init__(self, wrapped: Agent, predicate, store: list):
        self.wrapped = wrapped
        self.predicate = predicate
        self.store = store
        self._captured = False

    def act(self, observation, legal_actions):
        if not self._captured and self.predicate(observation):
            # Deep-copy mutable bits we'll need later
            snap = {
                'player': int(observation['player']),
                'declarer': int(observation['declarer']),
                'dummy_visible': bool(observation['dummy_visible']),
                'phase': observation['phase'],
                'hand': np.asarray(observation['hand']).copy(),
                'dummy': np.asarray(observation['dummy']).copy(),
                'auction': tuple(observation['auction']),
                'tricks': [tuple(t) for t in observation['tricks']],
                'trick_leaders': list(observation['trick_leaders']),
                'current_trick': tuple(observation['current_trick']),
                'current_leader': observation['current_leader'],
                'vuln_ns': bool(observation['vuln_ns']),
                'vuln_ew': bool(observation['vuln_ew']),
            }
            self.store.append(snap)
            self._captured = True
        return self.wrapped.act(observation, legal_actions)


def declarer_trick4(obs):
    """Match: declarer's first decision with exactly 3 completed tricks."""
    if obs['phase'] not in ('play',):
        return False
    if len(obs['tricks']) != 3:
        return False
    if obs['player'] != obs['declarer']:
        return False
    return True


# ---------------------------------------------------------------------------
# Sampler-quality metrics
# ---------------------------------------------------------------------------

def per_seat_hcp_shape(world, seats):
    """Return ndarray HCP (len(seats),) and shape (len(seats), 4)."""
    hcps = np.array([_hand_hcp(world[s]) for s in seats], dtype=np.float32)
    shapes = np.array([_hand_shape(world[s]) for s in seats], dtype=np.float32)
    return hcps, shapes


def played_per_seat(obs):
    played = [set(), set(), set(), set()]
    for trick, leader in zip(obs['tricks'], obs['trick_leaders']):
        for k, c in enumerate(trick):
            played[(leader + k) % 4].add(int(c))
    leader = obs['current_leader']
    if leader is not None:
        for k, c in enumerate(obs['current_trick']):
            played[(leader + k) % 4].add(int(c))
    return played


def ground_truth_hidden(deal: Deal, obs, seats):
    """Compute ground-truth REMAINING HCP/shape for ``seats`` at obs time."""
    played = played_per_seat(obs)
    hcps = []
    shapes = []
    for s in seats:
        full = set(deal.hands[s])
        remaining = full - played[s]
        hcps.append(_hand_hcp(remaining))
        shapes.append(_hand_shape(remaining))
    return np.array(hcps, dtype=np.float32), np.array(shapes, dtype=np.float32)


def ground_truth_auction_time(deal: Deal, seats):
    """Auction-time (full 13-card) ground truth, no played-cards subtraction."""
    hcps = []
    shapes = []
    for s in seats:
        full = set(deal.hands[s])
        hcps.append(_hand_hcp(full))
        shapes.append(_hand_shape(full))
    return np.array(hcps, dtype=np.float32), np.array(shapes, dtype=np.float32)


def sampler_stats(worlds, seats, played=None):
    """Return mean/std HCP and mean/std shape across N world samples.

    If ``played`` is provided, also returns auction-time stats where each
    sampled seat's hand is augmented by that seat's played cards (so the
    comparison can be made apples-to-apples vs the Info-model's auction-time
    HCP/shape predictions).
    """
    n = len(worlds)
    hcps_all = np.zeros((n, len(seats)), dtype=np.float32)
    shapes_all = np.zeros((n, len(seats), 4), dtype=np.float32)
    auc_hcps = np.zeros((n, len(seats)), dtype=np.float32) if played else None
    auc_shapes = np.zeros((n, len(seats), 4), dtype=np.float32) if played else None
    for i, w in enumerate(worlds):
        h, s = per_seat_hcp_shape(w, seats)
        hcps_all[i] = h
        shapes_all[i] = s
        if played:
            for j, seat in enumerate(seats):
                aug = set(w[seat]) | set(played[seat])
                auc_hcps[i, j] = _hand_hcp(aug)
                auc_shapes[i, j] = _hand_shape(aug)
    out = {
        'hcp_mean': hcps_all.mean(axis=0),
        'hcp_std': hcps_all.std(axis=0),
        'shape_mean': shapes_all.mean(axis=0),
        'shape_std': shapes_all.std(axis=0),
    }
    if played:
        out['auc_hcp_mean'] = auc_hcps.mean(axis=0)
        out['auc_hcp_std'] = auc_hcps.std(axis=0)
        out['auc_shape_mean'] = auc_shapes.mean(axis=0)
        out['auc_shape_std'] = auc_shapes.std(axis=0)
    return out


def hidden_seats_for_obs(obs):
    me = obs['player']
    declarer = obs['declarer']
    dummy_seat = (declarer + 2) % 4
    # me=declarer, dummy_visible -> hidden seats are LHO and RHO
    return [s for s in range(4) if s != me and not (obs['dummy_visible'] and s == dummy_seat)]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deals', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-worlds', type=int, default=200)
    parser.add_argument('--oversample', type=int, default=5,
                        help='oversample factor for bidding_consistent (default 5)')
    parser.add_argument('--ben-conf', type=str, default=None)
    parser.add_argument('--out', type=str, default=None,
                        help='optional path to dump per-deal numbers as a .npz')
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    src_dir = os.path.join(repo_root, 'src')
    conf_path = args.ben_conf or os.path.join(src_dir, 'config', 'nn_only.conf')
    base_path = repo_root

    logger.info('loading BEN models from %s', conf_path)
    from nn.models_tf2 import Models
    from sample import Sample
    conf = ConfigParser()
    conf.read(conf_path)
    ben_models = Models.from_conf(conf, base_path=base_path, verbose=False)
    sample_helper = Sample.from_conf(conf, verbose=False)

    rng_deals = np.random.RandomState(args.seed)
    deals = [Deal.random(rng_deals) for _ in range(args.deals)]
    logger.info('generated %d deals from seed %d', len(deals), args.seed)

    # Run BEN-vs-BEN games and capture one obs per deal at trick 4 (declarer).
    captures = []  # list of (deal, obs)
    t0 = time.time()
    for i, deal in enumerate(deals):
        store = []
        agents = [
            CapturingAgent(BenAgent(ben_models, deal), declarer_trick4, store),
            CapturingAgent(BenAgent(ben_models, deal), declarer_trick4, store),
            CapturingAgent(BenAgent(ben_models, deal), declarer_trick4, store),
            CapturingAgent(BenAgent(ben_models, deal), declarer_trick4, store),
        ]
        try:
            Game(agents, deal).play()
        except Exception as e:
            logger.warning('deal %d failed: %s', i, e)
            continue
        if store:
            captures.append((deal, store[0]))
        if (i + 1) % 5 == 0:
            logger.info('played %d/%d deals (captures=%d, %.1fs)',
                        i + 1, len(deals), len(captures), time.time() - t0)

    logger.info('captured %d/%d observations at declarer-trick-4',
                len(captures), len(deals))
    if not captures:
        logger.error('no captures — nothing to evaluate')
        return 1

    # For each capture, run both samplers + ground truth.
    rng_sample = np.random.RandomState(args.seed + 7)
    rows = []  # per-deal dicts for aggregation
    for j, (deal, obs) in enumerate(captures):
        seats = hidden_seats_for_obs(obs)
        gt_hcp, gt_shape = ground_truth_hidden(deal, obs, seats)
        gt_auc_hcp, gt_auc_shape = ground_truth_auction_time(deal, seats)
        played = played_per_seat(obs)

        # Uniform
        u_worlds = sample_worlds(obs, args.n_worlds, rng_sample)
        u = sampler_stats(u_worlds, seats, played=played)

        # Bidding-consistent
        c_hcp_pred, c_shp_pred = query_bidding_info(obs, ben_models, sample_helper)
        bc_worlds = bidding_consistent_sample_worlds(
            obs, args.n_worlds, rng_sample,
            c_hcp=c_hcp_pred, c_shp=c_shp_pred, oversample=args.oversample,
        )
        bc = sampler_stats(bc_worlds, seats, played=played)

        # Map Info-model slots [LHO, partner, RHO] (as seen by 'me') to seat order.
        me = int(obs['player'])
        slot_idx = [(s - me - 1) % 4 for s in seats]
        pred_hcp_seats = np.array([c_hcp_pred[i] for i in slot_idx], dtype=np.float32)
        pred_shp_seats = np.array(
            [[c_shp_pred[i * 4 + k] for k in range(4)] for i in slot_idx],
            dtype=np.float32,
        )

        rows.append({
            'deal_idx': j,
            'declarer': int(obs['declarer']),
            'me': me,
            'seats': seats,
            'gt_hcp': gt_hcp,
            'gt_shape': gt_shape,
            'gt_auc_hcp': gt_auc_hcp,
            'gt_auc_shape': gt_auc_shape,
            'u_hcp_mean': u['hcp_mean'],
            'u_hcp_std': u['hcp_std'],
            'u_shape_mean': u['shape_mean'],
            'u_shape_std': u['shape_std'],
            'u_auc_hcp_mean': u['auc_hcp_mean'],
            'u_auc_shape_mean': u['auc_shape_mean'],
            'bc_hcp_mean': bc['hcp_mean'],
            'bc_hcp_std': bc['hcp_std'],
            'bc_shape_mean': bc['shape_mean'],
            'bc_shape_std': bc['shape_std'],
            'bc_auc_hcp_mean': bc['auc_hcp_mean'],
            'bc_auc_shape_mean': bc['auc_shape_mean'],
            'pred_hcp_seats': pred_hcp_seats,
            'pred_shp_seats': pred_shp_seats,
        })

        logger.info(
            '[%2d] hidden seats=%s   gt_hcp=%s   u_mean=%s   bc_mean=%s',
            j, seats,
            np.array2string(gt_hcp, precision=1),
            np.array2string(u['hcp_mean'], precision=2),
            np.array2string(bc['hcp_mean'], precision=2),
        )

    # ---------------- Aggregate ----------------
    print()
    print('=' * 78)
    print('Aggregate sampler quality (n_worlds={}, oversample={}, deals={})'.format(
        args.n_worlds, args.oversample, len(rows)))
    print('=' * 78)

    def mean_mae(key_a, key_b):
        return np.mean([np.mean(np.abs(r[key_a] - r[key_b])) for r in rows])
    def mean_std(key):
        return np.mean([np.mean(r[key]) for r in rows])

    print()
    print('--- CURRENT-TIME (post-3-tricks) comparison: sampler-mean vs remaining-gt ---')
    print('HCP per hidden seat:')
    print(f'  uniform            mean-vs-gt MAE = {mean_mae("u_hcp_mean","gt_hcp"):.3f}   spread (std) = {mean_std("u_hcp_std"):.3f}')
    print(f'  bidding_consistent mean-vs-gt MAE = {mean_mae("bc_hcp_mean","gt_hcp"):.3f}   spread (std) = {mean_std("bc_hcp_std"):.3f}')
    print(f'  HCP MAE reduction (u -> bc):       {mean_mae("u_hcp_mean","gt_hcp") - mean_mae("bc_hcp_mean","gt_hcp"):+.3f}')
    print('Suit lengths per hidden seat:')
    print(f'  uniform            shape MAE     = {mean_mae("u_shape_mean","gt_shape"):.3f}   spread (std) = {mean_std("u_shape_std"):.3f}')
    print(f'  bidding_consistent shape MAE     = {mean_mae("bc_shape_mean","gt_shape"):.3f}   spread (std) = {mean_std("bc_shape_std"):.3f}')
    print(f'  shape MAE reduction (u -> bc):     {mean_mae("u_shape_mean","gt_shape") - mean_mae("bc_shape_mean","gt_shape"):+.3f}')
    print()
    print('--- AUCTION-TIME comparison: (sampled-world | played) vs original-13-card-gt ---')
    print('  This is the apples-to-apples comparison vs the Info-model prediction,')
    print('  bypassing the bidding_sampler.py:164 offset bug.')
    print('HCP per hidden seat:')
    print(f'  uniform-augmented      vs auc-gt MAE = {mean_mae("u_auc_hcp_mean","gt_auc_hcp"):.3f}')
    print(f'  bidding_consistent-aug vs auc-gt MAE = {mean_mae("bc_auc_hcp_mean","gt_auc_hcp"):.3f}')
    print(f'  Info-model raw pred    vs auc-gt MAE = {mean_mae("pred_hcp_seats","gt_auc_hcp"):.3f}')
    print(f'  HCP MAE reduction (u-aug -> bc-aug):  {mean_mae("u_auc_hcp_mean","gt_auc_hcp") - mean_mae("bc_auc_hcp_mean","gt_auc_hcp"):+.3f}')
    print('Suit lengths per hidden seat:')
    print(f'  uniform-augmented      vs auc-gt MAE = {mean_mae("u_auc_shape_mean","gt_auc_shape"):.3f}')
    print(f'  bidding_consistent-aug vs auc-gt MAE = {mean_mae("bc_auc_shape_mean","gt_auc_shape"):.3f}')
    print(f'  Info-model raw pred    vs auc-gt MAE = {mean_mae("pred_shp_seats","gt_auc_shape"):.3f}')
    print(f'  shape MAE reduction (u-aug -> bc-aug):{mean_mae("u_auc_shape_mean","gt_auc_shape") - mean_mae("bc_auc_shape_mean","gt_auc_shape"):+.3f}')
    print()

    # Decision aid (informational; final call is yours to make from the numbers)
    print('Interpretation:')
    print('  - Large reduction (u->bc) AND small bc residual: bidding_consistent already')
    print('    extracts most signal; ben_full has small headroom -> deprioritise.')
    print('  - Modest reduction AND large bc residual: real headroom for a stronger sampler.')
    print('  - Tiny reduction: bidding info is weak in HCP/shape space; sampler unlikely to help.')
    print()

    if args.out:
        np.savez(args.out, rows=np.array(rows, dtype=object))
        logger.info('saved per-deal arrays to %s', args.out)

    return 0


if __name__ == '__main__':
    sys.exit(main())
