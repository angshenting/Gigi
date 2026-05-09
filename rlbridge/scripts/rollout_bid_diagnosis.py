#!/usr/bin/env python3
"""Diagnose Move 5 bidding rollout: compare per-deal contracts and IMP between
baseline (pimc-only) and rollout runs, then cross-reference with B-full perdeal CSV.

Usage:
    python rlbridge/scripts/rollout_bid_diagnosis.py \
        --baseline eval_move5_diag_baseline_n200_perdeal.csv \
        --rollout  eval_move5_diag_rollout_n200_perdeal.csv \
        [--bfull   eval_run12_iter49_bfull_n1000_bba_perdeal.csv]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict


def load_csv(path: str) -> dict[int, dict]:
    rows = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            idx = int(row['deal_idx'])
            rows[idx] = {
                'our_ns_contract': row['our_ns_contract'],
                'our_ns_score': float(row['our_ns_score']) if row['our_ns_score'] else None,
                'ben_ns_contract': row['ben_ns_contract'],
                'ben_ns_score': float(row['ben_ns_score']) if row['ben_ns_score'] else None,
                'imp_paired': float(row['imp_paired']) if row['imp_paired'] else None,
                'par_score': float(row['par_score']) if row.get('par_score') else None,
            }
    return rows


def contract_level(contract: str | None) -> str:
    """Return 'passed_out', 'partscore', 'game', or 'slam'."""
    if not contract or contract == 'passed_out':
        return 'passed_out'
    try:
        level = int(contract[0])
    except (ValueError, IndexError):
        return 'unknown'
    strain = contract[1] if len(contract) > 1 else '?'
    if level >= 6:
        return 'slam'
    if (strain == 'N' and level >= 3) or (strain in 'SH' and level >= 4) or (strain in 'DC' and level >= 5):
        return 'game'
    return 'partscore'


def mean_se(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float('nan'), float('nan')
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, float('nan')
    var = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, (var / n) ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--rollout', required=True)
    parser.add_argument('--bfull', default=None,
                        help='B-full perdeal CSV (no-rollout baseline vs BEN+BBA)')
    args = parser.parse_args()

    base = load_csv(args.baseline)
    roll = load_csv(args.rollout)
    bfull = load_csv(args.bfull) if args.bfull else {}

    common = sorted(set(base) & set(roll))
    print(f"Deals in both CSVs: {len(common)}")

    # ---------------------------------------------------------------
    # 1. Contract-change analysis
    # ---------------------------------------------------------------
    our_changed, our_same = [], []
    ben_changed_deals = []

    for idx in common:
        b, r = base[idx], roll[idx]
        b_imp = b['imp_paired']
        r_imp = r['imp_paired']
        if b_imp is None or r_imp is None:
            continue
        imp_delta = r_imp - b_imp

        if b['our_ns_contract'] != r['our_ns_contract']:
            our_changed.append((idx, b['our_ns_contract'], r['our_ns_contract'], b_imp, r_imp, imp_delta))
        else:
            our_same.append((idx, imp_delta))

        if b['ben_ns_contract'] != r['ben_ns_contract']:
            ben_changed_deals.append(idx)

    print(f"\n{'='*60}")
    print(f"  CONTRACT CHANGE ANALYSIS (nn_only BEN, n={len(common)})")
    print(f"{'='*60}")
    print(f"  Deals where OUR contract changed:  {len(our_changed):3d} ({100*len(our_changed)/len(common):.1f}%)")
    print(f"  Deals where BEN contract changed:  {len(ben_changed_deals):3d} ({100*len(ben_changed_deals)/len(common):.1f}%)")

    if our_same:
        deltas = [x[1] for x in our_same]
        m, se = mean_se(deltas)
        print(f"\n  Same-contract deals (n={len(our_same)}):")
        print(f"    IMP delta (rollout - baseline): {m:+.3f} ± {se:.3f}")

    if our_changed:
        deltas = [x[5] for x in our_changed]
        m, se = mean_se(deltas)
        print(f"\n  Changed-contract deals (n={len(our_changed)}):")
        print(f"    IMP delta (rollout - baseline): {m:+.3f} ± {se:.3f}")

        # Direction breakdown
        direction_counts: dict[str, list[float]] = defaultdict(list)
        for idx, b_contract, r_contract, b_imp, r_imp, imp_delta in our_changed:
            b_level = contract_level(b_contract)
            r_level = contract_level(r_contract)
            if b_level == r_level:
                direction = f'same-level ({b_level})'
            else:
                direction = f'{b_level}→{r_level}'
            direction_counts[direction].append(imp_delta)

        print(f"\n    Contract-change breakdown:")
        for direction, deltas in sorted(direction_counts.items(), key=lambda x: -len(x[1])):
            m2, se2 = mean_se(deltas)
            print(f"      {direction}: n={len(deltas)}, IMP delta={m2:+.3f} ± {se2:.3f}")

        # Show worst/best changed-contract deals
        our_changed_sorted = sorted(our_changed, key=lambda x: x[5])
        print(f"\n    10 worst changed-contract deals (rollout hurt most):")
        for idx, b_c, r_c, b_imp, r_imp, d in our_changed_sorted[:10]:
            print(f"      deal {idx:4d}: {b_c:8s} → {r_c:8s}  base_imp={b_imp:+.1f} roll_imp={r_imp:+.1f} Δ={d:+.1f}")
        print(f"\n    10 best changed-contract deals (rollout helped most):")
        for idx, b_c, r_c, b_imp, r_imp, d in our_changed_sorted[-10:][::-1]:
            print(f"      deal {idx:4d}: {b_c:8s} → {r_c:8s}  base_imp={b_imp:+.1f} roll_imp={r_imp:+.1f} Δ={d:+.1f}")

    # ---------------------------------------------------------------
    # 2. Cross-reference with B-full perdeal CSV
    # ---------------------------------------------------------------
    if bfull:
        changed_indices = set(x[0] for x in our_changed)
        same_indices = set(x[0] for x in our_same)

        bfull_changed, bfull_same = [], []
        for idx in common:
            if idx not in bfull:
                continue
            bf_imp = bfull[idx]['imp_paired']
            if bf_imp is None:
                continue
            if idx in changed_indices:
                bfull_changed.append(bf_imp)
            elif idx in same_indices:
                bfull_same.append(bf_imp)

        print(f"\n{'='*60}")
        print(f"  B-FULL CROSS-REFERENCE (n={len(bfull_changed)+len(bfull_same)} deals matched)")
        print(f"{'='*60}")
        print("  (B-full CSV = no-rollout baseline vs BEN+BBA; rollout not applied here)")

        if bfull_same:
            m, se = mean_se(bfull_same)
            print(f"\n  Deals where rollout kept same contract (n={len(bfull_same)}):")
            print(f"    B-full IMP (no-rollout baseline): {m:+.3f} ± {se:.3f}")

        if bfull_changed:
            m, se = mean_se(bfull_changed)
            print(f"\n  Deals where rollout changed contract (n={len(bfull_changed)}):")
            print(f"    B-full IMP (no-rollout baseline): {m:+.3f} ± {se:.3f}")

        if bfull_same and bfull_changed:
            m_c = sum(bfull_changed) / len(bfull_changed)
            m_s = sum(bfull_same) / len(bfull_same)
            print(f"\n  Delta (changed - same): {m_c - m_s:+.3f}")
            print("  Interpretation: if <0, deals where rollout fires are already harder in B-full")
            print("  (rollout selecting on already-difficult deals, not creating new difficulty)")

    # ---------------------------------------------------------------
    # 3. Overall IMP summary
    # ---------------------------------------------------------------
    all_base = [base[i]['imp_paired'] for i in common if base[i]['imp_paired'] is not None]
    all_roll = [roll[i]['imp_paired'] for i in common if roll[i]['imp_paired'] is not None]
    print(f"\n{'='*60}")
    print(f"  OVERALL (nn_only BEN, n={len(common)})")
    print(f"{'='*60}")
    if all_base:
        m, se = mean_se(all_base)
        print(f"  Baseline IMP: {m:+.3f} ± {se:.3f}")
    if all_roll:
        m, se = mean_se(all_roll)
        print(f"  Rollout  IMP: {m:+.3f} ± {se:.3f}")


if __name__ == '__main__':
    main()
