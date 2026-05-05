#!/usr/bin/env python3
"""IMP attribution analyzer — Phase 1 of the IMP attribution diagnostic.

Loads the per-deal CSV produced by `evaluate_vs_ben.py --dump-per-deal` and
decomposes the paired-IMP gap into:

  - matched-contract vs mismatched-contract (pure-play vs bid+play)
  - by contract level (partscore / game / slam)
  - by strain (NT / major / minor)
  - by who declared at each table (we-decl-both / ben-decl-both / mixed)

Output: one decision-relevant table per cut. The "fraction_of_total" column is
each cell's contribution to the overall gap, as a share of the total IMP sum.

Usage:
    python rlbridge/scripts/imp_attribution.py PATH.csv
"""

import argparse
import csv
import math
import sys
from collections import defaultdict


def parse_contract(s):
    """Parse a contract string like '3NS', '4HXE', '6SXXN'.

    Returns (level:int, strain:str in {C,D,H,S,N}, doubling:str in {'','X','XX'},
            declarer:str in {N,E,S,W}) or None for passed_out / empty.
    """
    if not s or s == 'passed_out':
        return None
    level = int(s[0])
    strain = s[1]
    rest = s[2:]
    doubling = ''
    while rest and rest[0] == 'X':
        doubling += 'X'
        rest = rest[1:]
    declarer = rest if rest in ('N', 'E', 'S', 'W') else None
    if declarer is None:
        return None
    return level, strain, doubling, declarer


def contract_level_class(level, strain):
    """partscore / game / slam, ignoring doubled-partscore→game upgrade."""
    if level >= 6:
        return 'slam'
    if (level == 3 and strain == 'N') \
       or (level == 4 and strain in ('H', 'S')) \
       or (level == 5 and strain in ('C', 'D')):
        return 'game'
    return 'partscore'


def strain_class(strain):
    if strain == 'N':
        return 'NT'
    if strain in ('H', 'S'):
        return 'major'
    return 'minor'


def declarer_match_class(our_decl, ben_decl):
    """Who declared at each table?

    At our table we play NS, so declarer in {N,S} = we declared.
    At BEN's table BEN plays NS, so declarer in {E,W} = we declared.
    """
    if our_decl is None or ben_decl is None:
        return 'one_passed'
    we_at_our = our_decl in ('N', 'S')
    we_at_ben = ben_decl in ('E', 'W')
    if we_at_our and we_at_ben:
        return 'we-decl-both'
    if (not we_at_our) and (not we_at_ben):
        return 'ben-decl-both'
    return 'mixed'


def load_rows(path):
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            r = {
                'deal_idx': int(row['deal_idx']),
                'our_ns_contract': row['our_ns_contract'] or None,
                'our_ns_score': int(row['our_ns_score']) if row['our_ns_score'] else None,
                'ben_ns_contract': row['ben_ns_contract'] or None,
                'ben_ns_score': int(row['ben_ns_score']) if row['ben_ns_score'] else None,
                'imp_paired': int(row['imp_paired']) if row['imp_paired'] else None,
                'par_score': int(row['par_score']) if row['par_score'] else None,
            }
            rows.append(r)
    return rows


def aggregate(rows, key_fn):
    """Group rows by key_fn(row); return dict cell -> list[imp]."""
    g = defaultdict(list)
    for r in rows:
        if r['imp_paired'] is None:
            continue
        cell = key_fn(r)
        if cell is None:
            continue
        g[cell].append(r['imp_paired'])
    return g


def fmt_table(title, groups, total_imp_sum, ordered_cells=None):
    cells = list(groups.keys())
    if ordered_cells:
        cells = [c for c in ordered_cells if c in groups] + \
                [c for c in cells if c not in ordered_cells]
    header = f"{'cell':<16} {'n':>5}  {'mean_imp':>9}  {'se':>6}  {'frac_total':>10}"
    print(f"\n--- {title} ---")
    print(header)
    print('-' * len(header))
    for c in cells:
        imps = groups[c]
        n = len(imps)
        mean = sum(imps) / n if n else 0.0
        if n > 1:
            var = sum((x - mean) ** 2 for x in imps) / (n - 1)
            se = math.sqrt(var / n)
        else:
            se = float('nan')
        cell_sum = sum(imps)
        frac = (cell_sum / total_imp_sum) if total_imp_sum else float('nan')
        print(f"{str(c):<16} {n:>5}  {mean:>+9.3f}  {se:>6.3f}  {frac:>+10.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', help='Per-deal CSV from evaluate_vs_ben.py --dump-per-deal')
    args = ap.parse_args()

    rows = load_rows(args.csv)
    n_total = len(rows)
    paired = [r for r in rows if r['imp_paired'] is not None]
    n_paired = len(paired)
    imps_paired = [r['imp_paired'] for r in paired]
    total_imp_sum = sum(imps_paired)
    mean_imp = total_imp_sum / n_paired if n_paired else float('nan')
    if n_paired > 1:
        var = sum((x - mean_imp) ** 2 for x in imps_paired) / (n_paired - 1)
        se_imp = math.sqrt(var / n_paired)
    else:
        se_imp = float('nan')

    print(f"\n{'=' * 70}")
    print(f"  IMP attribution: {args.csv}")
    print(f"{'=' * 70}")
    print(f"  rows: {n_total}, paired: {n_paired}, "
          f"mean IMP: {mean_imp:+.3f} (SE {se_imp:.3f}, "
          f"95% CI [{mean_imp - 1.96*se_imp:+.2f}, {mean_imp + 1.96*se_imp:+.2f}])")

    # Cut 1: matched vs mismatched contract
    def match_key(r):
        oc, bc = r['our_ns_contract'], r['ben_ns_contract']
        if oc is None or bc is None:
            return 'one_passed'
        return 'match' if oc == bc else 'mismatch'
    g_match = aggregate(paired, match_key)
    fmt_table('matched vs mismatched contract', g_match, total_imp_sum,
              ordered_cells=['match', 'mismatch', 'one_passed'])

    # Cut 2: contract level (partscore/game/slam) — on our_ns side
    def level_key(r):
        c = parse_contract(r['our_ns_contract'])
        if c is None:
            return None
        return contract_level_class(c[0], c[1])
    g_lvl = aggregate(paired, level_key)
    fmt_table('our-table contract level', g_lvl, total_imp_sum,
              ordered_cells=['partscore', 'game', 'slam'])

    # Cut 3: strain (NT/major/minor) — on our_ns side
    def strain_key(r):
        c = parse_contract(r['our_ns_contract'])
        if c is None:
            return None
        return strain_class(c[1])
    g_strain = aggregate(paired, strain_key)
    fmt_table('our-table strain', g_strain, total_imp_sum,
              ordered_cells=['NT', 'major', 'minor'])

    # Cut 4: declarer match (we-decl-both / ben-decl-both / mixed)
    def decl_key(r):
        oc = parse_contract(r['our_ns_contract'])
        bc = parse_contract(r['ben_ns_contract'])
        our_decl = oc[3] if oc else None
        ben_decl = bc[3] if bc else None
        return declarer_match_class(our_decl, ben_decl)
    g_decl = aggregate(paired, decl_key)
    fmt_table('declarer match (across both tables)', g_decl, total_imp_sum,
              ordered_cells=['we-decl-both', 'ben-decl-both', 'mixed', 'one_passed'])

    # Cut 5: contract level on matched-contract deals only (pure-play attribution)
    matched = [r for r in paired if match_key(r) == 'match']
    if matched:
        match_imp_sum = sum(r['imp_paired'] for r in matched)
        g_lvl_m = aggregate(matched, level_key)
        fmt_table('match_contract=True: by contract level', g_lvl_m, match_imp_sum,
                  ordered_cells=['partscore', 'game', 'slam'])
        g_strain_m = aggregate(matched, strain_key)
        fmt_table('match_contract=True: by strain', g_strain_m, match_imp_sum,
                  ordered_cells=['NT', 'major', 'minor'])
        g_decl_m = aggregate(matched, decl_key)
        fmt_table('match_contract=True: by declarer', g_decl_m, match_imp_sum,
                  ordered_cells=['we-decl-both', 'ben-decl-both', 'mixed'])

    # Cross-check: weighted sum of match/mismatch sub-means
    if 'match' in g_match and 'mismatch' in g_match:
        m_n, m_sum = len(g_match['match']), sum(g_match['match'])
        x_n, x_sum = len(g_match['mismatch']), sum(g_match['mismatch'])
        derived = (m_sum + x_sum) / (m_n + x_n)
        print(f"\n  cross-check: weighted sum of match/mismatch sub-means = "
              f"{derived:+.3f} (vs overall {mean_imp:+.3f})")

    # PAR-anchored deltas, if available
    par_rows = [r for r in paired if r['par_score'] is not None]
    if par_rows:
        # Use simple integer-IMP-vs-par via the same compare.get_imps semantics
        # used in evaluate_vs_ben.py (compute_reward returns the IMP value).
        try:
            sys.path.insert(0, '.')
            sys.path.insert(0, 'src')
            from rlbridge.training.reward import compute_reward
            us_par_imps = [compute_reward(r['our_ns_score'], r['par_score'])[0]
                           for r in par_rows if r['our_ns_score'] is not None]
            ben_par_imps = [compute_reward(r['ben_ns_score'], r['par_score'])[0]
                            for r in par_rows if r['ben_ns_score'] is not None]
            if us_par_imps:
                m = sum(us_par_imps) / len(us_par_imps)
                print(f"\n  Our NN vs PAR: {m:+.3f} IMP/deal ({len(us_par_imps)} deals)")
            if ben_par_imps:
                m = sum(ben_par_imps) / len(ben_par_imps)
                print(f"  BEN vs PAR:    {m:+.3f} IMP/deal ({len(ben_par_imps)} deals)")
        except ImportError:
            print("  (skipping PAR analysis — rlbridge.training.reward not importable)")

    print()


if __name__ == '__main__':
    main()
