"""
Multi-Seed Aggregation (STEP 3 + STEP 4)
=========================================
Reads per-seed ablation results and DM tests from artifacts/seed_*/
and produces confidence-interval tables for the final report.

STEP 3 — CI leaderboard:
  Mean ± std WRMSSE per model across seeds.
  Instability flag: std > 5% of mean.
  Per-level mean ± std for representative models.

STEP 4 — Seed-robust DM tests:
  Per-seed DM significance (α=0.05).
  Fraction of seeds where each pair is significant.
  Special flag for the sub-additivity claim
  (mamba_feat vs mamba_recon_feat_* variants, currently p≈0.06 single-seed).

Usage
-----
  uv run python scripts/aggregate_seeds.py
  uv run python scripts/aggregate_seeds.py --seeds 42 1 7
  uv run python scripts/aggregate_seeds.py --artifacts-dir artifacts --instability-threshold 0.05

Outputs
-------
  artifacts/multi_seed_leaderboard.csv / .md
  artifacts/multi_seed_level_wrmsse.csv / .md
  artifacts/multi_seed_dm_tests.csv / .md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPRESENTATIVE_MODELS = [
    'mamba_global',
    'mamba_feat',
    'mamba_recon_diff_mint_log',
    'mamba_recon_wrmsse',
    'mamba_recon_levelwise',
    'mamba_recon_projection_ols',
    'mamba_recon_erm',
    'mamba_recon_sharq_inspired',
    'mamba_recon_feat_wrmsse',
    'mamba_recon_feat_levelwise',
    'mamba_recon_feat_sharq_inspired',
]

SUBADDITIVITY_PAIRS = {
    ('mamba_feat', 'mamba_recon_feat_sharq_inspired'),
    ('mamba_recon_feat_levelwise', 'mamba_recon_levelwise'),
    ('mamba_recon_feat_sharq_inspired', 'mamba_recon_projection_ols'),
    ('mamba_feat', 'mamba_recon_feat_levelwise'),
    ('mamba_recon_feat_wrmsse', 'mamba_recon_levelwise'),
    ('mamba_recon_feat_levelwise', 'mamba_recon_projection_ols'),
    ('mamba_feat', 'mamba_recon_feat_wrmsse'),
    ('mamba_recon_feat_sharq_inspired', 'mamba_recon_levelwise'),
    ('mamba_recon_feat_wrmsse', 'mamba_recon_projection_ols'),
}


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_results(art_dir: Path, seeds: list[int]) -> pd.DataFrame:
    """Load mamba_ablation_results.csv for each seed into one DataFrame."""
    frames = []
    for seed in seeds:
        path = art_dir / f'seed_{seed}' / 'mamba_ablation_results.csv'
        if not path.exists():
            print(f"  WARNING: {path} not found — skipping seed {seed}", file=sys.stderr)
            continue
        df = pd.read_csv(path)
        df['seed'] = seed
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"No mamba_ablation_results.csv found for any seed in {art_dir}/seed_*/. "
            f"Run run_mamba_ablation.py --seed <N> for each seed first."
        )

    return pd.concat(frames, ignore_index=True)


def _load_dm_tests(art_dir: Path, seeds: list[int]) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        path = art_dir / f'seed_{seed}' / 'mamba_ablation_dm_tests.csv'
        if not path.exists():
            print(f"  WARNING: {path} not found — skipping DM for seed {seed}", file=sys.stderr)
            continue
        df = pd.read_csv(path)
        df['seed'] = seed
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(mean: float, std: float, decimals: int = 5) -> str:
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _canonical_pair(m1: str, m2: str) -> tuple:
    if m1 < m2:
        return (m1, m2)
    return (m2, m1)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — CI leaderboard
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_leaderboard(results_df: pd.DataFrame, instability_threshold: float = 0.05) -> pd.DataFrame:
    """Return one row per model with mean/std WRMSSE and instability flag."""
    rows = []
    for model, grp in results_df.groupby('model'):
        mean_w = grp['wrmsse'].mean()
        std_w = grp['wrmsse'].std(ddof=1) if len(grp) > 1 else float('nan')
        rel_std = (std_w / mean_w) if mean_w > 0 else float('nan')
        unstable = (rel_std > instability_threshold) if not np.isnan(rel_std) else False
        seeds_run = sorted(grp['seed'].tolist())

        rows.append({
            'model': model,
            'n_seeds': len(grp),
            'seeds': str(seeds_run),
            'mean_wrmsse': round(mean_w, 5),
            'std_wrmsse': round(std_w, 5) if not np.isnan(std_w) else float('nan'),
            'rel_std_pct': round(rel_std * 100, 2) if not np.isnan(rel_std) else float('nan'),
            'unstable': unstable,
            'wrmsse_ci': _fmt(mean_w, std_w if not np.isnan(std_w) else 0.0),
        })

    df = pd.DataFrame(rows).sort_values('mean_wrmsse')
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — per-level CI table
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_level_wrmsse(results_df: pd.DataFrame, representative_models: list) -> pd.DataFrame:
    """Return mean ± std per-level WRMSSE for each representative model."""
    level_cols = [c for c in results_df.columns if c.startswith('Level_')]
    level_cols = sorted(level_cols, key=lambda s: int(s.split('_')[1]))

    rows = []
    for model in representative_models:
        grp = results_df[results_df['model'] == model]
        if grp.empty:
            continue

        row = {'model': model, 'n_seeds': len(grp)}
        row['mean_wrmsse'] = round(grp['wrmsse'].mean(), 5)
        row['std_wrmsse'] = round(grp['wrmsse'].std(ddof=1), 5) if len(grp) > 1 else float('nan')

        for col in level_cols:
            m = grp[col].mean()
            s = grp[col].std(ddof=1) if len(grp) > 1 else float('nan')
            row[f'{col}_mean'] = round(m, 5)
            row[f'{col}_std'] = round(s, 5) if not np.isnan(s) else float('nan')

        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — seed-robust DM tests
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_dm_tests(dm_df: pd.DataFrame, subadditivity_pairs: set) -> pd.DataFrame:
    """
    For each (model_1, model_2) pair, compute:
      - mean DM stat, std DM stat across seeds
      - n_significant_seeds: count of seeds where p < 0.05
      - n_seeds total
      - consensus: 'model_1' / 'model_2' / 'neither' / 'mixed'
      - sub_additivity_claim: True if this pair is a sub-additivity check
    """
    rows = []
    for (m1, m2), grp in dm_df.groupby(['model_1', 'model_2']):
        n_seeds = len(grp)
        n_sig = int((grp['p_value'] < 0.05).sum())
        mean_dm = grp['DM_stat'].mean()
        std_dm = grp['DM_stat'].std(ddof=1) if n_seeds > 1 else float('nan')

        winners = []
        for _, row in grp.iterrows():
            if row['p_value'] >= 0.05:
                winners.append('neither')
            elif row['DM_stat'] > 0:
                winners.append(m2)
            else:
                winners.append(m1)

        if len(set(winners)) == 1:
            consensus = winners[0]
        else:
            consensus = 'mixed'

        canon_pair = _canonical_pair(m1, m2)
        is_subadditivity = canon_pair in subadditivity_pairs

        rows.append({
            'model_1': m1,
            'model_2': m2,
            'n_seeds': n_seeds,
            'n_significant': n_sig,
            'frac_significant': round(n_sig / n_seeds, 2),
            'mean_DM_stat': round(mean_dm, 4),
            'std_DM_stat': round(std_dm, 4) if not np.isnan(std_dm) else float('nan'),
            'consensus': consensus,
            'sub_additivity_flag': is_subadditivity,
        })

    df = pd.DataFrame(rows).sort_values(['sub_additivity_flag', 'frac_significant'], ascending=[False, False])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Markdown rendering
# ─────────────────────────────────────────────────────────────────────────────

def _leaderboard_md(lb_df: pd.DataFrame, seeds: list) -> str:
    lines = [
        '# Multi-Seed WRMSSE Leaderboard',
        '',
        f'Seeds: {seeds}  |  Instability flag: std/mean > 5%',
        '',
        '| Model | N seeds | mean WRMSSE | std | Rel std% | Unstable? |',
        '|:------|--------:|------------:|----:|---------:|:---------:|',
    ]

    for _, r in lb_df.iterrows():
        std_s = f"{r['std_wrmsse']:.5f}" if not np.isnan(r['std_wrmsse']) else '—'
        rsd_s = f"{r['rel_std_pct']:.1f}" if not np.isnan(r['rel_std_pct']) else '—'
        flag = '⚠️' if r['unstable'] else ''
        lines.append(f"| {r['model']} | {r['n_seeds']} | {r['mean_wrmsse']:.5f} | {std_s} | {rsd_s} | {flag} |")

    return '\n'.join(lines)


def _dm_md(dm_df: pd.DataFrame) -> str:
    lines = [
        '# Multi-Seed DM Test Summary',
        '',
        'frac_sig = fraction of seeds where p < 0.05  |  consensus = winner if all seeds agree',
        'sub_add_flag = sub-additivity claim pair (see Discussion §10.4)',
        '',
        '| model_1 | model_2 | n_seeds | n_sig | frac_sig | mean DM | std DM | consensus | sub_add? |',
        '|:--------|:--------|--------:|------:|---------:|--------:|-------:|:----------|:---------|',
    ]

    for _, r in dm_df.iterrows():
        std_s = f"{r['std_DM_stat']:.4f}" if not np.isnan(r['std_DM_stat']) else '—'
        flag = '✓' if r['sub_additivity_flag'] else ''
        lines.append(
            f"| {r['model_1']} | {r['model_2']} | {r['n_seeds']} | {r['n_significant']} | "
            f"{r['frac_significant']:.2f} | {r['mean_DM_stat']:.4f} | {std_s} | {r['consensus']} | {flag} |"
        )

    return '\n'.join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 1, 7],
                         help='Seeds to aggregate (default: 42 1 7)')
    parser.add_argument('--artifacts-dir', default='artifacts',
                         help='Base artifacts directory (default: artifacts)')
    parser.add_argument('--instability-threshold', type=float, default=0.05,
                         help='Rel-std threshold for instability flag (default: 0.05 = 5%%)')
    args = parser.parse_args()

    art = Path(args.artifacts_dir)
    print(f"Aggregating seeds {args.seeds} from {art}/seed_*/")

    results_df = _load_results(art, args.seeds)
    dm_df = _load_dm_tests(art, args.seeds)

    n_seeds_found = results_df['seed'].nunique()
    print(f"  Found results for {n_seeds_found} seed(s): {sorted(results_df['seed'].unique())}")

    # STEP 3: CI leaderboard
    lb_df = aggregate_leaderboard(results_df, args.instability_threshold)
    lb_path_csv = art / 'multi_seed_leaderboard.csv'
    lb_path_md = art / 'multi_seed_leaderboard.md'
    lb_df.to_csv(lb_path_csv, index=False)
    with open(lb_path_md, 'w') as f:
        f.write(_leaderboard_md(lb_df, sorted(results_df['seed'].unique())) + '\n')
    print(f"  Leaderboard → {lb_path_csv}")

    level_df = aggregate_level_wrmsse(results_df, REPRESENTATIVE_MODELS)
    lv_path_csv = art / 'multi_seed_level_wrmsse.csv'
    level_df.to_csv(lv_path_csv, index=False)
    print(f"  Per-level table → {lv_path_csv}")

    # STEP 4: seed-robust DM tests
    if dm_df.empty:
        print("  No DM data found — skipping STEP 4.")
    else:
        dm_agg = aggregate_dm_tests(dm_df, SUBADDITIVITY_PAIRS)
        dm_path_csv = art / 'multi_seed_dm_tests.csv'
        dm_path_md = art / 'multi_seed_dm_tests.md'
        dm_agg.to_csv(dm_path_csv, index=False)
        with open(dm_path_md, 'w') as f:
            f.write(_dm_md(dm_agg) + '\n')
        print(f"  DM aggregate → {dm_path_csv}")

        sa_rows = dm_agg[dm_agg['sub_additivity_flag']]
        print("\n  Sub-additivity claim check (mamba_feat vs feat+recon variants):")
        for _, r in sa_rows.iterrows():
            status = f"HOLDS in {r['n_significant']}/{r['n_seeds']} seeds (consensus={r['consensus']})"
            print(f"    {r['model_1']} vs {r['model_2']}: frac_sig={r['frac_significant']:.2f} → {status}")

        n_sa_sig = (sa_rows['frac_significant'] >= 0.67).sum()
        if len(sa_rows) == 0:
            print("    (no sub-additivity pairs found in DM data)")
        elif n_sa_sig >= len(sa_rows) * 0.5:
            print("  → Sub-additivity is ROBUST: majority of pairs significant in ≥2/3 seeds.")
            print("    Keep the CLAIM language in Discussion §10.4.")
        else:
            print("  → Sub-additivity is WEAK: < half of pairs significant in ≥2/3 seeds.")
            print("    Soften to OBSERVATION in Discussion §10.4.")

    print("\n  === Multi-seed leaderboard ===")
    print(lb_df[['model', 'mean_wrmsse', 'std_wrmsse', 'rel_std_pct', 'unstable']].to_string(index=False))

    unstable = lb_df[lb_df['unstable']]
    if not unstable.empty:
        print(f"\n  ⚠  Unstable models (rel_std > {args.instability_threshold * 100:.0f}%):")
        for _, r in unstable.iterrows():
            print(f"    {r['model']}: rel_std={r['rel_std_pct']:.1f}%")

    print("\nDone.")


if __name__ == '__main__':
    main()
