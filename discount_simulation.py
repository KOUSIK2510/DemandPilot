"""
DemandPilot – Stage 3: Discount Simulation
Usage:
    python discount_simulation.py <kaggle_csv>

Uses the HistGradientBoosting model from Stage 2 (re-trained here on the
same train split) to sweep discount from the 5th to the 95th percentile of
observed discounts in the training data, in steps of 2.5 pp.

Simulation is run separately for Normal and Festival sales_event.

Revenue index = predicted_units × (1 − discount/100)
  → proxy for revenue when base_price is normalised to 1.

Outputs
  discount_simulation.png  – line chart of revenue index vs discount
  discount_results.txt     – recommended discount and summary numbers

CAVEAT: Shows associations in past data, not proven cause-and-effect.
        Optimises revenue index (not profit – no cost data available).
        Results are simulated on public, likely-synthetic data.
"""

import sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── constants (must match Stage 2) ─────────────────────────────────────────
TRAIN_END    = pd.Timestamp('2025-06-30')
CAT_FEATURES = ['category', 'zone', 'brand_type', 'customer_gender',
                'sales_event', 'competition_intensity', 'inventory_pressure']
NUM_FEATURES = ['base_price', 'discount_percent', 'month', 'year',
                'customer_age', 'is_q4']
TARGET       = 'units_sold'

# ─── helpers ─────────────────────────────────────────────────────────────────

def load_and_engineer(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['order_date'])
    df = df.sort_values('order_date').reset_index(drop=True)
    df['month']  = df['order_date'].dt.month
    df['year']   = df['order_date'].dt.year
    df['is_q4']  = (df['month'] >= 10).astype(int)
    return df

def build_pipeline():
    ct = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_FEATURES),
    ], remainder='passthrough')
    return Pipeline([
        ('ct', ct),
        ('model', HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=42
        ))
    ])

def simulate_discounts(pipe, template_rows: pd.DataFrame,
                        disc_grid: np.ndarray) -> pd.DataFrame:
    """
    For each discount on the grid, copy the representative rows, override
    discount_percent, then predict units and compute revenue index.
    Returns a DataFrame with columns: discount_percent, pred_units, rev_index.
    """
    records = []
    for d in disc_grid:
        rows = template_rows.copy()
        rows['discount_percent'] = d
        pred = pipe.predict(rows[CAT_FEATURES + NUM_FEATURES])
        rev_idx = pred.mean() * (1 - d / 100)      # mean units × price-factor
        records.append({'discount_percent': d,
                        'pred_units':       pred.mean(),
                        'rev_index':        rev_idx})
    return pd.DataFrame(records)

# ─── main ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python discount_simulation.py <kaggle_csv>")
        sys.exit(1)

    df    = load_and_engineer(sys.argv[1])
    train = df[df['order_date'] <= TRAIN_END].copy()

    # Train model (same as Stage 2)
    pipe = build_pipeline()
    pipe.fit(train[CAT_FEATURES + NUM_FEATURES], train[TARGET])
    print("Model trained on training split (Jan 2023 – Jun 2025).")

    # Discount grid: 5th → 95th percentile, step 2.5
    low, high  = train['discount_percent'].quantile([0.05, 0.95])
    disc_grid  = np.arange(np.ceil(low / 2.5) * 2.5,
                            np.floor(high / 2.5) * 2.5 + 0.01, 2.5)
    print(f"Discount grid: {disc_grid[0]:.1f}% → {disc_grid[-1]:.1f}% (step 2.5 pp)")
    print(f"Current avg discount in train: {train['discount_percent'].mean():.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    summary_lines = [
        "DemandPilot – Stage 3 Discount Simulation",
        "=" * 60,
        f"Discount grid : {disc_grid[0]:.1f}% → {disc_grid[-1]:.1f}% (step 2.5 pp)",
        f"Avg discount in train data : {train['discount_percent'].mean():.2f}%",
        "",
    ]

    for idx, event in enumerate(['Normal', 'Festival']):
        event_rows = train[train['sales_event'] == event]
        # Build a representative set: median row per category×zone (Mode for cats)
        # We use the actual training rows for that event as templates
        template = event_rows.copy()

        sim = simulate_discounts(pipe, template, disc_grid)
        best_row = sim.loc[sim['rev_index'].idxmax()]

        avg_disc = event_rows['discount_percent'].mean()
        avg_row  = sim.iloc[(sim['discount_percent'] - avg_disc).abs().argsort().iloc[0]]
        pct_change = (best_row['rev_index'] - avg_row['rev_index']) / avg_row['rev_index'] * 100

        print(f"\n--- {event} ---")
        print(f"  Best discount  : {best_row['discount_percent']:.1f}%")
        print(f"  Revenue index  : {best_row['rev_index']:.2f}  vs current avg {avg_row['rev_index']:.2f}")
        print(f"  Predicted Δ    : {pct_change:+.1f}%")

        summary_lines += [
            f"Sales event: {event}",
            f"  Optimal discount : {best_row['discount_percent']:.1f}%",
            f"  Revenue index    : {best_row['rev_index']:.4f}",
            f"  Current avg disc : {avg_disc:.2f}%  (rev index ≈ {avg_row['rev_index']:.4f})",
            f"  Predicted change : {pct_change:+.1f}%",
            "",
        ]

        ax = axes[idx]
        ax.plot(sim['discount_percent'], sim['rev_index'],
                marker='o', markersize=4, color='steelblue' if event=='Normal' else 'darkorange')
        ax.axvline(best_row['discount_percent'], color='green', linestyle='--',
                   label=f"Optimal {best_row['discount_percent']:.1f}%")
        ax.axvline(avg_disc, color='red', linestyle=':', label=f"Current avg {avg_disc:.1f}%")
        ax.set_title(f"{event} – Revenue Index vs Discount")
        ax.set_xlabel("Discount (%)")
        ax.set_ylabel("Revenue Index (pred units × price factor)")
        ax.legend()
        ax.grid(alpha=0.3)

    summary_lines += [
        "CAVEATS:",
        "  • Shows associations in historical data, NOT proven cause-and-effect.",
        "  • Optimises revenue index (units × price factor), NOT profit.",
        "  • No cost data is available; this cannot account for margins.",
        "  • Results are simulated on public (likely synthetic) Kaggle data.",
    ]

    fig.suptitle("DemandPilot – Discount Simulation  [Simulated on public data]", y=1.01)
    plt.tight_layout()
    plt.savefig('discount_simulation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\nSaved → discount_simulation.png")

    with open('discount_results.txt', 'w') as f:
        f.write('\n'.join(summary_lines))
    print("Saved → discount_results.txt")

if __name__ == '__main__':
    main()
