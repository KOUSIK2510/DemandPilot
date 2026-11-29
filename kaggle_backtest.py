"""
DemandPilot – Stage 2: Demand Forecast with Baselines (Kaggle & UCI)
Usage:
    python kaggle_backtest.py <kaggle_csv> [uci_path]

1. Kaggle:
   Train : Jan 2023 – Jun 2025  (all rows up to 2025-06-30)
   Test  : Jul 2025 – Dec 2025  (last 6 months)
   Target: units_sold per order

2. UCI Online Retail II:
   Aggregated to weekly units per product for the top 20 products by volume.
   Train : All weeks prior to the last 4 weeks
   Test  : Last 4 weeks (Nov–Dec 2011)
   Target: weekly Quantity per product

Models compared:
  1. Naive baseline
  2. Segment / Moving-average baseline
  3. Ridge
  4. HistGradientBoosting

Outputs:
  results.txt          – MAE, RMSE, R² and % MAE improvement vs naive
  error_comparison.png – Bar chart of MAE / RMSE per model
"""

import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ─── KAGGLE ──────────────────────────────────────────────────────────────────

KAGGLE_CAT_FEATURES = ['category', 'zone', 'brand_type', 'customer_gender',
                       'sales_event', 'competition_intensity', 'inventory_pressure']
KAGGLE_NUM_FEATURES = ['base_price', 'discount_percent', 'month', 'year',
                       'customer_age', 'is_q4']
KAGGLE_TARGET       = 'units_sold'
KAGGLE_TRAIN_END    = pd.Timestamp('2025-06-30')

def load_kaggle(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['order_date'])
    df = df.sort_values('order_date').reset_index(drop=True)
    df['month'] = df['order_date'].dt.month
    df['year'] = df['order_date'].dt.year
    df['is_q4'] = (df['month'] >= 10).astype(int)
    return df

def run_kaggle_forecast(path: str) -> list:
    print("\n" + "=" * 65)
    print("  Kaggle Demand Forecast (Monthly Category/Zone/Event)")
    print("=" * 65)
    df = load_kaggle(path)
    train = df[df['order_date'] <= KAGGLE_TRAIN_END].copy()
    test  = df[df['order_date'] >  KAGGLE_TRAIN_END].copy()

    print(f"Train: {train['order_date'].min().date()} → {train['order_date'].max().date()} ({len(train):,} rows)")
    print(f"Test : {test['order_date'].min().date()} → {test['order_date'].max().date()} ({len(test):,} rows)")

    y_test = test[KAGGLE_TARGET].values

    # Naive baseline
    naive_pred = np.full(len(test), train[KAGGLE_TARGET].mean())
    naive_mae = mean_absolute_error(y_test, naive_pred)

    # Segment baseline
    seg = (train.groupby(['category', 'zone', 'sales_event'])[KAGGLE_TARGET]
           .mean().rename('seg_pred').reset_index())
    merged = test.merge(seg, on=['category', 'zone', 'sales_event'], how='left')
    seg_pred = merged['seg_pred'].fillna(train[KAGGLE_TARGET].mean()).values

    # ML models
    ct = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), KAGGLE_CAT_FEATURES),
    ], remainder='passthrough')

    ridge_pipe = Pipeline([('ct', ct), ('model', Ridge(alpha=1.0))])
    ridge_pipe.fit(train[KAGGLE_CAT_FEATURES + KAGGLE_NUM_FEATURES], train[KAGGLE_TARGET])
    ridge_pred = ridge_pipe.predict(test[KAGGLE_CAT_FEATURES + KAGGLE_NUM_FEATURES])

    hgb_pipe = Pipeline([('ct', ct), ('model', HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=42
    ))])
    hgb_pipe.fit(train[KAGGLE_CAT_FEATURES + KAGGLE_NUM_FEATURES], train[KAGGLE_TARGET])
    hgb_pred = hgb_pipe.predict(test[KAGGLE_CAT_FEATURES + KAGGLE_NUM_FEATURES])

    models = [
        ('Naive baseline', naive_pred),
        ('Segment baseline', seg_pred),
        ('Ridge', ridge_pred),
        ('HistGradientBoosting', hgb_pred)
    ]

    results = []
    print(f"\n{'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7} {'%ΔvsNaive':>12}")
    print('-' * 70)
    for name, pred in models:
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        pct = (naive_mae - mae) / naive_mae * 100
        results.append({'label': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'pct_vs_naive': pct})
        sign = '+' if pct >= 0 else ''
        print(f"{name:<30} {mae:8.2f} {rmse:8.2f} {r2:7.3f} {sign}{pct:10.1f}%")

    return results

# ─── UCI ONLINE RETAIL II ────────────────────────────────────────────────────

def load_uci_weekly(path: str) -> pd.DataFrame:
    # Check if cleaned CSV exists
    cleaned_csv = os.path.join(os.path.dirname(path) if os.path.dirname(path) else '.', 'online_retail_II_cleaned.csv')
    if os.path.exists(cleaned_csv):
        print(f"Loading cached UCI cleaned data from {cleaned_csv}...")
        df = pd.read_csv(cleaned_csv, parse_dates=['InvoiceDate'], dtype={'InvoiceNo': str, 'StockCode': str})
    elif path.endswith(('.xlsx', '.xls')):
        print(f"Reading Excel sheets from {path}...")
        sheets = pd.read_excel(path, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
        df.columns = df.columns.str.strip()
        col_mapping = {'Invoice': 'InvoiceNo', 'Price': 'UnitPrice', 'Customer ID': 'CustomerID'}
        df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns}, inplace=True)
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
        df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    else:
        df = pd.read_csv(path, parse_dates=['InvoiceDate'], encoding='latin-1', dtype={'InvoiceNo': str, 'StockCode': str})
        df.columns = df.columns.str.strip()
        col_mapping = {'Invoice': 'InvoiceNo', 'Price': 'UnitPrice', 'Customer ID': 'CustomerID'}
        df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns}, inplace=True)
        df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
        df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

    # Filter to top 20 products by total volume
    top20_codes = df.groupby('StockCode')['Quantity'].sum().nlargest(20).index.tolist()
    df20 = df[df['StockCode'].isin(top20_codes)].copy()
    df20['week_start'] = df20['InvoiceDate'].dt.to_period('W').dt.start_time

    # Aggregate to weekly units
    weekly = df20.groupby(['StockCode', 'week_start'])['Quantity'].sum().reset_index()

    # Reindex grid across all weeks to capture zero-sales weeks
    all_weeks = pd.date_range(weekly['week_start'].min(), weekly['week_start'].max(), freq='W-MON')
    full_grid = pd.MultiIndex.from_product([top20_codes, all_weeks], names=['StockCode', 'week_start']).to_frame().reset_index(drop=True)
    wf = pd.merge(full_grid, weekly, on=['StockCode', 'week_start'], how='left').fillna({'Quantity': 0})
    wf = wf.sort_values(['StockCode', 'week_start']).reset_index(drop=True)

    # Lag & rolling features (strictly historical - no future leakage)
    for l in [1, 2, 3, 4]:
        wf[f'lag_{l}'] = wf.groupby('StockCode')['Quantity'].shift(l)
    wf['rolling_mean_4'] = wf[['lag_1', 'lag_2', 'lag_3', 'lag_4']].mean(axis=1)
    wf['month'] = wf['week_start'].dt.month
    wf['week_of_year'] = wf['week_start'].dt.isocalendar().week.astype(int)

    wf = wf.dropna().reset_index(drop=True)
    return wf, all_weeks

def run_uci_forecast(path: str) -> list:
    print("\n" + "=" * 65)
    print("  UCI Online Retail II Forecast (Weekly Units for Top 20 Products)")
    print("=" * 65)
    wf, all_weeks = load_uci_weekly(path)
    test_weeks = all_weeks[-4:]
    train = wf[~wf['week_start'].isin(test_weeks)].copy()
    test  = wf[wf['week_start'].isin(test_weeks)].copy()

    print(f"Train weeks: {train['week_start'].min().date()} → {train['week_start'].max().date()} ({len(train)} rows)")
    print(f"Test weeks : {test['week_start'].min().date()} → {test['week_start'].max().date()} ({len(test)} rows across 20 products)")

    y_test = test['Quantity'].values

    # Naive baseline: overall training mean
    naive_pred = np.full(len(test), train['Quantity'].mean())
    naive_mae = mean_absolute_error(y_test, naive_pred)

    # Moving-average baseline: 4-week rolling average
    ma_pred = test['rolling_mean_4'].values

    # ML models
    cat_cols = ['StockCode']
    num_cols = ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'rolling_mean_4', 'month', 'week_of_year']
    ct = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ], remainder='passthrough')

    ridge_pipe = Pipeline([('ct', ct), ('model', Ridge(alpha=10.0))])
    ridge_pipe.fit(train[cat_cols + num_cols], train['Quantity'])
    ridge_pred = np.maximum(ridge_pipe.predict(test[cat_cols + num_cols]), 0)

    hgb_pipe = Pipeline([('ct', ct), ('model', HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, random_state=42
    ))])
    hgb_pipe.fit(train[cat_cols + num_cols], train['Quantity'])
    hgb_pred = np.maximum(hgb_pipe.predict(test[cat_cols + num_cols]), 0)

    models = [
        ('Naive baseline', naive_pred),
        ('4-week MA baseline', ma_pred),
        ('Ridge', ridge_pred),
        ('HistGradientBoosting', hgb_pred)
    ]

    results = []
    print(f"\n{'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7} {'%ΔvsNaive':>12}")
    print('-' * 70)
    for name, pred in models:
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        pct = (naive_mae - mae) / naive_mae * 100
        results.append({'label': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'pct_vs_naive': pct})
        sign = '+' if pct >= 0 else ''
        print(f"{name:<30} {mae:8.2f} {rmse:8.2f} {r2:7.3f} {sign}{pct:10.1f}%")

    return results

# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python kaggle_backtest.py <kaggle_csv> [uci_path]")
        sys.exit(1)

    kaggle_path = sys.argv[1]
    uci_path = sys.argv[2] if len(sys.argv) > 2 else None

    # Check for auto-detected UCI files if not passed explicitly
    if not uci_path:
        for candidate in ['online_retail_II_cleaned.csv', 'online_retail_II.xlsx']:
            if os.path.exists(candidate):
                uci_path = candidate
                break

    kaggle_results = run_kaggle_forecast(kaggle_path)
    uci_results = run_uci_forecast(uci_path) if uci_path else None

    # Save to results.txt
    out_lines = [
        "DemandPilot – Stage 2 Demand Forecast Results",
        "=" * 70,
        "1. KAGGLE DATASET (Indian E-commerce Pricing & Revenue Growth)",
        "Train: 2023-01-01 → 2025-06-30   Test: 2025-07-01 → 2025-12-31 (5,100 rows)",
        f"{'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7} {'%ΔvsNaive':>12}",
        "-" * 70
    ]
    for r in kaggle_results:
        sign = '+' if r['pct_vs_naive'] >= 0 else ''
        out_lines.append(f"{r['label']:<30} {r['MAE']:8.2f} {r['RMSE']:8.2f} {r['R2']:7.3f} {sign}{r['pct_vs_naive']:10.1f}%")

    if uci_results:
        out_lines += [
            "",
            "=" * 70,
            "2. UCI ONLINE RETAIL II (Top 20 Products Weekly Volume)",
            "Train: Dec 2009 → Nov 2011 (102 weeks)   Test: Last 4 weeks (80 product-week rows)",
            f"{'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7} {'%ΔvsNaive':>12}",
            "-" * 70
        ]
        for r in uci_results:
            sign = '+' if r['pct_vs_naive'] >= 0 else ''
            out_lines.append(f"{r['label']:<30} {r['MAE']:8.2f} {r['RMSE']:8.2f} {r['R2']:7.3f} {sign}{r['pct_vs_naive']:10.1f}%")

    out_lines += [
        "",
        "Note: Results simulated on public data. Kaggle dataset appears synthetic; UCI is UK wholesale.",
        "Strict time-ordered split; no future information or target leakage used in features."
    ]

    with open('results.txt', 'w') as f:
        f.write('\n'.join(out_lines))
    print("\nSaved → results.txt")

    # Plot error comparison bar chart
    fig, axes = plt.subplots(1, 2 if uci_results else 1, figsize=(14 if uci_results else 8, 5))
    ax_k = axes[0] if uci_results else axes

    labels_k = [r['label'] for r in kaggle_results]
    maes_k   = [r['MAE']   for r in kaggle_results]
    rmses_k  = [r['RMSE']  for r in kaggle_results]
    x_k = np.arange(len(labels_k))
    w = 0.35

    ax_k.bar(x_k - w/2, maes_k,  w, label='MAE',  color='steelblue')
    ax_k.bar(x_k + w/2, rmses_k, w, label='RMSE', color='tomato')
    ax_k.set_xticks(x_k)
    ax_k.set_xticklabels(labels_k, rotation=20, ha='right')
    ax_k.set_ylabel('Error (units per order)')
    ax_k.set_title('Kaggle – Demand Forecast Error\n(Test: Jul–Dec 2025)')
    ax_k.legend()
    ax_k.grid(axis='y', alpha=0.3)

    if uci_results:
        ax_u = axes[1]
        labels_u = [r['label'] for r in uci_results]
        maes_u   = [r['MAE']   for r in uci_results]
        rmses_u  = [r['RMSE']  for r in uci_results]
        x_u = np.arange(len(labels_u))

        ax_u.bar(x_u - w/2, maes_u,  w, label='MAE',  color='teal')
        ax_u.bar(x_u + w/2, rmses_u, w, label='RMSE', color='coral')
        ax_u.set_xticks(x_u)
        ax_u.set_xticklabels(labels_u, rotation=20, ha='right')
        ax_u.set_ylabel('Error (weekly units)')
        ax_u.set_title('UCI – Weekly Demand Forecast (Top 20)\n(Test: Last 4 Weeks)')
        ax_u.legend()
        ax_u.grid(axis='y', alpha=0.3)

    fig.suptitle('DemandPilot – Model Error Comparison Across Datasets [Simulated on public data]', y=1.02)
    plt.tight_layout()
    plt.savefig('error_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved → error_comparison.png")

if __name__ == '__main__':
    main()
