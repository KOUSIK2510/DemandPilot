"""
DemandPilot – Stage 4: Stock Suggestion (Kaggle & UCI)
Usage:
    python stock_suggestion.py <kaggle_csv> [uci_path]

Stock recommendation formula:
    stock = forecast × (1 + buffer)
    where buffer = 80th percentile of past % under-forecasts on a validation window

1. Kaggle:
   - Monthly category-by-zone aggregation
   - Validation window : Jan 2023 – Jun 2024
   - Train split        : Jan 2023 – Jun 2025
   - Test split         : Jul 2025 – Dec 2025

2. UCI Online Retail II:
   - Weekly per-product aggregation for top 20 products
   - Validation window : 12 weeks before the test period
   - Test split         : Last 4 weeks

Metrics evaluated on test period:
  - Stockout rate : fraction of periods where stock < actual demand
  - Lost sales %  : total unmet demand / total demand
  - Excess stock %: total unsold units / total demand

Outputs:
  stock_results.txt
"""

import sys, os, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ─── COMMON METRICS EVALUATOR ────────────────────────────────────────────────

def evaluate_stock(actual, stock):
    actual = np.array(actual, dtype=float)
    stock  = np.array(stock,  dtype=float)
    shortfall = np.maximum(actual - stock, 0)
    excess    = np.maximum(stock - actual, 0)
    stockout_rate = (shortfall > 0).mean()
    total_demand = actual.sum() if actual.sum() > 0 else 1e-9
    lost_sales_pct = shortfall.sum() / total_demand * 100
    excess_pct     = excess.sum()    / total_demand * 100
    return stockout_rate, lost_sales_pct, excess_pct

def compute_buffer(val_df, pred_col='pred', actual_col='units_sold'):
    under = val_df[val_df[pred_col] < val_df[actual_col]].copy()
    if len(under) == 0:
        return 0.0
    pct_under = (under[actual_col] - under[pred_col]) / (under[pred_col] + 1e-5)
    return float(np.percentile(pct_under, 80))

# ─── 1. KAGGLE MONTHLY CATEGORY-BY-ZONE ──────────────────────────────────────

KAGGLE_VAL_END   = pd.Timestamp('2024-06-30')
KAGGLE_TRAIN_END = pd.Timestamp('2025-06-30')
KAGGLE_CAT_COLS  = ['category', 'zone', 'brand_type', 'customer_gender',
                    'sales_event', 'competition_intensity', 'inventory_pressure']
KAGGLE_NUM_COLS  = ['base_price', 'discount_percent', 'month', 'year',
                    'customer_age', 'is_q4']
KAGGLE_TARGET    = 'units_sold'

def run_kaggle_stock(path: str):
    print("\n" + "=" * 65)
    print("  Kaggle Stock Recommendation (Monthly Category×Zone)")
    print("=" * 65)
    df = pd.read_csv(path, parse_dates=['order_date'])
    df = df.sort_values('order_date').reset_index(drop=True)
    df['month']  = df['order_date'].dt.month
    df['year']   = df['order_date'].dt.year
    df['is_q4']  = (df['month'] >= 10).astype(int)
    df['period'] = df['order_date'].dt.to_period('M')

    val_df   = df[df['order_date'] <= KAGGLE_VAL_END].copy()
    train_df = df[df['order_date'] <= KAGGLE_TRAIN_END].copy()
    test_df  = df[df['order_date'] >  KAGGLE_TRAIN_END].copy()

    ct = ColumnTransformer([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), KAGGLE_CAT_COLS),
    ], remainder='passthrough')
    pipe = Pipeline([('ct', ct), ('model', HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=42
    ))])
    pipe.fit(train_df[KAGGLE_CAT_COLS + KAGGLE_NUM_COLS], train_df[KAGGLE_TARGET])

    # Predict on validation window and aggregate to monthly per cat×zone
    val_df['pred'] = pipe.predict(val_df[KAGGLE_CAT_COLS + KAGGLE_NUM_COLS])
    val_agg = val_df.groupby(['period', 'category', 'zone']).agg(
        units_sold=('units_sold', 'sum'), pred=('pred', 'sum')
    ).reset_index()
    hgb_buffer = compute_buffer(val_agg)

    # Naive baseline on validation window (3 prior periods)
    all_monthly = df.groupby(['period', 'category', 'zone'])['units_sold'].sum().reset_index()
    all_monthly = all_monthly.sort_values(['category', 'zone', 'period'])

    val_naive_preds = []
    for _, row in val_agg.iterrows():
        prior = all_monthly[
            (all_monthly['category'] == row['category']) &
            (all_monthly['zone']     == row['zone']) &
            (all_monthly['period']   <  row['period'])
        ].sort_values('period').tail(3)
        val_naive_preds.append(prior['units_sold'].mean() if len(prior) > 0 else row['units_sold'])
    val_agg['naive_pred'] = val_naive_preds
    naive_buffer = compute_buffer(val_agg, pred_col='naive_pred')

    # Test evaluation
    test_df['pred'] = pipe.predict(test_df[KAGGLE_CAT_COLS + KAGGLE_NUM_COLS])
    test_agg = test_df.groupby(['period', 'category', 'zone']).agg(
        units_sold=('units_sold', 'sum'), pred=('pred', 'sum')
    ).reset_index()

    test_naive_preds = []
    for _, row in test_agg.iterrows():
        prior = all_monthly[
            (all_monthly['category'] == row['category']) &
            (all_monthly['zone']     == row['zone']) &
            (all_monthly['period']   <  row['period'])
        ].sort_values('period').tail(3)
        test_naive_preds.append(prior['units_sold'].mean() if len(prior) > 0 else row['pred'])
    test_agg['naive_pred'] = test_naive_preds

    test_agg['hgb_stock']   = test_agg['pred'] * (1 + hgb_buffer)
    test_agg['naive_stock'] = test_agg['naive_pred'] * (1 + naive_buffer)

    hgb_so, hgb_ls, hgb_ex = evaluate_stock(test_agg['units_sold'], test_agg['hgb_stock'])
    nv_so,  nv_ls,  nv_ex  = evaluate_stock(test_agg['units_sold'], test_agg['naive_stock'])

    print(f"HGB Buffer (80th percentile)  : {hgb_buffer*100:.1f}%")
    print(f"Naive Buffer (80th percentile): {naive_buffer*100:.1f}%\n")
    print(f"{'Method':<25} {'Stockout rate':>14} {'Lost sales %':>13} {'Excess %':>10}")
    print('-' * 65)
    print(f"{'HGB + 80th-pct buffer':<25} {hgb_so*100:13.1f}% {hgb_ls:12.1f}% {hgb_ex:9.1f}%")
    print(f"{'Naive (3-period avg)':<25} {nv_so*100:13.1f}% {nv_ls:12.1f}% {nv_ex:9.1f}%")

    return {
        'hgb_buffer': hgb_buffer, 'naive_buffer': naive_buffer,
        'hgb': (hgb_so, hgb_ls, hgb_ex),
        'naive': (nv_so, nv_ls, nv_ex),
        'groups': len(test_agg)
    }

# ─── 2. UCI WEEKLY PER-PRODUCT (TOP 20) ──────────────────────────────────────

def run_uci_stock(path: str):
    print("\n" + "=" * 65)
    print("  UCI Online Retail II Stock Recommendation (Weekly per Product)")
    print("=" * 65)
    cleaned_csv = os.path.join(os.path.dirname(path) if os.path.dirname(path) else '.', 'online_retail_II_cleaned.csv')
    if os.path.exists(cleaned_csv):
        df = pd.read_csv(cleaned_csv, parse_dates=['InvoiceDate'], dtype={'InvoiceNo': str, 'StockCode': str})
    elif path.endswith(('.xlsx', '.xls')):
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

    top20_codes = df.groupby('StockCode')['Quantity'].sum().nlargest(20).index.tolist()
    df20 = df[df['StockCode'].isin(top20_codes)].copy()
    df20['week_start'] = df20['InvoiceDate'].dt.to_period('W').dt.start_time
    weekly = df20.groupby(['StockCode', 'week_start'])['Quantity'].sum().reset_index()

    all_weeks = pd.date_range(weekly['week_start'].min(), weekly['week_start'].max(), freq='W-MON')
    full_grid = pd.MultiIndex.from_product([top20_codes, all_weeks], names=['StockCode', 'week_start']).to_frame().reset_index(drop=True)
    wf = pd.merge(full_grid, weekly, on=['StockCode', 'week_start'], how='left').fillna({'Quantity': 0})
    wf = wf.sort_values(['StockCode', 'week_start']).reset_index(drop=True)

    for l in [1, 2, 3, 4]:
        wf[f'lag_{l}'] = wf.groupby('StockCode')['Quantity'].shift(l)
    wf['naive_3'] = wf[['lag_1', 'lag_2', 'lag_3']].mean(axis=1)
    wf['month'] = wf['week_start'].dt.month
    wf['week_of_year'] = wf['week_start'].dt.isocalendar().week.astype(int)
    wf = wf.dropna().reset_index(drop=True)

    test_weeks = all_weeks[-4:]
    val_weeks  = all_weeks[-16:-4]  # 12-week validation window before test
    train_weeks = all_weeks[:-4]

    train_df = wf[wf['week_start'].isin(train_weeks)]
    val_df   = wf[wf['week_start'].isin(val_weeks)].copy()
    test_df  = wf[wf['week_start'].isin(test_weeks)].copy()

    cat_cols = ['StockCode']
    num_cols = ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'month', 'week_of_year']
    ct = ColumnTransformer([('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)], remainder='passthrough')
    hgb_pipe = Pipeline([('ct', ct), ('model', HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42))])
    hgb_pipe.fit(train_df[cat_cols + num_cols], train_df['Quantity'])

    # Validation buffer
    val_df['pred'] = np.maximum(hgb_pipe.predict(val_df[cat_cols + num_cols]), 0)
    hgb_buffer = compute_buffer(val_df, pred_col='pred', actual_col='Quantity')
    naive_buffer = compute_buffer(val_df, pred_col='naive_3', actual_col='Quantity')

    # Test evaluation
    test_df['hgb_pred']    = np.maximum(hgb_pipe.predict(test_df[cat_cols + num_cols]), 0)
    test_df['hgb_stock']   = test_df['hgb_pred'] * (1 + hgb_buffer)
    test_df['naive_stock'] = test_df['naive_3'] * (1 + naive_buffer)

    hgb_so, hgb_ls, hgb_ex = evaluate_stock(test_df['Quantity'], test_df['hgb_stock'])
    nv_so,  nv_ls,  nv_ex  = evaluate_stock(test_df['Quantity'], test_df['naive_stock'])

    print(f"HGB Buffer (80th percentile)  : {hgb_buffer*100:.1f}%")
    print(f"Naive Buffer (80th percentile): {naive_buffer*100:.1f}%\n")
    print(f"{'Method':<25} {'Stockout rate':>14} {'Lost sales %':>13} {'Excess %':>10}")
    print('-' * 65)
    print(f"{'HGB + 80th-pct buffer':<25} {hgb_so*100:13.1f}% {hgb_ls:12.1f}% {hgb_ex:9.1f}%")
    print(f"{'Naive (3-period avg)':<25} {nv_so*100:13.1f}% {nv_ls:12.1f}% {nv_ex:9.1f}%")

    return {
        'hgb_buffer': hgb_buffer, 'naive_buffer': naive_buffer,
        'hgb': (hgb_so, hgb_ls, hgb_ex),
        'naive': (nv_so, nv_ls, nv_ex),
        'groups': len(test_df)
    }

# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python stock_suggestion.py <kaggle_csv> [uci_path]")
        sys.exit(1)

    kaggle_path = sys.argv[1]
    uci_path = sys.argv[2] if len(sys.argv) > 2 else None

    if not uci_path:
        for candidate in ['online_retail_II_cleaned.csv', 'online_retail_II.xlsx']:
            if os.path.exists(candidate):
                uci_path = candidate
                break

    k_res = run_kaggle_stock(kaggle_path)
    u_res = run_uci_stock(uci_path) if uci_path else None

    lines = [
        "DemandPilot – Stage 4 Stock Suggestion Results",
        "=" * 70,
        "1. KAGGLE DATASET (Monthly Category×Zone)",
        f"Validation buffer window: Jan 2023 → Jun 2024",
        f"Test evaluation period  : Jul 2025 → Dec 2025 ({k_res['groups']} monthly groups)",
        f"HGB Buffer: {k_res['hgb_buffer']*100:.1f}% | Naive Buffer: {k_res['naive_buffer']*100:.1f}%\n",
        f"{'Method':<25} {'Stockout rate':>14} {'Lost sales %':>13} {'Excess %':>10}",
        "-" * 65,
        f"{'HGB + 80th-pct buffer':<25} {k_res['hgb'][0]*100:13.1f}% {k_res['hgb'][1]:12.1f}% {k_res['hgb'][2]:9.1f}%",
        f"{'Naive (3-period avg)':<25} {k_res['naive'][0]*100:13.1f}% {k_res['naive'][1]:12.1f}% {k_res['naive'][2]:9.1f}%",
    ]

    if u_res:
        lines += [
            "",
            "=" * 70,
            "2. UCI ONLINE RETAIL II (Weekly per Product for Top 20 Products)",
            f"Validation buffer window: 12 weeks before test",
            f"Test evaluation period  : Last 4 weeks ({u_res['groups']} product-week samples)",
            f"HGB Buffer: {u_res['hgb_buffer']*100:.1f}% | Naive Buffer: {u_res['naive_buffer']*100:.1f}%\n",
            f"{'Method':<25} {'Stockout rate':>14} {'Lost sales %':>13} {'Excess %':>10}",
            "-" * 65,
            f"{'HGB + 80th-pct buffer':<25} {u_res['hgb'][0]*100:13.1f}% {u_res['hgb'][1]:12.1f}% {u_res['hgb'][2]:9.1f}%",
            f"{'Naive (3-period avg)':<25} {u_res['naive'][0]*100:13.1f}% {u_res['naive'][1]:12.1f}% {u_res['naive'][2]:9.1f}%",
        ]

    lines += [
        "",
        "Stock formula: stock = forecast × (1 + buffer)",
        "Buffer: 80th percentile of % under-forecasts on validation window.",
        "Simulated on public data."
    ]

    with open('stock_results.txt', 'w') as f:
        f.write('\n'.join(lines))
    print("\nSaved → stock_results.txt")

if __name__ == '__main__':
    main()
