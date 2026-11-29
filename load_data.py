"""
DemandPilot – Stage 1: Load & Clean
Usage:
    python load_data.py <kaggle_csv> [uci_csv]

Kaggle:  indian_ecommerce_pricing_revenue_growth_36_months.csv
UCI:     online_retail_II.csv  (optional – skip if not yet downloaded)

No modelling is done here; this script just validates the data.
"""

import sys
import os
import pandas as pd

# ─── helpers ────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)

def report(df: pd.DataFrame, label: str) -> None:
    section(label)
    print(f"  Shape          : {df.shape}")
    print(f"  Columns        : {list(df.columns)}")
    print(f"  Date range     : {df['_date_col'].min().date()} → {df['_date_col'].max().date()}")
    missing = df.drop(columns=['_date_col']).isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  Missing values : none")
    else:
        print(f"  Missing values :\n{missing.to_string()}")
    print()

# ─── Kaggle Indian E-commerce dataset ───────────────────────────────────────

def load_kaggle(path: str) -> pd.DataFrame:
    section("Loading Kaggle – Indian E-commerce Pricing & Revenue Growth")
    df = pd.read_csv(path)
    print(f"  Raw shape: {df.shape}")

    # Parse dates
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['_date_col']  = df['order_date']           # generic for report()

    # Confirm derived column: revenue == final_price * units_sold
    expected_rev = (df['final_price'] * df['units_sold']).round(2)
    mismatch = (expected_rev - df['revenue'].round(2)).abs() > 0.5
    print(f"  Revenue = price × units check: "
          f"{'OK' if not mismatch.any() else str(mismatch.sum()) + ' rows differ'}")

    # Note: data creator confirms no missing values, but we verify anyway
    report(df, "Kaggle summary")

    # Additional descriptive stats
    print("  Numeric summary:")
    num_cols = ['base_price', 'discount_percent', 'final_price', 'units_sold', 'revenue']
    print(df[num_cols].describe().round(2).to_string())

    print("\n  Category counts:")
    print(df['category'].value_counts().to_string())

    print("\n  Zone counts:")
    print(df['zone'].value_counts().to_string())

    print("\n  Sales event counts:")
    print(df['sales_event'].value_counts().to_string())

    # Drop helper column before returning
    df.drop(columns=['_date_col'], inplace=True)
    return df

# ─── UCI Online Retail II dataset ───────────────────────────────────────────

def load_uci(path: str) -> pd.DataFrame:
    section("Loading UCI – Online Retail II")
    # The file may be .xlsx or .csv depending on download source
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        # Read both sheets if present
        sheets = pd.read_excel(path, sheet_name=None)
        df = pd.concat(sheets.values(), ignore_index=True)
        print(f"  Sheets merged: {list(sheets.keys())}")
    else:
        df = pd.read_csv(path, encoding='latin-1')

    print(f"  Raw shape: {df.shape}")

    # Standardise column names (the UCI file sometimes ships with a space)
    df.columns = df.columns.str.strip()
    # Normalize column names across various versions of Online Retail II
    col_mapping = {
        'Invoice': 'InvoiceNo',
        'Price': 'UnitPrice',
        'Customer ID': 'CustomerID'
    }
    df.rename(columns={k: v for k, v in col_mapping.items() if k in df.columns}, inplace=True)

    # Parse invoice date
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['_date_col']   = df['InvoiceDate']

    # Clean: drop cancellations (InvoiceNo starts with 'C')
    before = len(df)
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    print(f"  Dropped cancellations: {before - len(df):,} rows")

    # Drop non-positive Quantity and UnitPrice
    before = len(df)
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    print(f"  Dropped non-positive Qty/Price: {before - len(df):,} rows")

    # Add Revenue column (GBP)
    df['Revenue'] = (df['Quantity'] * df['UnitPrice']).round(2)

    report(df, "UCI summary")

    print("  Numeric summary:")
    num_cols = ['Quantity', 'UnitPrice', 'Revenue']
    print(df[num_cols].describe().round(2).to_string())

    print("\n  Top 10 countries by order count:")
    print(df['Country'].value_counts().head(10).to_string())

    df.drop(columns=['_date_col'], inplace=True)

    # Cache clean dataset as CSV/parquet for fast loading in Stage 2 & 4
    cache_csv = os.path.join(os.path.dirname(path), 'online_retail_II_cleaned.csv')
    print(f"\n  Caching cleaned data to {cache_csv} for faster downstream stages...")
    df.to_csv(cache_csv, index=False)
    print("  Cached ✓")
    return df

# ─── main ───────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python load_data.py <kaggle_csv> [uci_csv]")
        sys.exit(1)

    kaggle_path = sys.argv[1]
    uci_path    = sys.argv[2] if len(sys.argv) > 2 else None

    kaggle_df = load_kaggle(kaggle_path)
    section("Kaggle dataset ready ✓")
    print(f"  Final shape : {kaggle_df.shape}")
    print("  NOTE: data appears monthly/simulated (850 orders/month, "
          "revenue = price × units). All results are demonstrations.")

    if uci_path:
        uci_df = load_uci(uci_path)
        section("UCI dataset ready ✓")
        print(f"  Final shape : {uci_df.shape}")
        print("  Currency: GBP – do NOT mix with Kaggle (INR).")
    else:
        section("UCI dataset – SKIPPED")
        print("  Pass a second path argument to load the UCI file.")

    section("Stage 1 complete")
    print("  Both files loaded and validated. No modelling performed.")

if __name__ == '__main__':
    main()
