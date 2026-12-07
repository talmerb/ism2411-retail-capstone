"""ISM2411 Capstone — Retail Store Sales Analysis
Author: Talmer Brown
Date: December 6, 2026
Business Questions:
  1. Which category leads forward revenue, and does it lead in every region?
  2. Which months lead forward revenue, relative to the monthly average?
  3. Which categories have disproportionately high return-line rates?
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / 'data' / 'capstone_retail.csv'
CHARTS = BASE / 'charts'
CHARTS.mkdir(exist_ok=True)
df = pd.read_csv(DATA_FILE)
print('Raw shape:', df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())
print(df['Product Category'].value_counts())
# Inspection: mixed-case/spaced headers, mixed and invalid dates, currency strings,
# negative prices (returns), category case/space variants and two misspellings,
# missing dates/regions/quantities, 40 exact duplicates, zero and 9999 quantities.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Consistent names simplify reproducible analysis.
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
# Remove exact raw duplicates before imputation to avoid creating artificial matches.
print('Exact duplicates:', df.duplicated().sum())
df = df.drop_duplicates().copy()
# Mixed formats are valid; unparseable or missing dates cannot support time analysis.
df['order_date'] = pd.to_datetime(df['order_date'], format='mixed', errors='coerce')
print('Missing/invalid dates:', df['order_date'].isna().sum())
df = df.dropna(subset=['order_date']).copy()
# Preserve minus signs so returns can be analyzed separately.
df['unit_price'] = pd.to_numeric(df['unit_price'].str.replace('$', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
df = df.dropna(subset=['unit_price']).copy()
# Zero units and the 9999 placeholder are not meaningful completed order lines.
print('Invalid quantities:', df['quantity_sold'].isin([0, 9999]).sum())
df = df[~df['quantity_sold'].isin([0, 9999])].copy()
# Median is robust to unusually large orders; retain a flag for transparency.
df['quantity_imputed'] = df['quantity_sold'].isna()
median = df.loc[df['unit_price'] >= 0, 'quantity_sold'].median()
df['quantity_sold'] = df['quantity_sold'].fillna(median)
print('Imputed quantities:', df['quantity_imputed'].sum(), 'median:', median)
# Unknown region preserves revenue without inventing a geographic attribution.
df['region'] = df['region'].fillna('Unknown')
# Normalize labels before mapping the two observed spelling errors.
df['product_category'] = df['product_category'].str.strip().str.title()
print(df['product_category'].value_counts())
df['product_category'] = df['product_category'].replace({'Electronix':'Electronics','Furnitu Re':'Furniture'})
# Retain eligible returns for Q3, but exclude them from forward revenue.
all_lines = df.copy()
df = df[df['unit_price'] >= 0].copy()
print('Clean shape:', df.shape, 'Eligible return lines:', (all_lines['unit_price'] < 0).sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df['revenue'] = df['unit_price'] * df['quantity_sold']
df['month'] = df['order_date'].dt.month
df['quarter'] = df['order_date'].dt.quarter
all_lines['is_return'] = all_lines['unit_price'] < 0

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print('\nDescriptive stats (clean):')
print(df.describe())
print('\nRevenue by region:')
print(df.groupby('region')['revenue'].sum().sort_values(ascending=False))
sns.set_theme(style='whitegrid')

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which category leads forward revenue, and does it lead in every region?
category = df.groupby('product_category')['revenue'].sum().sort_values(ascending=False)
regional = df[df['region'] != 'Unknown'].pivot_table(index='product_category', columns='region', values='revenue', aggfunc='sum', fill_value=0)
print('\nCategory revenue:', category, '\nRegional leaders:', regional.idxmax(), sep='\n')
print('Leading share:', category.iloc[0]/category.sum())
fig, ax = plt.subplots(figsize=(9, 4.3))
regional.reindex(category.index).div(1000).plot.bar(ax=ax)
plt.title('Forward revenue by category and known region')
plt.xlabel('Product category'); plt.ylabel('Revenue ($ thousands)')
plt.xticks(rotation=25, ha='right'); plt.tight_layout()
plt.savefig(CHARTS/'01_category_region.png', dpi=150, bbox_inches='tight'); plt.show(); plt.close(fig)
# Electronics led all four known regions and generated $830,518 (41.0% overall).

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which months lead forward revenue, relative to the monthly average?
monthly = df.groupby('month')['revenue'].sum().reindex(range(1,13), fill_value=0)
print('\nMonthly revenue:', monthly, '\nMonthly mean:', monthly.mean(), sep='\n')
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(monthly.index, monthly/1000, marker='o', label='Monthly revenue')
ax.axhline(monthly.mean()/1000, linestyle='--', label='Monthly average')
ax.set_xticks(range(1,13), ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
ax.legend(); plt.title('2025 monthly forward revenue'); plt.xlabel('Month'); plt.ylabel('Revenue ($ thousands)')
plt.tight_layout(); plt.savefig(CHARTS/'02_monthly_revenue.png', dpi=150, bbox_inches='tight'); plt.show(); plt.close(fig)
# December led at $216,243, 28.0% above the monthly average.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Which categories have disproportionately high return-line rates?
# Denominator includes eligible sales and return lines, not unique orders or units.
returns = all_lines.groupby('product_category')['is_return'].agg(['sum','count','mean']).sort_values('mean', ascending=False)
print('\nReturn rates:', returns, '\nOverall rate:', all_lines['is_return'].mean(), sep='\n')
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(returns.index[::-1], returns['mean'][::-1]*100)
ax.axvline(all_lines['is_return'].mean()*100, linestyle='--', label='Overall rate')
ax.legend(); plt.title('Return-line rate by product category'); plt.xlabel('Return lines (% of eligible lines)'); plt.ylabel('Product category')
plt.tight_layout(); plt.savefig(CHARTS/'03_return_rates.png', dpi=150, bbox_inches='tight'); plt.show(); plt.close(fig)
# Furniture had a 10.55% return-line rate versus 2.98% overall.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(BASE/'data'/'clean_data.csv', index=False)
print('\nCapstone complete. Clean data saved to data/clean_data.csv')
