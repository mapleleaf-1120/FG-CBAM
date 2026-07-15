"""Load and aggregate the result data for all figures."""
import pandas as pd
import numpy as np
import json
import os

# data/ lives at the repo root, one level up from figures/
_HERE = os.path.dirname(os.path.abspath(__file__))
U = os.path.join(_HERE, '..', 'data')   # holds FG-CBAM_results.xlsx, per_box_p3_sizes.csv, psb_morphology.json
WB = f'{U}/FG-CBAM_results.xlsx'   # consolidated multi-sheet workbook

def seed_df():
    return pd.read_excel(WB, sheet_name='main_per_seed')

def coco():
    return pd.read_excel(WB, sheet_name='dataset_scale')

def p3_sizes():
    return pd.read_csv(f'{U}/per_box_p3_sizes.csv')   # 338k rows, kept as CSV

def otr():
    return pd.read_excel(WB, sheet_name='gradcam_OTR')

def ood():
    return pd.read_excel(WB, sheet_name='ood_per_seed')

def morphology():
    with open(f'{U}/psb_morphology.json') as f:
        return json.load(f)

def parse_pm(s):
    """Parse 'mean+/-sd' string -> (mean, sd)."""
    if isinstance(s, (int, float)):
        return float(s), 0.0
    parts = str(s).replace('±', '\u00b1').split('\u00b1')
    m = float(parts[0])
    sd = float(parts[1]) if len(parts) > 1 else 0.0
    return m, sd

# ---- Aggregations from seed_data ----
WEED_UNITS = [('Drone','weed'), ('GoPro','weed')]

def unit_shortfall_per_seed(df, model, weight='shortfall_best'):
    """Return DataFrame indexed by (source,class) with per-seed shortfall columns."""
    sub = df[(df['model']==model) & (df['weight']==weight)]
    return sub

def deficient_shortfall_stats(df, model, weight='shortfall_best'):
    """Mean/SD of summed shortfall over the two weed units, across seeds."""
    sub = df[(df['model']==model) & (df['weight']==weight) & (df['class']=='weed')]
    per_seed = sub.groupby('seed')['shortfall'].sum()
    return per_seed.mean(), per_seed.std(ddof=0), per_seed

def deficient_metric_stats(df, model, metric, weight='shortfall_best'):
    """Mean/SD of a per-unit-averaged metric (P/R/mAP) over the two weed units."""
    sub = df[(df['model']==model) & (df['weight']==weight) & (df['class']=='weed')]
    per_seed = sub.groupby('seed')[metric].mean()
    return per_seed.mean(), per_seed.std(ddof=0)

def unit_shortfall_by_model(df, model, source, cls, weight='shortfall_best'):
    """Mean shortfall for a single unit."""
    sub = df[(df['model']==model) & (df['weight']==weight) &
             (df['source']==source) & (df['class']==cls)]
    return sub['shortfall'].mean()

def four_unit_PR(df, model, weight='map_best'):
    """Return dict unit -> (P_mean, R_mean) over seeds, for the 4 units."""
    out = {}
    for src in ['Drone','GoPro']:
        for cls in ['sugarbeet','weed']:
            sub = df[(df['model']==model) & (df['weight']==weight) &
                     (df['source']==src) & (df['class']==cls)]
            out[(src,cls)] = (sub['P'].mean(), sub['R'].mean())
    return out
