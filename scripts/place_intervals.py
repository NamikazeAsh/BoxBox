"""Finishing position predictor: place MAE with 95% bootstrap intervals over races (outcome.mae_interval), and its
change against the grid order (outcome.paired_interval).

    python scripts/place_intervals.py

Fits the predictor as the shift study's measure 4 does (shift.finishing: the study model, config
shift_study.outcome_model, on its training seasons), for the 2025 reference (train to 2024) and the 2026 shift
(train to 2025; holdout tables), and checks each point estimate against the study's saved value
(shift_other.parquet) before printing, so the intervals belong to the reported numbers. Nothing is chosen here.
The simulator's intervals come from scripts/backtest_simulator.py, the wet replay's from simulate_wet.py --backtest.
"""
import numpy as np
import pandas as pd

from boxbox import outcome, shift
from boxbox.config import load_config

cfg = load_config()
ss = cfg.get('shift_study') or {}
name = ss.get('outcome_model', 'ridge, alpha 1000')
t = shift.load_tables(cfg, holdout=True)
df = outcome.entries(t['results'], t['qualifying'], t['sprint_results'], t['events'], cfg, t['laps'])
saved = pd.read_parquet(cfg['paths']['models'] / 'shift_other.parquet')
saved = saved[(saved['Study'] == 'study') & (saved['Measure'] == 'predictor')].set_index(['Split', 'Metric'])['Value']

rows = []
for split, (tr, te) in shift.splits(cfg, 'study').items():
    years = shift.component_train(cfg, 'outcome', tr, te)
    _, preds = shift.finishing(df, cfg, years, te, name)
    p, g = preds[name], preds['grid']
    for label, x, key in [('predictor', p, 'MAE'), ('grid order', g, 'GridMAE')]:
        iv = outcome.mae_interval(x)
        if not np.isclose(iv['MAE'], saved[(split, key)], atol=1e-6):
            raise SystemExit(f'{te} {label}: MAE {iv["MAE"]:.4f} does not match the study\'s {saved[(split, key)]:.4f}; '
                             'the inputs changed since the study ran, so no interval is reported for it')
        rows.append({'Season': te, 'Train': f'{years[0]} to {years[-1]}', 'Model': label, **iv})
    d = outcome.paired_interval(g, p)
    rows.append({'Season': te, 'Train': f'{years[0]} to {years[-1]}', 'Model': 'predictor less grid', 'MAE': d['Change'],
                 'Lo': d['Lo'], 'Hi': d['Hi'], 'Races': d['Races'], 'N': np.nan, 'Better': d['Better'], 'Worse': d['Worse']})

pd.set_option('display.width', 200)
print('finishing position predictor: place MAE among classified finishers, 95% bootstrap interval over races')
print(pd.DataFrame(rows).round(3).to_string(index=False))
