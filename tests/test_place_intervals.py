import numpy as np
import pandas as pd

from boxbox import outcome


def rows(errs):
    """Ranked rows: one race per list of place errors."""
    return pd.concat([pd.DataFrame({'Year': 2025, 'Round': r, 'Err': e}) for r, e in enumerate(errs, 1)], ignore_index=True)


def test_mae_interval_pools_over_finishers_and_brackets_it():
    p = rows([[1, -1, 0, 2], [3, -3], [0, 0, 1]])
    iv = outcome.mae_interval(p)
    assert np.isclose(iv['MAE'], p['Err'].abs().mean())   # as outcome.summary pools it
    assert iv['Lo'] <= iv['MAE'] <= iv['Hi']
    assert iv['Races'] == 3 and iv['N'] == 9


def test_mae_interval_collapses_when_every_race_is_the_same():
    iv = outcome.mae_interval(rows([[1, -1, 2]] * 5))
    assert np.isclose(iv['Lo'], iv['MAE']) and np.isclose(iv['Hi'], iv['MAE'])


def test_paired_interval_sign_and_counts():
    base = rows([[2, -2], [2, -2], [1, -1]])
    other = rows([[1, -1], [1, -1], [1, -1]])
    d = outcome.paired_interval(base, other)
    assert np.isclose(d['Change'], (1 - 2 + 1 - 2 + 0) / 3)   # races weighted by base's finishers (2 each)
    assert d['Better'] == 2 and d['Worse'] == 0 and d['Races'] == 3
    assert d['Lo'] <= d['Change'] <= d['Hi'] <= 0
