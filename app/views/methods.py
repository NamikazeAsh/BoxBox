"""How every number in the app was made: data, splits, metrics, baselines, test scores."""
import streamlit as st

import data
from boxbox import dashboard, evaluate
from components import definitions, page_header, section, stats

cfg = data.cfg()
yrs = data.seasons()
deg_seasons, out_seasons = data.training('degradation'), data.training('outcome')
deg = dashboard.degradation_scores(data.model_output('degradation_test_preds')).set_index('Model')
out = dashboard.outcome_scores(data.model_output('outcome_test_preds')).set_index('Model')
ridge = next(m for m in out.index if m != 'grid')
split = lambda s: evaluate.season_splits(s)
seq = lambda ys: ', '.join(str(y) for y in ys)

page_header('Methods', 'Research', 'Every split is by whole season, never by random lap')

section('Data')
definitions([
    ('Sources', 'FastF1 (official live timing archive) and the Jolpica API (results, grids, pit stops).'),
    ('Seasons', f'{yrs[0]} to {yrs[-1]}. {seq(cfg["holdout_seasons"])} is held out for the shift study and not read by the app.'),
    ('Clean laps', f'Lap 1, pit laps, safety car laps, laps within {cfg["clean_lap"]["traffic_gap_s"]} s of the car ahead and laps '
                   f'over {cfg["clean_lap"]["outlier_pct"]:.2f} x the driver\'s race median are left out.'),
    ('Fuel', f'Assumed: {cfg["fuel"]["start_kg"]:.0f} kg burned evenly over the race, {cfg["fuel"]["s_per_kg"]} s per kg. No fuel data is public.'),
    ('Circuit key', 'One name per track across renamed venues and changed layouts.'),
])

wear, fair = cfg['dashboard']['wear_model'], cfg['degradation']['fair_baseline']
section('Tyre degradation', f'test season {split(deg_seasons)["test"][1]}, {int(deg.loc[wear, "N"]):,} laps scored')
stats([
    {'value': f'{deg.loc[wear, "MAE_s"]:.3f}', 'unit': 's', 'key': True,
     'label': f'lap error, {dashboard.MODEL_NAMES.get(wear, wear).lower()} wear model '
              f'({100 * dashboard.gain(deg.loc[wear, "MAE_s"], deg.loc[fair, "MAE_s"]):.0f}% less than the fair baseline)'},
    {'value': f'{deg.loc[fair, "MAE_s"]:.3f}', 'unit': 's', 'label': 'lap error, no tyre wear but the same traffic terms'},
    {'value': f'{deg.loc["constant pace", "MAE_s"]:.3f}', 'unit': 's', 'label': 'lap error, no tyre wear and no traffic terms'},
])
definitions([
    ('Training', f'{deg_seasons[0]} to {deg_seasons[-1]}: the 18 inch tyre, ground effect era.'),
    ('Validation', f'Train on the seasons before, score {seq(y for _, y in split(deg_seasons)["validation"])}. Models are chosen here.'),
    ('Test', f'Train on {seq(split(deg_seasons)["test"][0])}, score {split(deg_seasons)["test"][1]} for the chosen models (several times during development).'),
    ('Metric', 'Mean absolute error of each forecast lap in seconds, plus interval hit rate where a model gives intervals.'),
    ('Baseline', 'No tyre wear: every lap as fast as the stint\'s first clean laps. The fair version keeps the same '
                 'costs for following another car and for the race start, so the gain it shows comes from wear alone.'),
])

section('Finishing position', f'test season {split(out_seasons)["test"][1]}, classified finishers in every race')
stats([
    {'value': f'{out.loc[ridge, "MAE"]:.2f}', 'key': True, 'label': 'places off, the model'},
    {'value': f'{out.loc["grid", "MAE"]:.2f}', 'label': 'places off, the grid order'},
    {'value': f'{100 * out.loc[ridge, "Podium"]:.0f}', 'unit': '%', 'label': 'of podium finishers found'},
])
definitions([
    ('Training', f'{out_seasons[0]} to {out_seasons[-1]}, classified finishers only.'),
    ('Validation', f'Rolling: each of {seq(y for _, y in split(out_seasons)["validation"])} scored by a model trained on the seasons before it.'),
    ('Features', 'Grid slot, qualifying gap, recent driver and team form, race pace form, how well the circuit holds grid order.'),
    ('Metric', 'Mean absolute error in places, Spearman correlation per race, podium and top ten hit rates.'),
    ('Baseline', 'The grid order, ranked among the cars that finished.'),
])

sim_seasons = data.training('pit_decision')
sim_split, draws = split(sim_seasons), cfg['dashboard']['strategy_room']['draws']
section('Strategy simulator', f'test season {sim_split["test"][1]}, every dry race')
definitions([
    ('Engine', 'Every car, every lap: car pace, fuel, tyre wear (the quadratic wear curve, held flat where it would fall), '
               'the gap between fresh compounds, the cost of following another car, and noise drawn per race and per stint. '
               'Then passing, rival pit stops, safety cars and VSCs, and pit loss.'),
    ('Draws', f'{draws} simulated races per plan. Every plan runs on the same random draws, so gaps between plans are not noise.'),
    ('Training', f'Inputs fitted on {seq(sim_split["test"][0])}, before the test season.'),
    ('Validation', f'Every dry race of {seq(y for _, y in sim_split["validation"])}, safety car races included. Versions are chosen here.'),
    ('Test', f'Every dry race of {sim_split["test"][1]}, scored once for the chosen version.'),
    ('Metric', 'Mean absolute error of each classified finisher\'s place, paired by race with bootstrap intervals. '
               'Changes under about 0.07 places are within what two runs of the same model differ by, so they count as noise.'),
    ('Baselines', 'The grid order and the finishing position model above. An engine replay given the real car pace and '
                  'strategies shows how much of the error comes from the inputs rather than the engine.'),
])

h = dashboard.shift_headline(data.model_output('shift_scores'), data.model_output('shift_other'))
ref, new = h['reference'], h['shift']
last = int(data.model_output('shift_meta')['LastRound'].iloc[0])
left_out = cfg['shift_study'].get('exclude_circuits') or []
section(f'{new["Year"]} regulation change', f'frozen models, scored once on {new["Year"]} rounds 1 to {last}')
stats([
    {'value': f'{new["WearMAE"]:.3f}', 'unit': 's', 'key': True,
     'label': f'lap error, linear wear model, on {new["Year"]} ({ref["WearMAE"]:.3f} s on {ref["Year"]})'},
    {'value': f'{new["WearBias"]:+.2f}', 'unit': 's',
     'label': f'bias on {new["Year"]} ({ref["WearBias"]:+.2f} on {ref["Year"]}): negative means tyres wore faster than forecast'},
    {'value': f'{new["PredMAE"]:.2f}', 'label': f'places off on {new["Year"]}, the finishing model (grid order {new["GridMAE"]:.2f})'},
])
definitions([
    ('Protocol', f'Written down before any {new["Year"]} data was read, then rehearsed on the 2022 change '
                 f'(train {seq(cfg["training_seasons"]["shift_rehearsal_train"])}, score {seq(cfg["training_seasons"]["shift_rehearsal_test"])}).'),
    ('Models', f'Trained on {deg_seasons[0]} to {deg_seasons[-1]} and frozen: nothing refitted or reselected on {new["Year"]}.'),
    ('Scored', 'Dry races at circuits with history. The 2026 Shift page has every measure.'),
] + ([('Left out', f'{", ".join(left_out)}: a new circuit with no history, so it tests the new circuit fallback rather than '
                   'the rule change. Decided after the first run; the conclusions hold with it.')] if left_out else []))
