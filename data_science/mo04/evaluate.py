"""Run from the repository root with python data_science/mo04/evaluate.py."""
import argparse
from itertools import islice
from toolz import sliding_window
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from river import stats, utils

HERE = Path(__file__).resolve().parent
WINDOW, STEP = 60, 10


def stream_windows(frame):
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Expected ordered unique timestamps")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected finite sensor values")
    state = [utils.Rolling(stats.Mean(), WINDOW) for _ in frame.columns]
    for i, row in enumerate(frame.itertuples(index=False, name=None), 1):
        for stat, value in zip(state, row):
            stat.update(value)
        if i >= WINDOW and (i - WINDOW) % STEP == 0:
            yield frame.index[i-1], [stat.get() for stat in state]


def compare(current, history, lookback):
    """Compare each window mean to its historical window at the selected lookback."""
    means = history.rolling(WINDOW).mean()
    scales = history.rolling(WINDOW).std(ddof=0)
    for end, values in stream_windows(current):
        prior = end - lookback
        for sensor, value in zip(current.columns, values):
            baseline = means.at[prior, sensor] if prior in means.index else np.nan
            scale = scales.at[prior, sensor] if prior in scales.index else np.nan
            score, level = np.nan, 'Unavailable'
            if np.isfinite(baseline) and np.isfinite(scale):
                delta = abs(value - baseline)
                score = delta / scale if scale > 1e-10 else (0 if delta < 1e-10 else np.inf)
                level = 'High' if score >= 3 else 'Medium' if score >= 1 else 'Low'
            yield end, sensor, value, prior, baseline, score, level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parents[1] / "datasets/nab_realtraffic/aws_control_merged.csv")
    parser.add_argument("--lookback", choices=["day", "year"], default="day")
    parser.add_argument("--output", type=Path, default=HERE / "window_results.csv")
    args = parser.parse_args()
    current = pd.read_csv(args.input).set_index("timestamp")
    current.index = pd.to_datetime(current.index, errors="raise")
    lookback = pd.DateOffset(days=1) if args.lookback == "day" else pd.DateOffset(years=1)
    start = perf_counter()
    pairs = list(stream_windows(current))
    elapsed = perf_counter() - start
    start = perf_counter()
    reference = current.rolling(WINDOW).mean().iloc[WINDOW-1::STEP]
    batch_time = perf_counter() - start
    assert list(reference.index) == [t for t, _ in pairs]
    error = np.abs(reference.to_numpy() - np.array([v for _, v in pairs])).max()
    np.testing.assert_allclose([v for _, v in pairs], reference.to_numpy(), rtol=1e-10, atol=1e-9)
    start = perf_counter()
    rolling = sliding_window(WINDOW, current.itertuples(index=False, name=None))
    toolz_means = [np.mean(window, axis=0) for window in islice(rolling, 0, None, STEP)]
    toolz_time = perf_counter() - start
    np.testing.assert_allclose(toolz_means, reference.to_numpy(), atol=1e-9)
    print(f'Toolz iterator {toolz_time:.5f}s; all window means matched pandas')
    report = pd.DataFrame(compare(current, current, lookback), columns=[
        'window_end','sensor','current_mean','historical_end','historical_mean','score','severity'])
    report.to_csv(args.output, index=False)
    print(f'{len(current)} readings, {len(reference)} windows, {len(current.columns)} channels')
    print(f'River replay {elapsed:.5f}s; pandas batch reference {batch_time:.5f}s; max mean difference {error:.2e}')
    print(report.groupby(['sensor','severity']).size().unstack(fill_value=0))


if __name__ == '__main__':
    main()
