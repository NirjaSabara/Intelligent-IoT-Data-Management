import numpy as np
import pandas as pd
import pytest

from data_science.detector_runner import run_detector

DETECTORS = ["isolationforest", "lof", "ocsvm", "ecod", "copod"]


# 50 readings from 2 sensors with one big spike at reading 25
def make_data():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {"s1": rng.normal(20, 1, 50), "s2": rng.normal(50, 2, 50)},
        index=pd.date_range("2026-01-01", periods=50, freq="min"),
    )
    df.iloc[25] = [60, 120]
    return df


# each detector should run and give back results for every reading
@pytest.mark.parametrize("name", DETECTORS)
def test_detector_runs(name):
    result = run_detector(name, make_data())
    assert result["status"] == "success"
    assert len(result["anomaly_flag"]) == 50


# each detector should catch the spike
@pytest.mark.parametrize("name", DETECTORS)
def test_detector_flags_spike(name):
    result = run_detector(name, make_data())
    assert result["anomaly_flag"].iloc[25]


# unknown detector name fails instead of crashing
def test_unknown_detector_fails():
    result = run_detector("notadetector", make_data())
    assert result["status"] == "failed"


# a bad setting fails instead of crashing
@pytest.mark.parametrize("name", DETECTORS)
def test_bad_setting_fails(name):
    result = run_detector(name, make_data(), {"not_a_real_setting": 1})
    assert result["status"] == "failed"