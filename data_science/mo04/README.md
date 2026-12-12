# MO-04 streaming evaluation and historical lookup

From the repository root, install requirements and run the replay:

    python -m pip install -r data_science/mo04/requirements.txt
    python data_science/mo04/evaluate.py

The default input is datasets/nab_realtraffic/aws_control_merged.csv. Use --input to select a different timestamped CSV with numeric telemetry columns. The AWS data contains 4,024 rows, no duplicate timestamps, and ten ten-minute intervals amid the usual five-minute cadence. Windows contain 60 observed readings and advance by 10 readings, so gaps can extend their elapsed duration.

River updates a rolling mean per reading. Toolz iterates through complete windows and recomputes each emitted mean. The script checks both against pandas. The recorded timings cover a local replay and exclude sensor I/O.

The default historical lookup compares each window with the window ending exactly one calendar day earlier. Use --lookback year to request one calendar year. A missing historical window produces Unavailable. The AWS data covers about two weeks, so the year mode demonstrates missing-history handling.

The score divides the absolute difference between means by the historical window's population standard deviation. Low is below 1, Medium is from 1 to below 3, and High is 3 or above. With a near-constant baseline, a material deviation produces High. These scores indicate deviations under prototype thresholds. Consecutive overlapping windows may score the same event repeatedly.

The default output is window_results.csv beside the script. Use --output to choose another file, for example:

    python data_science/mo04/evaluate.py --lookback year --output year_results.csv

## Local verification

- River and Toolz evaluated 4,024 AWS telemetry readings across three channels
  and produced 397 windows per channel. Both agreed with the pandas reference
  within numerical tolerance. River's maximum absolute difference was 3.43e-09.
- The previous-day lookup scored 366 windows per channel. The other 31 per
  channel had no usable baseline. Of the scored CPU windows, 30 were High.
- The one-year lookup returned `Unavailable` for all windows in the AWS dataset.
  A controlled test with a simulated prior-year baseline matched the expected
  timestamp and returned the expected score of 4.00 (High).