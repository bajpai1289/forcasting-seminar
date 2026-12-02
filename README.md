# Forecasting seminar: corrected workflow

This project produces the required 24-row probabilistic forecast CSV. The main entry point is `src/workflow.py`. The original notebooks are exploratory material, not the production workflow.

## What is ready

- Weather target instants use UTC: Friday/Saturday 12:00, 16:00, 20:00.
- Electricity targets are German local intervals ENDING at 12:00, 16:00, 20:00. Input hour=1 means the interval starting at midnight; the code matches the preceding interval start.
- Models only train on observations before the submission cutoff (or the current time, if earlier). Electricity intervals must have completed.
- Energy uses the seminar benchmark: the latest 20 observations at the matching weekday/hour, at least five required.
- Weather offers calendar regression, a seasonal observation baseline, or live ECMWF ensemble quantiles.
- Live API responses are archived with fetch timestamps. Historical runs cannot silently use today's ensemble.
- The validator rejects incorrect structure, missing values, infinite values, crossed quantiles and negative demand/wind. Existing submission files are preserved.
- Backtesting reports the course's factor-two linear quantile score, 50%/95% coverage, quantile calibration, observation counts and ranks by target/horizon.

## Input data needed

Create `data/raw/` and place these files there:

1. `energy_data_2020_2026.csv`: the processed seminar CSV, with `date`, `hour`, `load`, `residual_load`. Energy must be in GWh. `hour` must be 1 through 24. Do not use raw SMARD downloads directly: those need decimal/unit/interval processing first.
2. `produkt_tu_....txt`: DWD temperature data for station 01420; columns MESS_DATUM and TT_TU.
3. `produkt_ff_....txt`: DWD wind data for station 01420; columns MESS_DATUM and F.

DWD files are semicolon-separated, timestamps are UTC, and -999 is missing. Multiple product files are combined. For duplicate times, the last file in filename order wins; avoid conflicting exports. Unassignable daylight-saving transition energy rows are omitted. Target hours themselves are outside those transitions.

The original ZIP did not contain these inputs. No real forecast or real accuracy result has been generated in this revision.

## Setup

Use Python 3.11 or newer. From this project folder:

```powershell
python -m pip install -r requirements.txt
```

The corrected workflow only needs NumPy and pandas. For the original observation updater and exploratory notebooks, install requirements-notebooks.txt instead. The original version-pinned dependency list is preserved in requirements-original.txt.

## Generate and check a forecast

```powershell
python src/workflow.py forecast --forecast-date 2026-11-04 --identifier Timecoders_corrected --weather regression
python src/workflow.py check submissions/20261104_Timecoders_corrected.csv
```

Use the actual submission Wednesday. `--raw` can point to another data folder. No existing output is overwritten. `src/generate_submission.py` delegates to this corrected command for compatibility.

For live ensemble weather:

```powershell
python src/workflow.py forecast --forecast-date 2026-11-04 --identifier Timecoders_ensemble --weather ensemble
```

Fetch on that Wednesday before the German email deadline. The response uses the latest run available from the API at fetch time; it does not force a particular model initialization. Network access is required. The integration is covered by mocked-response tests, but a live request has not been verified in this environment. It requires 51 finite members, accepting either 51 numbered members or 50 numbered members plus the unnumbered control.

Historical ensemble comparison is deliberately excluded: it requires archived forecasts that were genuinely available at each historical issue time. The current regression baseline is observation-only and is not the course ECMWF weather benchmark.

## Historical evaluation

Pick dates with sufficient earlier history and observed outcomes:

```powershell
python src/workflow.py backtest --start 2026-07-01 --end 2026-09-30 --availability-lag-hours 24
```

Outputs:

- `evaluation/backtest_details.csv`: individual forecast/outcome scores.
- `evaluation/backtest_summary.csv`: mean score, coverage, calibration, counts and ranks per target/horizon.

Lower linQS and lower ranks are better. Do not average raw scores across variables with different units. Approximate coverage targets are 0.50 and 0.95; quantile exceedance fractions should match their probability levels over enough cases. Missing outcomes are skipped and counted; insufficient training history stops evaluation with an error.

Both candidate pipelines use the same energy benchmark; the comparison tests different WEATHER approaches. It does not demonstrate an energy-model improvement. It also does not reproduce the official ranking without all competitors.

Availability delay is an assumption because historical publication timestamps are absent. Default: use only observations at least 24 hours before the deadline. Verify publication lags for the actual sources and test sensitivity to longer delays. Timestamp filtering alone does not reconstruct revised historical data or prove real-time availability.

The regression model uses a chronological 80/20 split to estimate residual quantiles, then refits all available training observations. It gives a simple baseline, not calibrated guarantees. Residual spread is shared across forecast horizons.

## Weekly routine

1. Refresh observations and check the latest available timestamps. `src/update_weather_data.py` updates existing DWD exports; it requires an initial historical file and retains the original expected filenames. Energy updates are manual using seminar/SMARD data.
2. Generate forecasts with the correct Wednesday and chosen method.
3. Run the validator. Examine the printed rows: check units, medians, interval widths and differences between Friday and Saturday. Format validation does not test accuracy or data freshness.
4. Keep the model version, exact input snapshot and output CSV. Ensemble responses are archived automatically; observation input snapshots must be retained separately.
5. One team member emails the chosen CSV by Wednesday 23:59 to nils.koster@kit.edu. Filename: YYYYMMDD_identifier.csv. Subject: PTSFC Submission YYYYMMDD_identifier. Only the first submission counts.
6. After outcomes arrive, evaluate and record what worked before changing the model.

The original example submissions remain for reference; they were not regenerated and should not be treated as corrected forecasts.

## Tests

```powershell
python scripts/test_workflow.py
```

Tests cover summer/winter timestamp conventions, energy interval matching, prevention of future-observation leakage, course score scaling, CSV rejection, historical evaluation outputs, and mocked ensemble responses. Test data are synthetic and are not evidence of forecasting skill. Temporary test artifacts are kept under tmp/ for inspection.

## Presentation preparation

For KIT, the slides specify an intermediate presentation of about 20 minutes and a final presentation of about 20 minutes followed by an oral exam. Confirm your location's requirements.

Suggested intermediate story: forecasting task and timestamps; data and availability; energy benchmark; weather approaches; honest historical test design; score and coverage results; failure examples; next experiment. Include results only after evaluating the actual observations.

Suggested final story: final workflow; changes made during the semester; historical and real-time results; comparison against benchmarks; uncertainty calibration; lessons from failures; limitations and reproducibility. Keep a weekly log with date, data cutoff, model version, method, submission filename and later scores.

## If you do not have the input files

Run the public-data downloader before forecasting:

```powershell
python src/download_data.py --start 2025-01-01 --end 2026-11-04
```

Use the current submission date for `--end`. It downloads recent DWD station 01420 observations and hourly SMARD load (410) and residual load (4359), converts MWh to GWh, and creates the required inputs. Despite its compatibility filename, the generated energy CSV covers the requested date range, not necessarily 2020 onward. It caches downloads and records source URLs and fetch time in data/raw/source_manifest.json. Recent DWD history is limited; choose historical test dates within its available range.

The downloader has not completed a live request in this session: network access was blocked. Its SMARD endpoint scheme follows the bundesAPI documentation linked in the course slides. Unit and timestamp conventions follow the SMARD user guide. Verify the source manifest and latest observations on the first successful download. No real observations or submission are included in the delivery.

Source references:
- https://github.com/bundesAPI/deutschland/blob/main/docs/smard/docs/DefaultApi.md
- https://www.smard.de/resource/blob/205652/63fcff2c9813096fa2229d769da164ef/smard-user-guide-09-2021-data.pdf
- https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/air_temperature/recent/
- https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/wind/recent/

