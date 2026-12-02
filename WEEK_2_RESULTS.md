# November 11 submission: changes and evidence

Prepared submission: submissions/20261111_Timecoders_v2.csv.
Target dates: November 13 and 14, 2026. Four targets, six horizons, five quantiles; 24 rows and eight columns. The file passed the internal format validator. It has NOT been emailed or pushed to GitHub.

## Energy approach

Candidate methods were fixed as: last 20 same-weekday/hour observations; last 8; last 12; and last 20 with a recent level adjustment. The adjustment compares the last 14 days with the last 140 days at the same local clock hour and weekday/weekend category. No future target observations enter fitting. Residual demand may be negative.

Methods were selected using the 14 Wednesdays July 1 through September 30. The selection retains the baseline unless development score improves by at least 2%. One method is chosen per variable, shared across all six horizons. The five Wednesdays October 7 through November 4 are held out from selection.

| Target | Selected method | Baseline holdout score | Selected holdout score | Reduction |
|---|---|---:|---:|---:|
| Demand | 20-week quantiles with recent level adjustment | 4.2117 | 1.4098 | 66.5% |
| Residual demand | Most recent 12 matching weeks | 12.8246 | 11.9987 | 6.4% |

Scores are the mean factor-two linear quantile score across quantiles, horizons and weeks, separately by variable. Lower is better. These are comparisons against a freshly fitted 20-week benchmark, not a claim about official course ranks or a guarantee of future improvement. Although other candidates do better on parts of the holdout, the selected methods were not changed after seeing it.

Coverage remains imperfect: the selected demand intervals achieved 50% central interval coverage and 86.7% central 95% interval coverage. Residual demand achieved only 20% and 56.7%. Five weeks (30 target outcomes per variable) is a small holdout, with dependent outcomes. Undercoverage is an unresolved limitation; no spread adjustment was fitted on this holdout.

## Weather approach

Replace historical calendar-only regression with the latest ECMWF IFS 0.25-degree ensemble from Open-Meteo, at Frankfurt Airport coordinates. Five quantiles are calculated across 51 members (including the control). Temperature is in Celsius and wind speed in m/s. Target times remain UTC, distinct from energy intervals in German local time. The exact fetched response is archived in data/forecast_archive.

Weather ensemble improvement has NOT been historically established here: archived issue-time members were unavailable. This approach follows the course weather benchmark and uses current atmospheric forecasts rather than calendar patterns alone. Raw ensemble forecasts may be biased or underdispersed; no untested calibration is claimed.

## Data and timing

Public DWD station 01420 recent observations and SMARD Germany hourly load (410) and residual load (4359) were downloaded successfully. SMARD MWh is converted to GWh. Raw source URLs and fetch time are recorded in data/raw/source_manifest.json. The latest energy interval stored is November 10 at 07:00 UTC. The energy model uses an additional conservative 24-hour availability lag in both evaluation and final generation.

Historical results use today's revised observations, not original publication vintages. The 24-hour availability delay is an assumption and cannot prove that all values were published at that time. Data freshness and late revisions remain limitations.

The archived November 4 CSV was separately scored against newly downloaded observations in evaluation/week2/nov04_reference_scores.csv. It may be an example rather than the exact file actually submitted: user confirmation and the official evaluation report remain outstanding. Do not present those reconstructed scores as official results.

## Jupyter

Open Week_2_Submission.ipynb from the project folder. It displays the prepared CSV and held-out comparison, and provides optional data-refresh and forecast-regeneration cells. Use a new identifier when regenerating, because existing submissions are protected from overwrite. Fetch refreshed ensemble forecasts on November 11 before the course deadline if you want later information; choose only one version to submit.

## Verification

Seven existing workflow tests plus two new energy-method tests pass. They cover schedule conventions, future-data filtering in the base workflow, quantile validation, score scaling, mocked ensemble parsing, backtest output, recent-window behavior and the level adjustment. The live ensemble request also completed, and the generated CSV was read back and validated.

## Public references

- Open-Meteo ensemble API: https://open-meteo.com/en/docs/ensemble-api
- DWD hourly observations: https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/
- SMARD endpoint documentation: https://github.com/bundesAPI/deutschland/blob/main/docs/smard/docs/DefaultApi.md
