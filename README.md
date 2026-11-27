# Defining and detecting extreme weather from New Zealand climate data

A statistical framework for turning 30 sites' worth of daily temperature and
rainfall records into a location- and season-aware definition of "extreme",
and for turning that definition into thresholds that can be evaluated on any
future day without re-refitting.

![Extreme-heat threshold curve for Hamilton](report/figures/temp_alert_threshold_hamilton.png)

**Start with [`report/REPORT.md`](report/REPORT.md)** for the full write-up.
Everything else in this repository is the working that produced it.

---

## Pipeline

Given daily weather observations at a set of sites, the pipeline:

1. **Audits and cleans** the raw data — checks for missing values, duplicate
   records, and physically impossible readings, and reshapes it into one
   tidy daily table per site.
2. **Models the seasonal climatology** — what counts as a normal or a rare
   day for a given site *on a given date*, using a Fourier-series model of
   the seasonal cycle fitted at several quantile levels.
3. **Applies extreme value theory** to the excesses above a high seasonal
   threshold, so that "rare" can be turned into an actual probability
   statement ("a day this extreme happens about once a year at this site"),
   rather than just a percentile.
4. **Declusters** the exceedances, because extreme days tend to arrive in
   runs (a heatwave is one event, not five consecutive threshold breaches),
   and counting every day separately would overstate how often genuinely
   independent extreme events occur.
5. **Builds a reproducible threshold table** — a 366-row lookup per site,
   so any date's threshold is known in advance and the extreme/not-extreme
   label for any observation is fully explainable.
6. **Checks the model against a changing climate** — extends it with a
   linear time trend to see whether a threshold frozen on a fixed reference
   period would drift out of calibration over time.

This is a general-purpose approach to defining "how unusual is this
observation, right now, at this place" from a daily climate record. It does
not target any particular downstream use — the four worked-example sites
were chosen only because they sit in different climate zones (a warm
northern site, a dry eastern-plains site, a cool southern site, and a
wetter western site), to check that the method holds up across genuinely
different conditions.

---

## Layout

```
.
├── report/
│   ├── REPORT.md            <- the write-up, start here
│   └── figures/              <- figures referenced in the report
├── notebooks/
│   ├── 01_audit.ipynb                      audit + cleaning -> clean_data/
│   ├── 02_explore.ipynb                    coverage, baseline choice
│   ├── 03_climatology_temperature.ipynb    seasonal Tmax model
│   ├── 04_climatology_rainfall.ipynb       occurrence + intensity models
│   ├── 05_alert_temperature.ipynb          extreme-heat threshold, four sites
│   ├── 06_alert_rainfall.ipynb             extreme-rainfall threshold, four sites
│   └── 07_trend.ipynb                      climate trend and threshold drift
├── src/
│   └── weather.py            <- shared helper functions used by the notebooks
├── results/                   <- every number quoted in the report, as CSV
```

---

## Getting the data

The raw data is not included in this repository — it is published by New Zealand's Ministry for the Environment (MfE) as open
data:

- [**Daily temperature 30 sites, state, 1909–2022**](https://data.mfe.govt.nz/table/115376/)
- [**Daily rainfall at 30 sites, state, 1960–2022**](https://data.mfe.govt.nz/table/115363/)

Download both as CSV from MfE's data service. Unzip them into
the repository root so that the layout is:

```
.
├── mfe-daily-temperature-30-sites-state-1909-2022-CSV/
│   └── daily-temperature-30-sites-state-1909-2022.csv
├── mfe-daily-rainfall-at-30-sites-state-1960-2022-CSV/
│   └── daily-rainfall-at-30-sites-state-1960-2022.csv
└── ...
```

The folder names above match the defaults produced by the download, so
unzipping into the repository root should be all that is required.

---

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab
```

Run the notebooks in numerical order. Notebook 01 builds `clean_data/`
(not tracked in git — regenerated locally), which the rest depend on; 03
and 04 must run before 05 and 06; 07 needs 05.

Notebook 01 reads the full raw files and takes a few minutes. The rest run
in well under a minute each.

---

## Background

This project began as a technical exercise for a job
application. This repository is a reworked, standalone version of
that analysis: the modelling — seasonal climatology, extreme value theory,
declustering — and the code are unchanged, but everything specific to that
original brief's intended use case has been generalised, so that what's
here is just the statistical method applied to public climate data.

## Use of AI

Coding assistance (GitHub Copilot) was used throughout development. Claude
was used afterwards to help reorganise the notebooks, adapt this repository
from the original project, and to draft the simplified report in
`report/REPORT.md` from the analysis and figures already produced.

## Licence

The code, notebooks and report in this repository are released under the
[MIT Licence](LICENSE).

The underlying climate data is not included here (see "Getting the data"
above) and remains subject to the Ministry for the Environment's own terms
of use as its publisher.
