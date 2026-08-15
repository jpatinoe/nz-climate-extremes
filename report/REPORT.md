# Defining and detecting extreme weather from daily climate data

This report is a plain-language walkthrough of the method in this
repository: how to take a long daily record of temperature and rainfall at
many sites, decide what counts as an extreme observation *for that place
and that time of year*, and turn that decision into a threshold that can be
checked against any future day without redoing any of the statistics.

It intentionally stays lighter than a full research write-up. The goal is
to explain what each notebook does, why each modelling choice was made, and
what the numbers actually mean — not to be exhaustive. The notebooks
themselves are the full working; this is the guide to reading them.

---

## 1. The data

The data is daily temperature and rainfall records from 30 sites across New
Zealand, published as open data by the Ministry for the Environment (MfE):
daily maximum, minimum and average temperature at 30 sites from 1909–2022,
and daily rainfall at 30 sites from 1960–2022.

`notebooks/01_audit.ipynb` checks the raw files before trusting anything
downstream of them: parse every date, check for negative rainfall, check
for days where the minimum temperature is recorded above the maximum, and
check for duplicate site/date records. The data turned out to be in good
shape — the only real issue found was that the published "average
temperature" column is not computed consistently (on about half of days it
matches `(min + max) / 2` exactly, on the rest it doesn't), so the analysis
avoids that column entirely and works from `tmax` directly.

Every site is also reindexed onto a complete daily calendar between its own
first and last observation, so that a missing day shows up as an explicit
gap rather than silently disappearing. This matters later: the declustering
step in Sections 5–6 needs real calendar gaps to correctly separate one
extreme event from the next.

`notebooks/02_explore.ipynb` then looks at what the cleaned data actually
covers, to choose a fair comparison window.

![Data availability by site and variable](figures/data_availability.png)

Rainfall records start later than temperature at most sites, and coverage
is patchy before the 1970s. Requiring at least 90% of sites to report both
variables on the same day gives a usable window of 1972–2022. Within that,
every threshold in this analysis is calibrated on **1991–2020**: the
current WMO 30-year climate normal period. That choice is deliberate — 30
years is long enough to fit stable statistics on rare events, and recent
enough that the result describes current conditions rather than the
climate of a century ago.

The four sites used as worked examples throughout — Hamilton, Christchurch,
Gore and New Plymouth — were picked to cover different climates rather than
for any particular reason tied to them individually: a warm northern site,
a dry eastern-plains site, a cool southern site, and a wetter western site.

![Range of daily maximum temperature observed at each site](figures/tmax_range_by_site.png)

The point of this figure is simply how different "hot" is from place to
place: the hottest day ever recorded at the coolest site in the network is
close to an ordinary summer day at the warmest one. Any single, nationwide
number for "an extreme temperature" would be meaningless. That is the
motivation for everything that follows.

---

## 2. Modelling the seasonal cycle

### 2.1 Why a Fourier series

`notebooks/03_climatology_temperature.ipynb` builds a model of what a
*normal* day looks like, for a given site, on a given day of the year. The
model is a truncated Fourier series in the "seasonal angle" θ (θ runs from
0 to 2π once per year):

```
m(θ) = β₀ + Σ_{k=1}^{K} [aₖ cos(kθ) + bₖ sin(kθ)]
```

Two reasons for this specific form, over the more obvious alternative of a
monthly average:

- **It is periodic by construction.** 31 December and 1 January join up
  smoothly. A day-of-year dummy variable, or a monthly step function, has a
  seam at the year boundary that a Fourier series doesn't.
- **It is a linear model.** The same design matrix (the same set of
  `cos`/`sin` columns) can be fitted by ordinary least squares for the mean,
  or by quantile regression for any quantile. That second point matters a
  lot here, because a threshold that only tracks the *average* day tells
  you nothing about how wide the distribution is on either side of it.

`K = 3` harmonics is used throughout — enough to capture the shape of the
seasonal cycle (the annual swing plus some finer structure) without
over-fitting to noise. This is a genuinely tunable choice; the notebooks
don't claim it's the only reasonable one, just that it works well across
all 30 sites and is simple enough to inspect by eye.

![Fourier fit of the seasonal mean, Hamilton](figures/temp_mean_fit_hamilton.png)

### 2.2 The mean is not what matters — the quantiles are

The mean fit above looks good, but an extreme-weather threshold has to live
in the tail of the distribution, not at its centre. So the same design
matrix is refit by **quantile regression** at several levels (5th, 50th,
95th, 96th, 97th, 98th, 99th percentile):

![Seasonal quantiles of daily maximum temperature, Hamilton](figures/temp_quantiles_hamilton.png)

If the whole distribution just moved up and down with the seasons, the gap
between (say) the median and the 95th percentile would be constant, and a
fixed offset from the seasonal mean would be an adequate threshold. It
isn't constant — the tail is wider at some times of year than others, and
that width differs between sites:

![Seasonal upper-tail spread, all sites](figures/temp_tail_gap_all_sites.png)

At Hamilton the gap between the median and the 95th percentile swings
between about 2.6 °C and 4.0 °C over the year. At Christchurch it swings
between about 6.3 °C and 9.4 °C — more than double. This is the first
concrete argument in the analysis for modelling the quantile directly,
rather than a fixed margin above a seasonal average: a single "how far
above normal counts as extreme" number cannot be right for both a place
where the tail barely moves and one where it swings by several degrees.

### 2.3 Rainfall needs two models, not one

`notebooks/04_climatology_rainfall.ipynb` handles rainfall differently,
because its distribution looks nothing like temperature's. At a typical
site, roughly two-thirds of days record less than 1 mm of rain — the
distribution is a spike at zero plus a long right tail, not something a
single quantile curve describes well.

The standard fix, used here, is to split the question in two:

- **Model 1 (occurrence).** Does it rain at all? A day counts as *wet* if
  it records at least 1 mm (a conventional cutoff, not a physical
  constant). This is fitted as a logistic regression on the same Fourier
  basis as before, predicting the probability of a wet day.
- **Model 2 (intensity).** *Given* that it's a wet day, how much rain
  falls? This is quantile regression again, fitted on the wet days only.

![Seasonal probability of a wet day, Hamilton](figures/rain_pwet_hamilton.png)

![Seasonal wet-day rainfall quantiles, all sites](figures/rain_quantiles_grid.png)

Both the chance of rain and, separately, how hard it rains when it does,
vary through the year — and the *shape* of that variation differs from
site to site (some sites are seasonally dry, others are dry year-round).
One consequence worth flagging early: because the intensity model only
applies to wet days, a rainfall threshold from Model 2 has to be read
together with Model 1. A given millimetre threshold is a much rarer event
in a month when rain has a 15% chance of occurring than in a month when it
has a 60% chance, even though the trigger value is identical.

---

## 3. From "rare" to "extreme": extreme value theory

Being in the top 2% of days (a seasonal 98th-percentile crossing) is rare,
but rare is not the same as extreme in the sense that matters for a
warning system — a lot of "top 2%" days are just ordinary warm days. To go
from a percentile to an actual probability statement about *how far* above
normal a day can plausibly go, `notebooks/05_alert_temperature.ipynb` and
`06_alert_rainfall.ipynb` apply **extreme value theory**.

The relevant result (the Pickands–Balkema–de Haan theorem) says that for a
high enough threshold *u*, the excesses `Y = X - u` above it are well
approximated by a **generalised Pareto distribution (GPD)**:

```
P(Y > y) = (1 + ξ · y/σ)^(-1/ξ)
```

Two parameters describe the shape of the tail: `ξ` (heavier tail if
positive, a bounded tail with a finite endpoint if negative, an
exponential-like tail if close to zero) and `σ`, a scale in the units of
the variable.

### 3.1 Choosing the threshold

"High enough" is the part that needs judgement, not just a formula. Two
standard diagnostics are used together:

- **Mean residual life.** Under a GPD, the average size of the excess above
  a threshold should increase linearly with the threshold. Plotting this
  and looking for where the curve straightens out gives a lower bound on a
  workable threshold.
- **Parameter stability.** Once the GPD approximation is valid, the fitted
  shape parameter ξ should stay roughly constant as the threshold is raised
  further — if it's still drifting, the threshold isn't high enough yet.

![Mean residual life diagnostic, Hamilton temperature](figures/temp_mrl_hamilton.png)

![GPD parameter stability across candidate thresholds, Hamilton](figures/temp_gpd_stability_hamilton.png)

Because the threshold here moves with the season, the diagnostics are
applied to the excesses above each candidate *seasonal* quantile, not a
single fixed number. The seasonal 98th percentile (`q98`) turns out to be
the lowest level at which the mean residual life curve is acceptably
straight while still leaving several hundred exceedances to fit — and this
holds consistently across all four example sites, not just Hamilton.

### 3.2 A heatwave is one event, not five

Plotting the exceedance days in time shows they don't arrive independently
— they cluster into runs, because the weather systems that cause them
persist for several days:

![Exceedances during a sample period, showing clustering](figures/temp_exceedances_hamilton.png)

Treating every exceedance day as a separate, independent event would both
overstate how often extremes really occur and generate repeated
notifications for what is really one ongoing event. **Declustering** fixes
this: a new cluster starts only after a run of at least *r* consecutive
non-exceeding days has passed. Testing several values of *r* and looking
for where the resulting event rate stops changing much gives `r = 3 days`
for the temperature alert — which also happens to line up with the typical
persistence of a synoptic weather system, so it's not just a statistical
artefact. Each cluster is then represented by its single most extreme day
(the conservative choice: taking the maximum keeps the observation and its
own threshold on the same row).

This declustering step genuinely changes the numbers. At Hamilton, the raw
(non-declustered) fit implies an excess of about 1.4 °C above the seasonal
q98 for a "once a year" event; after declustering, it's about 1.16 °C. The
declustered number is the honest one — fewer, better-defined independent
events per year means the level that's crossed once a year is somewhat
less extreme than a series that double- or triple-counts heatwave days.

### 3.3 Turning severity into a threshold

With the GPD fitted to the cluster maxima, the question can be inverted:
instead of asking "how extreme is 31 °C", the model answers "what
temperature is exceeded, on average, about once a year at this site and
this time of year?" That's a number a threshold can be built from directly.

![Extreme-heat threshold curve, Hamilton](figures/temp_alert_threshold_hamilton.png)

A day is then labelled extreme if:

```
Tmax(day) > q98(θ) + y
```

where `y` is the GPD excess corresponding to a chosen target rate (e.g. one
independent event per year), and both terms on the right are known in
advance from the fitted model — nothing needs to be refit to evaluate a new
day. Because both the seasonal quantile and the GPD parameters can be
computed for any day of the year in advance, the whole thing collapses into
a 366-row lookup table per site (`results/temp_alert_thresholds.csv`), one
row per calendar date including 29 February.

Applying the fitted threshold back over the historical record as a sanity
check (a backtest) confirms it fires close to the design rate:

![Backtest of the extreme-heat threshold, Hamilton](figures/temp_backtest_hamilton.png)

Because the GPD gives a full probability curve rather than a single cutoff,
it's easy to offer several tiers at once rather than one blunt yes/no
threshold — for example "Watch" at 2 events/year, "Warning" at 1
event/year, "Severe" at 1-in-5-years. At Hamilton those correspond to
excesses of roughly +0.6 °C, +1.2 °C and +2.4 °C above the seasonal q98
respectively, and the observed historical rate at each tier lands close to
its target, which is the check that the calibration is working as
intended.

### Results across the four example sites

| Site | Independent extreme-heat events / yr | ξ (shape) | Excess above q98 for a 1/yr event |
|---|---|---|---|
| Hamilton | 4.8 | 0.036 | 1.16 °C |
| Christchurch | 6.0 | −0.075 | 2.13 °C |
| Gore | 5.7 | −0.077 | 1.90 °C |
| New Plymouth | 5.2 | 0.075 | 1.30 °C |

The event rate and the excess needed for a given rate both vary by site,
even though every site uses the identical procedure and the identical
seasonal threshold level (q98) and run length (3 days). That
site-to-site variation is the point — it's exactly the location-dependence
that a single national threshold would miss.

---

## 4. The rainfall version, and why it's different

`notebooks/06_alert_rainfall.ipynb` repeats the same four-step recipe
(threshold selection → GPD fit → decluster → invert to a target rate) for
rainfall, using the wet-day intensity model (`wet_q98`) from Section 2.3 as
the seasonal threshold. Three things make it a meaningfully different
exercise from the temperature case, and are worth being upfront about:

1. **It's conditional on a wet day.** A day only reaches the threshold if
   it's already wet, so the alert threshold has to be read alongside the
   occurrence model — a heavy-rain threshold crossed on a day when rain is
   unlikely is a much rarer combination than the same threshold crossed on
   a day when rain is likely.

   ![Extreme-rainfall threshold and the occurrence-model context, Hamilton](figures/rain_alert_threshold_hamilton.png)

2. **The sample is smaller.** A wet-day 98th percentile is 2% of *wet*
   days, not 2% of all days, so there are fewer exceedances to fit a GPD
   to — a few dozen per site over 30 years, against a few hundred for
   temperature. The GPD parameters are correspondingly less precisely
   estimated, and that uncertainty should be kept in mind when reading the
   thresholds.

3. **The fitted tail is bounded at most sites.** The shape parameter ξ came
   out negative (implying a finite upper endpoint in the fitted
   distribution) at three of the four example sites, unlike temperature
   where it sat close to zero. This is a property of the fitted 30-year
   sample, not necessarily a physical claim about a hardest-possible
   rainfall day, and it means longer-horizon return levels for rainfall
   deserve more caution than the equivalent temperature numbers.

One thing that *is* simpler for rainfall: heavy-rain days cluster much less
than hot days do. The extremal index (roughly, the fraction of exceedance
days that represent genuinely independent events) came out around 0.91–0.94
for rainfall, versus 0.64–0.81 for temperature — a downpour is usually a
single-day event, where a heatwave persists for several. The same 3-day
run length is kept for consistency between the two alerts, but it barely
changes the rainfall result either way.

### Results across the four example sites

| Site | Wet days in baseline | Independent extreme-rain events / yr | Threshold range (mm) |
|---|---|---|---|
| Hamilton | 35% of days | 2.4 | 39–65 |
| Christchurch | 23% of days | 1.6 | 30–46 |
| Gore | 39% of days | 2.8 | 22–42 |
| New Plymouth | 39% of days | 2.8 | 46–64 |

---

## 5. Does this survive a changing climate?

Every threshold above is calibrated on a *fixed* 1991–2020 baseline. That's
deliberate — it's what makes the thresholds reproducible and lets a table
be published in advance — but it bakes in an assumption: that 1991–2020 is
a reasonable description of the climate the thresholds will be evaluated
against going forward. `notebooks/07_trend.ipynb` checks that assumption
directly, by extending the seasonal model with a linear time term and
estimating its size at every site, both for the mean and for the 98th
percentile specifically (the tail is what the threshold actually depends
on, so a trend in the mean alone isn't the relevant question).

Across the network, the median site shows a warming trend of roughly
0.2 °C per decade in daily maximum temperature, with the four example
sites all warming (Hamilton +0.19, Christchurch +0.18, Gore +0.26, New
Plymouth +0.22 °C/decade in the mean; broadly similar at the 98th
percentile). Because the GPD scale parameter for heat is on the order of a
fraction of a degree, a drift of a few tenths of a degree per decade is not
a small perturbation relative to the width of the tail:

![Alert rate drift if the threshold is never recalibrated](figures/trend_alert_drift.png)

At Hamilton, a threshold frozen on the 1991–2020 baseline and never
refreshed would drift from its 1-event-per-year design rate to roughly 1.6
events/year after 20 years, and over 2 events/year after 30 — more than
double the intended rate, from the same fixed number.

This doesn't change the *definition* being used ("a day whose value exceeds
the seasonal 98th percentile by the GPD excess for a chosen event rate" is
unchanged by warming), but it does mean the definition needs an operating
procedure attached to it: the reference baseline should be refreshed on a
schedule, and the realised alert rate should be monitored against its
design rate as a simple drift detector. Rainfall intensity trends were also
checked and came out much noisier and inconsistent in sign across sites —
there isn't a confident signal either way in this data, so no trend
adjustment is applied to the rainfall thresholds.

---

## 6. Assumptions and limitations, stated plainly

- **The 1 mm wet-day cutoff and the q98 threshold level are conventions,
  not physical constants.** They were chosen because the diagnostics
  supported them at every example site, not derived from first principles.
  A different, defensible analysis could choose q97 or q99 instead.
- **The GPD fits at high thresholds are based on a few hundred points for
  temperature and a few dozen for rainfall.** These are workable sample
  sizes for a 30-year baseline but not large ones; confidence intervals on
  the fitted ξ and σ would be wider than the point estimates alone suggest.
- **Only four of the 30 sites are worked through in full** in
  notebooks 05–07, chosen for climate diversity. The seasonal climatology
  in notebooks 03–04 is fitted at all 30, so extending the alert pipeline
  to the rest is mechanical, not a new analysis.
- **The rainfall threshold is conditional on a wet day** and needs the
  occurrence model alongside it to be interpreted correctly on its own — see
  Section 4.
- **The 30 sites are a sparse network.** Nothing here interpolates between
  sites; a location without its own station has no threshold defined for
  it without an external step (e.g. a gridded reanalysis product).
- **A fixed baseline drifts out of calibration over time**, as shown in
  Section 5, and needs a recalibration schedule to stay accurate.

---

## 7. Summary

The core idea is small enough to state in one sentence: model what's normal
as a function of season and location, then use extreme value theory on the
excesses above a high seasonal quantile to turn "rare" into a genuine
probability statement, decluster so that one prolonged event isn't counted
several times, and invert the resulting model to pick a threshold by
target event rate rather than by an arbitrary number. Everything else in
this repository — the data cleaning, the diagnostics for choosing the
threshold and run length, the site-by-site results, the trend check — is in
service of making that one idea concrete, reproducible, and checked against
real data at more than one location.
