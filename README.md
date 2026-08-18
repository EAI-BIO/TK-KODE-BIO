# TK-KODE v4.0

Longitudinal biomarker progression modeling and clinical-trial sample-size
planning. Parent entity: Élite Architecture Intelligence Inc. (E.A.I. Bio™).

## What's new in v4.0

The file you had (internally labeled v3) detected floor-plateaued
(censored) biomarker readings but then **dropped them entirely** before
fitting — the audit trail said "excluded," not "modeled." v4.0 fits those
points properly instead:

- **Tobit left-censored MLE** for any subject with floor-censored visits.
  Points at/below the detected floor are treated as `y <= floor`
  observations (contributing a Gaussian log-CDF term to the likelihood)
  rather than being thrown away or treated as exact measurements.
- **Numerical-Hessian covariance** for Tobit fits — a central
  finite-difference Hessian of the negative log-likelihood, inverted, rather
  than trusting the optimizer's own internal low-rank Hessian approximation.
- **Per-subject fault isolation** — `run_all()` now catches and logs an
  unexpected error on one subject instead of aborting the whole cohort run.
- **AICc small-sample boundary fix** (carried from v3.1) — 3-visit subjects
  no longer silently default to whichever model is listed first.

See the docstring at the top of `TK-KODE.py` for the full changelog.

## Install

```bash
pip install -r requirements.txt
```

## Run the demo

```bash
python TK-KODE.py
```

Runs a bundled synthetic cohort (including a floor-plateaued subject) through
cleaning, Tobit/NLS fitting, sample-size calculation, a sensitivity grid, and
a directional-bounds check, and prints results to stdout.

## Run the tests

```bash
pytest test_tk_kode.py -v
```

15 tests covering: the AICc small-sample fix, Tobit censoring behavior
(triggers correctly, doesn't trigger when not needed, fully-censored
subjects get flagged rather than silently trusted), data-cleaning edge
cases, per-subject fault isolation, and sample-size math sanity checks.

## Basic usage

```python
from importlib.util import spec_from_file_location, module_from_spec
# or, if you rename the file to a valid module name: import tk_kode

opt = TKKodeOptimizer(
    your_dataframe,           # columns: subject_id, visit_date, measurement_value
    measurement_name="eGFR",
    measurement_unit="mL/min/1.73m^2",
    progression_direction="decline",   # "decline" | "growth" | "any"
    measurement_floor=None,            # auto-detected if cohort has >=20 rows
)
opt.clean_and_transform()
opt.run_all()

trial_design = opt.compute_required_sample_size(
    target_power=0.80, alpha=0.05, therapeutic_efficacy=0.30,
    annual_dropout_rate=0.15, trial_duration_years=2.0,
)
sensitivity = opt.compute_sensitivity_grid()
opt.plot_subject_fits("out/plots")          # requires matplotlib
opt.generate_markdown_report("out/report.md", trial_design, sensitivity)
opt.export_json("out/results.json")
```

`TKKodeOptimizerV3` is kept as a backward-compatible alias for
`TKKodeOptimizer`.

## What this is not

- **Not a regulatory submission by itself.** Any use in an actual protocol
  or statistical analysis plan needs sign-off from a biostatistician who can
  evaluate whether the candidate models and assumptions genuinely fit the
  disease and dataset in question.
- **The sample-size formula is an approximation** — a standard two-arm,
  continuous-outcome formula using central t/z critical values, not an
  exact noncentral-t power calculation. It also assumes independent,
  roughly normal per-subject rates and equal allocation; it does not model
  covariates, stratification, or interim analyses.
- **Tobit MLE here assumes one constant floor and Gaussian residuals.** A
  biomarker with a different censoring mechanism (right-censoring,
  informative dropout, etc.) needs a different model — this doesn't
  generalize to those automatically.
- Model selection (AICc) chooses among four fixed candidate shapes
  (exponential decay, linear, sqrt-area-scaling, power law). If the true
  biology doesn't resemble any of these, the "best" of the four is still
  just the best of four wrong answers — worth a visual check via
  `plot_subject_fits()` before trusting it.
