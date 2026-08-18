"""
TK-KODE v4.0 (Enterprise Audit Grade) - Generalized Longitudinal Biomarker Optimizer
Parent Entity: Élite Architecture Intelligence Inc. (E.A.I. Bio™)

CHANGELOG v4.0 (major, builds on v3.1):
  - NEW: Real Tobit left-censored Maximum Likelihood Estimation for
    floor-plateaued visits. Previously (v3) these points were detected but
    then dropped entirely before fitting. They are now fit via a proper
    censored-likelihood model (Gaussian log-PDF for observed points, Gaussian
    log-CDF for points at/below the floor), so a plateau still informs the
    trajectory instead of being discarded. Falls back to plain NLS
    automatically when there is no censoring, or if the Tobit optimizer fails
    to converge (logged, and the affected subject is flagged
    low_confidence so it doesn't silently enter the cohort estimate).
  - NEW: Standard errors for Tobit-fitted models now come from a numerical
    (central finite-difference) Hessian of the negative log-likelihood at
    the optimum, inverted to the observed-information covariance matrix --
    rather than relying on the L-BFGS-B optimizer's own internal low-rank
    Hessian approximation, which is not a reliable uncertainty estimate.
  - NEW: run_all() now isolates per-subject failures (logs and records a
    status message) instead of letting one bad subject abort the whole
    cohort run.
  - NEW: flag_low_confidence_fit now also triggers when Tobit MLE had to
    fall back to censoring-blind NLS, or when fewer than 2 non-censored
    points are available -- both are cases where you should not trust the
    fitted rate at face value.
  - Carries forward the v3.1 AICc small-sample-boundary fix (see prior
    changelog in version control history).

Key Statistical & Architectural Implementations:
  1. RAW-SPACE FITTING: Fits all models in original measurement units.
     Uses scipy.optimize.curve_fit (NLS) when there is no floor-censoring,
     or Tobit left-censored MLE when there is.
  2. DYNAMIC DIRECTIONAL BOUNDS: Enforces physical parameter bounds based on
     the `progression_direction` parameter ("decline", "growth", or "any").
  3. SMALL-SAMPLE CORRECTED AIC (AICc): Falls back to plain AIC when the
     finite-sample correction term is undefined (n_points <= n_params + 1),
     so model comparison never silently defaults to an arbitrary model.
  4. DELTA-METHOD VARIANCE PROPAGATION: Propagates the fitted covariance
     matrix (NLS Jacobian-based, or numerical-Hessian for Tobit) through a
     finite-difference gradient to estimate standard errors for the
     1-year projected percent change.
  5. DERSIMONIAN-LAIRD RANDOM-EFFECTS SHRINKAGE: Pulls individual patient
     rates toward the cohort mean weighted by delta-method precision.
  6. FLOOR-CENSORING VIA TOBIT MLE: Auto-detects biological/instrument
     measurement floors and models plateaued points as left-censored
     observations rather than discarding them.
  7. ATTRITION-ADJUSTED SAMPLE SIZE: Approximate two-arm sample size using
     Studentized t critical values (for small N) and multi-year dropout
     rates. This is a standard-formula approximation (central t/z critical
     values), not an exact noncentral-t power calculation.
  8. SENSITIVITY MATRIX & REPORTING: Generates multi-power/efficacy sample
     size grids, diagnostic matplotlib plots, and an executive Markdown
     SAP-style report.

KNOWN LIMITATIONS / WHAT THIS IS NOT:
  - This is statistical tooling, not a regulatory submission by itself. Any
    use in an actual protocol or SAP needs sign-off from a biostatistician
    who can evaluate whether the candidate models and assumptions fit the
    specific disease and dataset.
  - The sample-size formula assumes roughly normal, independent per-subject
    rates and equal allocation; it does not model covariates, stratification,
    or interim analyses.
  - Tobit MLE here assumes a single, constant floor value across the cohort
    and Gaussian residuals; a biomarker with a different censoring mechanism
    (e.g. right-censoring, informative dropout) would need a different model.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from scipy import stats, optimize

from typing import Union, Dict, Any, List, Optional, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

logger = logging.getLogger("TK-KODE-v4")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

MIN_MEASUREMENT_VALUE = 1e-6
MIN_COHORT_FOR_SAMPLE_SIZE = 3
SMALL_COHORT_WARNING_THRESHOLD = 10
AIC_AMBIGUITY_MARGIN = 2.0
FLOOR_DETECTION_QUANTILE = 0.02


# ---------------------------------------------------------------------------
# STATISTICAL AUXILIARY FUNCTIONS
# ---------------------------------------------------------------------------

def _aicc(n_points: int, residual_sum_sq: float, n_params: int = 2) -> float:
    """
    Calculates Small-Sample Corrected Akaike Information Criterion (AICc).

    FIX (v3.1): the AICc finite-sample correction term is only mathematically
    defined when n_points > n_params + 1 (its denominator is n_points - n_params - 1).
    The original code returned np.inf whenever that condition failed -- which
    includes n_points == n_params + 1 (e.g. exactly 3 visits for a 2-parameter
    model). Because ALL candidate models hit that same guard simultaneously,
    every model tied at aicc == inf, and Python's stable sort silently kept
    whichever model happened to be listed first in DEFAULT_CANDIDATE_MODELS
    (exponential_decay) -- regardless of which model actually fit the data
    best. Model selection was effectively disabled for exactly this case,
    which is one of the most common small-cohort visit counts in practice.

    Fix: always compute the plain (uncorrected) AIC, and only add the
    small-sample correction term when it is mathematically defined. This lets
    model comparison keep working at the n_points == n_params + 1 boundary
    instead of collapsing to an arbitrary tie.
    """
    if residual_sum_sq <= 0:
        return -np.inf
    rss_bounded = max(residual_sum_sq, 1e-12)
    aic = n_points * np.log(rss_bounded / n_points) + 2.0 * n_params
    if n_points > n_params + 1:
        correction = (2.0 * n_params * (n_params + 1.0)) / (n_points - n_params - 1.0)
        return aic + correction
    return aic


def _delta_method_rate_se(
    model_obj: Any,
    params: np.ndarray,
    pcov: np.ndarray,
    baseline_t: float,
    eps: float = 1e-5
) -> float:
    """
    Computes exact standard error of the 1-year projected percent change using
    First-Order Taylor Series Delta Method: Var(g) = grad(g)^T * Cov * grad(g).
    """
    if pcov is None or np.any(np.isnan(pcov)) or np.any(np.isinf(pcov)):
        return np.nan

    def g(p: np.ndarray) -> float:
        v0 = model_obj.value_at(p, baseline_t)
        v1 = model_obj.value_at(p, baseline_t + 1.0)
        if v0 <= 0 or not np.isfinite(v0) or not np.isfinite(v1):
            return np.nan
        return (v1 - v0) / v0 * 100.0

    g_base = g(params)
    if np.isnan(g_base):
        return np.nan

    n_params = len(params)
    grad = np.zeros(n_params)

    for i in range(n_params):
        p_plus = params.copy()
        p_minus = params.copy()
        delta = max(abs(params[i]) * eps, eps)
        p_plus[i] += delta
        p_minus[i] -= delta

        g_plus = g(p_plus)
        g_minus = g(p_minus)

        if np.isnan(g_plus) or np.isnan(g_minus):
            return np.nan

        grad[i] = (g_plus - g_minus) / (2.0 * delta)

    var_g = float(grad @ pcov @ grad)
    return np.sqrt(var_g) if var_g > 0 else np.nan


# ---------------------------------------------------------------------------
# CANDIDATE PROGRESSION MODELS (WITH DYNAMIC DIRECTIONAL BOUNDS)
# ---------------------------------------------------------------------------

class ProgressionModel:
    name: str = "base"
    n_params: int = 2

    def _initial_guess_and_bounds(
        self, t: np.ndarray, y: np.ndarray, direction: str = "decline"
    ) -> Tuple[Tuple[float, ...], Tuple[Tuple[float, ...], Tuple[float, ...]]]:
        raise NotImplementedError

    def _func(self, t: np.ndarray, *params: float) -> np.ndarray:
        raise NotImplementedError

    def value_at(self, params: np.ndarray, t: float) -> float:
        return float(self._func(np.array([t]), *params)[0])

    # -- Public entry point ------------------------------------------------

    def fit(
        self,
        t: np.ndarray,
        y: np.ndarray,
        censored_mask: Optional[np.ndarray] = None,
        floor_val: Optional[float] = None,
        direction: str = "decline",
    ) -> Dict[str, Any]:
        """
        Fits the model to (t, y). If any points are flagged as floor-censored
        and a floor value is known, fits via Tobit left-censored Maximum
        Likelihood Estimation instead of plain least squares, so censored
        visits inform the fit (through their likelihood of being <= the
        floor) rather than being dropped or treated as exact measurements.
        """
        p0, bounds = self._initial_guess_and_bounds(t, y, direction=direction)
        has_censoring = (
            censored_mask is not None
            and floor_val is not None
            and bool(np.any(censored_mask))
        )
        if not has_censoring:
            return self._fit_nls(t, y, p0, bounds)
        return self._fit_tobit(t, y, censored_mask, floor_val, p0, bounds)

    # -- Plain NLS -----------------------------------------------------------

    def _fit_nls(
        self, t: np.ndarray, y: np.ndarray, p0: Tuple[float, ...], bounds: Tuple[Tuple[float, ...], Tuple[float, ...]]
    ) -> Dict[str, Any]:
        try:
            popt, pcov = optimize.curve_fit(self._func, t, y, p0=p0, bounds=bounds, maxfev=5000)
        except (RuntimeError, ValueError) as e:
            raise RuntimeError(f"{self.name} NLS fit failed: {e}")

        predicted = self._func(t, *popt)
        resid = y - predicted
        rss = float(np.sum(resid ** 2))
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = 1.0 - (rss / tss) if tss > 0 else np.nan

        return {
            "params": popt,
            "pcov": pcov,
            "predicted": predicted,
            "residual_sum_sq": rss,
            "r_squared": r_squared,
            "n_points": len(t),
            "used_tobit": False,
            "tobit_fallback_reason": None,
        }

    # -- Tobit left-censored MLE ---------------------------------------------

    def _fit_tobit(
        self,
        t: np.ndarray,
        y: np.ndarray,
        censored_mask: np.ndarray,
        floor_val: float,
        p0: Tuple[float, ...],
        bounds: Tuple[Tuple[float, ...], Tuple[float, ...]],
    ) -> Dict[str, Any]:
        sigma_init = max(float(np.std(y)), 0.1)
        p0_mle = np.append(np.asarray(p0, dtype=float), sigma_init)
        lo = list(bounds[0]) + [1e-6]
        hi = list(bounds[1]) + [np.inf]
        bounds_mle = list(zip(lo, hi))
        uncens_idx = ~censored_mask
        cens_idx = censored_mask

        def neg_log_lik(p_and_sigma: np.ndarray) -> float:
            params = p_and_sigma[:-1]
            sigma = max(p_and_sigma[-1], 1e-6)
            pred = self._func(t, *params)
            if not np.all(np.isfinite(pred)):
                return 1e10

            ll_uncens = (
                -0.5 * np.log(2.0 * np.pi * sigma ** 2)
                - ((y[uncens_idx] - pred[uncens_idx]) ** 2) / (2.0 * sigma ** 2)
            )
            z = (floor_val - pred[cens_idx]) / sigma
            cdf_val = np.clip(stats.norm.cdf(z), 1e-300, 1.0)
            ll_cens = np.log(cdf_val)

            total = float(np.sum(ll_uncens) + np.sum(ll_cens))
            return -total if np.isfinite(total) else 1e10

        res = optimize.minimize(neg_log_lik, p0_mle, method="L-BFGS-B", bounds=bounds_mle)

        fallback_reason: Optional[str] = None
        if not res.success or not np.all(np.isfinite(res.x)):
            # Derivative-free retry before giving up on Tobit entirely.
            res_retry = optimize.minimize(neg_log_lik, p0_mle, method="Nelder-Mead")
            if res_retry.success and np.all(np.isfinite(res_retry.x)):
                res = res_retry
            else:
                fallback_reason = "tobit_mle_nonconvergent_used_nls_ignoring_censoring"
                logger.warning(
                    "%s: Tobit MLE did not converge for this subject; falling back to "
                    "plain NLS, which IGNORES floor-censoring for this fit.",
                    self.name,
                )
                fallback = self._fit_nls(t, y, p0, bounds)
                fallback["tobit_fallback_reason"] = fallback_reason
                return fallback

        popt = np.asarray(res.x[:-1], dtype=float)

        # Accurate covariance: numerical (central finite-difference) Hessian of
        # the negative log-likelihood at the optimum, inverted to give the
        # observed-information covariance matrix. This is more reliable than
        # relying on the optimizer's own low-rank internal Hessian estimate.
        pcov_full = self._numerical_pcov(neg_log_lik, res.x)
        pcov = pcov_full[:-1, :-1] if pcov_full is not None else None

        predicted = self._func(t, *popt)
        resid = y - predicted
        rss = float(np.sum(resid ** 2))
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r_squared = 1.0 - (rss / tss) if tss > 0 else np.nan

        return {
            "params": popt,
            "pcov": pcov,
            "predicted": predicted,
            "residual_sum_sq": rss,
            "r_squared": r_squared,
            "n_points": len(t),
            "used_tobit": True,
            "tobit_fallback_reason": fallback_reason,
        }

    @staticmethod
    def _numerical_pcov(
        nll_func, x: np.ndarray, rel_eps: float = 1e-4, abs_eps: float = 1e-6
    ) -> Optional[np.ndarray]:
        """Central finite-difference Hessian of nll_func at x, inverted -> covariance."""
        n = len(x)
        steps = np.array([max(abs(xi) * rel_eps, abs_eps) for xi in x])
        hess = np.zeros((n, n))
        try:
            for i in range(n):
                for j in range(i, n):
                    x_pp, x_pm = x.copy(), x.copy()
                    x_mp, x_mm = x.copy(), x.copy()
                    x_pp[i] += steps[i]; x_pp[j] += steps[j]
                    x_pm[i] += steps[i]; x_pm[j] -= steps[j]
                    x_mp[i] -= steps[i]; x_mp[j] += steps[j]
                    x_mm[i] -= steps[i]; x_mm[j] -= steps[j]
                    val = (
                        nll_func(x_pp) - nll_func(x_pm) - nll_func(x_mp) + nll_func(x_mm)
                    ) / (4.0 * steps[i] * steps[j])
                    hess[i, j] = val
                    hess[j, i] = val
            pcov = np.linalg.inv(hess)
            if not np.all(np.isfinite(pcov)) or np.any(np.diag(pcov) < 0):
                return None
            return pcov
        except np.linalg.LinAlgError:
            return None
        except Exception:
            return None


class ExponentialDecayModel(ProgressionModel):
    """y = y0 * exp(-lambda * t)"""
    name = "exponential_decay"

    def _initial_guess_and_bounds(self, t, y, direction="decline"):
        y_safe = np.clip(y, MIN_MEASUREMENT_VALUE, None)
        slope, intercept = stats.linregress(t, np.log(y_safe))[:2]
        p0 = (max(np.exp(intercept), MIN_MEASUREMENT_VALUE), -slope)

        if direction == "decline":
            # lambda >= 0
            bounds = ((MIN_MEASUREMENT_VALUE, 0.0), (np.inf, np.inf))
            p0 = (p0[0], max(p0[1], 0.0))
        elif direction == "growth":
            # lambda <= 0
            bounds = ((MIN_MEASUREMENT_VALUE, -np.inf), (np.inf, 0.0))
            p0 = (p0[0], min(p0[1], 0.0))
        else:
            bounds = ((MIN_MEASUREMENT_VALUE, -np.inf), (np.inf, np.inf))

        return p0, bounds

    def _func(self, t, y0, lam):
        return y0 * np.exp(-lam * t)


class LinearModel(ProgressionModel):
    """y = y0 + slope * t"""
    name = "linear"

    def _initial_guess_and_bounds(self, t, y, direction="decline"):
        slope, intercept = stats.linregress(t, y)[:2]
        p0 = (intercept, slope)

        if direction == "decline":
            # slope <= 0
            bounds = ((-np.inf, -np.inf), (np.inf, 0.0))
            p0 = (p0[0], min(p0[1], 0.0))
        elif direction == "growth":
            # slope >= 0
            bounds = ((-np.inf, 0.0), (np.inf, np.inf))
            p0 = (p0[0], max(p0[1], 0.0))
        else:
            bounds = ((-np.inf, -np.inf), (np.inf, np.inf))

        return p0, bounds

    def _func(self, t, y0, slope):
        return y0 + slope * t


class SquareRootAreaModel(ProgressionModel):
    """sqrt(y) = sqrt(y0) - k * t  => y = max(sqrt(y0) - k*t, 0)^2"""
    name = "sqrt_area_scaling"

    def _initial_guess_and_bounds(self, t, y, direction="decline"):
        y_safe = np.clip(y, 0.0, None)
        slope, intercept = stats.linregress(t, np.sqrt(y_safe))[:2]
        p0 = (max(intercept, 0.0), -slope)

        if direction == "decline":
            # k >= 0
            bounds = ((0.0, 0.0), (np.inf, np.inf))
            p0 = (p0[0], max(p0[1], 0.0))
        elif direction == "growth":
            # k <= 0
            bounds = ((0.0, -np.inf), (np.inf, 0.0))
            p0 = (p0[0], min(p0[1], 0.0))
        else:
            bounds = ((0.0, -np.inf), (np.inf, np.inf))

        return p0, bounds

    def _func(self, t, sqrt_y0, k):
        base = sqrt_y0 - k * t
        return np.clip(base, 0.0, None) ** 2


class PowerLawModel(ProgressionModel):
    """y = a * (t + eps)^b"""
    name = "power_law"

    def _initial_guess_and_bounds(self, t, y, direction="decline"):
        eps = 1e-3
        y_safe = np.clip(y, MIN_MEASUREMENT_VALUE, None)
        slope, intercept = stats.linregress(np.log(t + eps), np.log(y_safe))[:2]
        p0 = (max(np.exp(intercept), MIN_MEASUREMENT_VALUE), slope)

        if direction == "decline":
            # b <= 0
            bounds = ((MIN_MEASUREMENT_VALUE, -np.inf), (np.inf, 0.0))
            p0 = (p0[0], min(p0[1], 0.0))
        elif direction == "growth":
            # b >= 0
            bounds = ((MIN_MEASUREMENT_VALUE, 0.0), (np.inf, np.inf))
            p0 = (p0[0], max(p0[1], 0.0))
        else:
            bounds = ((MIN_MEASUREMENT_VALUE, -np.inf), (np.inf, np.inf))

        return p0, bounds

    def _func(self, t, a, b):
        eps = 1e-3
        return a * (t + eps) ** b


DEFAULT_CANDIDATE_MODELS: List[ProgressionModel] = [
    ExponentialDecayModel(),
    LinearModel(),
    SquareRootAreaModel(),
    PowerLawModel(),
]


# ---------------------------------------------------------------------------
# MAIN ENGINE - ENTERPRISE OPTIMIZER V4
# ---------------------------------------------------------------------------

class TKKodeOptimizer:
    REQUIRED_COLUMNS = ["subject_id", "visit_date", "measurement_value"]

    def __init__(
        self,
        data_source: Union[str, pd.DataFrame],
        measurement_name: str = "biomarker",
        measurement_unit: str = "unit",
        group_column: Optional[str] = None,
        candidate_models: Optional[List[ProgressionModel]] = None,
        measurement_floor: Optional[float] = None,
        progression_direction: str = "decline",
    ):
        """
        progression_direction: Expected biological trajectory shape.
            - "decline": Forces decay/reduction bounds (e.g., eGFR, Retinal EZ width).
            - "growth": Forces progressive increase bounds (e.g., sNfL, Tumor Volume).
            - "any": Allows unconstrained rate fits in either direction.
        """
        if isinstance(data_source, str):
            if not os.path.exists(data_source):
                raise FileNotFoundError(f"Target file path not found: {data_source}")
            self.raw_df: pd.DataFrame = pd.read_csv(data_source)
        elif isinstance(data_source, pd.DataFrame):
            self.raw_df = data_source.copy()
        else:
            raise TypeError("Data source must be a file path string or a pandas DataFrame.")

        missing_cols = [c for c in self.REQUIRED_COLUMNS if c not in self.raw_df.columns]
        if missing_cols:
            raise ValueError(f"Input missing required column(s): {missing_cols}.")
        if group_column and group_column not in self.raw_df.columns:
            raise ValueError(f"group_column='{group_column}' not found in input data.")

        if progression_direction not in ("decline", "growth", "any"):
            raise ValueError("progression_direction must be 'decline', 'growth', or 'any'.")

        self.measurement_name = measurement_name
        self.measurement_unit = measurement_unit
        self.group_column = group_column
        self.candidate_models = candidate_models or DEFAULT_CANDIDATE_MODELS
        self.user_measurement_floor = measurement_floor
        self.progression_direction = progression_direction

        self.clean_df: pd.DataFrame = pd.DataFrame()
        self.per_subject_results: Dict[str, Dict[str, Any]] = {}
        self.standardized_rates: List[float] = []
        self.standardized_rate_errors: List[float] = []
        self.shrunk_rates: List[float] = []
        self.model_usage_counts: Dict[str, int] = {}
        self.data_quality_report: Dict[str, Any] = {}
        self.detected_floor: Optional[float] = None

    def clean_and_transform(self) -> pd.DataFrame:
        n_start = len(self.raw_df)
        df = self.raw_df.copy()

        n_missing = df[self.REQUIRED_COLUMNS].isna().any(axis=1).sum()
        df = df.dropna(subset=self.REQUIRED_COLUMNS).copy()

        parsed_dates = pd.to_datetime(df["visit_date"], errors="coerce")
        n_bad_dates = parsed_dates.isna().sum()
        df = df.assign(visit_date=parsed_dates).dropna(subset=["visit_date"])

        numeric_val = pd.to_numeric(df["measurement_value"], errors="coerce")
        n_non_num = numeric_val.isna().sum()
        df = df.assign(measurement_value=numeric_val).dropna(subset=["measurement_value"])

        n_below_floor_hard = (df["measurement_value"].abs() <= MIN_MEASUREMENT_VALUE).sum()
        df = df[df["measurement_value"].abs() > MIN_MEASUREMENT_VALUE]

        if self.user_measurement_floor is not None:
            self.detected_floor = self.user_measurement_floor
        elif len(df) >= 20:
            self.detected_floor = float(df["measurement_value"].quantile(FLOOR_DETECTION_QUANTILE))
        else:
            self.detected_floor = None

        if self.group_column:
            df = df.assign(group_id=df["subject_id"].astype(str) + "__" + df[self.group_column].astype(str))
        else:
            df = df.assign(group_id=df["subject_id"].astype(str))

        processed_groups = []
        n_single_visit = 0
        n_censored = 0
        floor_eps = max(df["measurement_value"].std() * 0.05, 1e-6) if len(df) and df["measurement_value"].std() else 1e-3

        for gid, group in df.groupby("group_id"):
            group = group.sort_values(by="visit_date").copy()
            if len(group) < 2:
                n_single_visit += 1
            baseline_date = group["visit_date"].iloc[0]
            group["years_from_baseline"] = (group["visit_date"] - baseline_date).dt.days / 365.25

            if self.detected_floor is not None:
                near_floor = (group["measurement_value"] - self.detected_floor).abs() <= floor_eps
                group["at_floor_censored"] = near_floor
                n_censored += int(near_floor.sum())
            else:
                group["at_floor_censored"] = False

            processed_groups.append(group)

        self.clean_df = pd.concat(processed_groups, ignore_index=True) if processed_groups else pd.DataFrame()

        self.data_quality_report = {
            "rows_in_raw_input": n_start,
            "rows_dropped_missing_required_fields": int(n_missing),
            "rows_dropped_unparseable_date": int(n_bad_dates),
            "rows_dropped_non_numeric_measurement": int(n_non_num),
            "rows_dropped_below_hard_floor": int(n_below_floor_hard),
            "subjects_with_single_visit_only": n_single_visit,
            "detected_measurement_floor": self.detected_floor,
            "points_flagged_as_floor_censored": n_censored,
            "rows_in_clean_output": len(self.clean_df),
            "configured_progression_direction": self.progression_direction,
        }
        return self.clean_df

    def unique_group_ids(self) -> List[str]:
        return sorted(self.clean_df["group_id"].unique().tolist()) if not self.clean_df.empty else []

    def model_progression(self, group_id: str) -> Dict[str, Any]:
        subset = self.clean_df[self.clean_df["group_id"] == group_id]

        if len(subset) < 2:
            res = {"status": f"{group_id}: insufficient visits (need >=2)."}
            self.per_subject_results[group_id] = res
            return res

        t = subset["years_from_baseline"].to_numpy()
        y = subset["measurement_value"].to_numpy()
        censored_mask = (
            subset["at_floor_censored"].to_numpy()
            if "at_floor_censored" in subset
            else np.zeros(len(t), dtype=bool)
        )
        n_censored = int(np.sum(censored_mask))
        n_uncensored = len(t) - n_censored

        fit_results = []
        for model in self.candidate_models:
            try:
                fr = model.fit(
                    t, y,
                    censored_mask=censored_mask,
                    floor_val=self.detected_floor,
                    direction=self.progression_direction,
                )
                aicc_val = _aicc(fr["n_points"], fr["residual_sum_sq"], n_params=model.n_params)
                fit_results.append({"model": model, "name": model.name, "aicc": aicc_val, **fr})
            except (RuntimeError, ValueError) as e:
                logger.warning("%s: %s fit failed (%s); skipping this candidate model.", group_id, model.name, e)
                continue

        if not fit_results:
            res = {"status": f"{group_id}: optimization failed for all candidate models."}
            self.per_subject_results[group_id] = res
            return res

        fit_results.sort(key=lambda r: r["aicc"])
        best = fit_results[0]
        competitive = [r["name"] for r in fit_results if r["aicc"] - best["aicc"] <= AIC_AMBIGUITY_MARGIN]

        # Standardize rate to 1-year projected percent change from baseline
        baseline_t = float(np.min(t))
        y0 = best["model"].value_at(best["params"], baseline_t)
        y1 = best["model"].value_at(best["params"], baseline_t + 1.0)

        pct_change_1yr = (y1 - y0) / y0 * 100.0 if (y0 > 0 and np.isfinite(y0) and np.isfinite(y1)) else np.nan

        # Exact Delta-Method Standard Error Calculation
        delta_se = _delta_method_rate_se(best["model"], best["params"], best["pcov"], baseline_t)

        censoring_ignored = bool(best.get("tobit_fallback_reason"))
        low_confidence = (
            best["n_points"] < 4
            or n_uncensored < 2
            or (not np.isnan(best["r_squared"]) and best["r_squared"] < 0.5)
            or not np.isfinite(pct_change_1yr)
            or np.isnan(delta_se)
            or censoring_ignored
        )

        result = {
            "group_id": group_id,
            "n_visits_total": int(len(subset)),
            "n_points_tobit_censored": n_censored,
            "used_tobit_mle": bool(best.get("used_tobit", False)),
            "tobit_fallback_reason": best.get("tobit_fallback_reason"),
            "best_model": best["name"],
            "best_model_r_squared": None if np.isnan(best["r_squared"]) else best["r_squared"],
            "standardized_1yr_pct_change": None if np.isnan(pct_change_1yr) else pct_change_1yr,
            "delta_method_standard_error": None if np.isnan(delta_se) else delta_se,
            "all_models_ranked": [{"model": r["name"], "aicc": r["aicc"]} for r in fit_results],
            "model_selection_ambiguous": len(competitive) > 1,
            "flag_low_confidence_fit": bool(low_confidence),
        }
        self.per_subject_results[group_id] = result

        if not low_confidence:
            self.standardized_rates.append(pct_change_1yr)
            self.standardized_rate_errors.append(delta_se)
            self.model_usage_counts[best["name"]] = self.model_usage_counts.get(best["name"], 0) + 1

        return result

    def run_all(self) -> None:
        """Fits every subject/group. A single subject's unexpected error is
        isolated and logged rather than aborting the whole cohort run."""
        for gid in self.unique_group_ids():
            try:
                self.model_progression(gid)
            except Exception as e:  # noqa: BLE001 - intentional catch-all isolation boundary
                logger.error("Unexpected error processing %s: %s", gid, e)
                self.per_subject_results[gid] = {"status": f"{gid}: unexpected error - {e}"}
        self._apply_empirical_bayes_shrinkage()

    def _apply_empirical_bayes_shrinkage(self) -> None:
        """DerSimonian-Laird Random-Effects Shrinkage with Delta-Method Precision Weights."""
        rates = np.array(self.standardized_rates, dtype=float)
        errs = np.array(self.standardized_rate_errors, dtype=float)
        self.shrunk_rates = []

        if len(rates) < 2:
            self.shrunk_rates = list(rates)
            return

        valid_mask = np.isfinite(errs) & (errs > 0)
        if valid_mask.sum() < 2:
            self.shrunk_rates = list(rates)
            return

        median_err = np.median(errs[valid_mask])
        errs_filled = np.where(valid_mask, errs, median_err)

        within_var = errs_filled ** 2
        w_fixed = 1.0 / within_var
        grand_mean_fixed = np.sum(w_fixed * rates) / np.sum(w_fixed)

        # DerSimonian-Laird tau^2 estimator
        Q = np.sum(w_fixed * (rates - grand_mean_fixed) ** 2)
        k = len(rates)
        df = k - 1
        c = np.sum(w_fixed) - (np.sum(w_fixed ** 2) / np.sum(w_fixed))
        tau_sq = max(0.0, (Q - df) / c) if c > 0 else 0.0

        w_random = 1.0 / (within_var + tau_sq)
        grand_mean_random = np.sum(w_random * rates) / np.sum(w_random)

        shrunk = []
        for r, wv in zip(rates, within_var):
            weight = tau_sq / (tau_sq + wv) if (tau_sq + wv) > 0 else 1.0
            shrunk.append(weight * r + (1.0 - weight) * grand_mean_random)

        self.shrunk_rates = shrunk

    def compute_required_sample_size(
        self,
        target_power: float = 0.80,
        alpha: float = 0.05,
        therapeutic_efficacy: float = 0.30,
        annual_dropout_rate: float = 0.0,
        trial_duration_years: float = 1.0,
        n_bootstrap: int = 2000,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        rates = np.array(self.shrunk_rates if self.shrunk_rates else self.standardized_rates, dtype=float)
        rates = rates[np.isfinite(rates)]

        if len(rates) < MIN_COHORT_FOR_SAMPLE_SIZE:
            return {"error": f"Cohort size {len(rates)} below minimum required ({MIN_COHORT_FOR_SAMPLE_SIZE})."}

        mean_rate = np.mean(rates)
        std_rate = np.std(rates, ddof=1)
        if std_rate == 0:
            return {"error": "Cohort variance is zero across all subjects; cannot compute sample size."}

        k = len(rates)
        use_t_dist = k < 30
        if use_t_dist:
            crit_alpha = stats.t.ppf(1.0 - alpha / 2.0, df=k - 1)
            crit_beta = stats.t.ppf(target_power, df=k - 1)
        else:
            crit_alpha = stats.norm.ppf(1.0 - alpha / 2.0)
            crit_beta = stats.norm.ppf(target_power)

        def _required_n(m_r: float, s_r: float, eff: float) -> float:
            delta = abs(m_r) * eff
            if delta == 0:
                return np.inf
            return (2.0 * (crit_alpha + crit_beta) ** 2 * (s_r ** 2)) / (delta ** 2)

        required_n_per_arm = _required_n(mean_rate, std_rate, therapeutic_efficacy)

        # Bootstrap 95% Confidence Intervals
        rng = np.random.default_rng(random_seed)
        boot_ns = []
        for _ in range(n_bootstrap):
            sample = rng.choice(rates, size=len(rates), replace=True)
            s_m, s_s = np.mean(sample), np.std(sample, ddof=1)
            if s_s > 0 and s_m != 0:
                boot_ns.append(_required_n(s_m, s_s, therapeutic_efficacy))

        boot_ns = np.array([n for n in boot_ns if np.isfinite(n)])
        ci_low, ci_high = (
            (float(np.percentile(boot_ns, 2.5)), float(np.percentile(boot_ns, 97.5)))
            if len(boot_ns) > 0 else (None, None)
        )

        n_per_arm = int(np.ceil(required_n_per_arm)) if np.isfinite(required_n_per_arm) else None
        n_per_arm_adjusted = None

        if n_per_arm is not None and 0 <= annual_dropout_rate < 1.0:
            retention = (1.0 - annual_dropout_rate) ** trial_duration_years
            n_per_arm_adjusted = int(np.ceil(n_per_arm / retention)) if retention > 0 else None

        return {
            "measurement": f"{self.measurement_name} ({self.measurement_unit})",
            "cohort_size_used": len(rates),
            "small_cohort_df_adjustment": use_t_dist,
            "models_used_in_cohort": dict(self.model_usage_counts),
            "cohort_mean_standardized_1yr_pct_change": float(mean_rate),
            "cohort_sd_standardized_1yr_pct_change": float(std_rate),
            "targeted_therapeutic_progression_slowing": f"{therapeutic_efficacy * 100:.0f}%",
            "required_sample_size_per_arm": n_per_arm,
            "required_sample_size_per_arm_attrition_adjusted": n_per_arm_adjusted,
            "sample_size_95pct_bootstrap_ci_per_arm": (
                [int(np.ceil(ci_low)), int(np.ceil(ci_high))] if ci_low is not None else None
            ),
            "assumptions": {
                "progression_direction": self.progression_direction,
                "model_selection": "AICc (small-sample corrected, falls back to plain AIC at the boundary) raw-space fit comparison",
                "floor_handling": "Tobit left-censored MLE where floor-censored visits are present; plain NLS otherwise",
                "variance_propagation": "First-Order Taylor Series Delta Method (finite-difference gradient) on the fitted covariance matrix",
                "covariance_estimation": "curve_fit Jacobian-based covariance for NLS fits; numerical (finite-difference) observed-information Hessian for Tobit MLE fits",
                "shrinkage": "DerSimonian-Laird Random-Effects Precision-Weighted Shrinkage",
                "sample_size_distribution": "Studentized t-distribution" if use_t_dist else "Standard Normal (Z)",
                "sample_size_formula": "Approximate two-arm continuous-outcome formula using central t/z critical values (not exact noncentral-t power)",
            },
        }

    def compute_sensitivity_grid(
        self,
        efficacy_range: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        power_range: Tuple[float, ...] = (0.70, 0.80, 0.90),
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        rates = np.array(self.shrunk_rates if self.shrunk_rates else self.standardized_rates, dtype=float)
        rates = rates[np.isfinite(rates)]
        if len(rates) < MIN_COHORT_FOR_SAMPLE_SIZE:
            return {"error": "Insufficient cohort for sensitivity grid."}

        mean_rate, std_rate = np.mean(rates), np.std(rates, ddof=1)
        k = len(rates)
        use_t = k < 30
        crit_alpha = stats.t.ppf(1.0 - alpha / 2.0, df=k - 1) if use_t else stats.norm.ppf(1.0 - alpha / 2.0)

        grid = {}
        for power in power_range:
            crit_beta = stats.t.ppf(power, df=k - 1) if use_t else stats.norm.ppf(power)
            row = {}
            for eff in efficacy_range:
                delta = abs(mean_rate) * eff
                n = np.inf if delta == 0 else (2.0 * (crit_alpha + crit_beta) ** 2 * (std_rate ** 2)) / (delta ** 2)
                row[f"efficacy_{int(eff * 100)}pct"] = int(np.ceil(n)) if np.isfinite(n) else None
            grid[f"power_{int(power * 100)}pct"] = row

        return {"sensitivity_grid_n_per_arm": grid}

    def plot_subject_fits(self, output_dir: str) -> List[str]:
        if not HAVE_MATPLOTLIB:
            logger.warning("matplotlib not available; skipping plots.")
            return []
        os.makedirs(output_dir, exist_ok=True)
        paths = []
        for gid in self.unique_group_ids():
            subset = self.clean_df[self.clean_df["group_id"] == gid]
            res = self.per_subject_results.get(gid, {})
            if "status" in res:
                continue
            fig, ax = plt.subplots(figsize=(5, 3.5))
            censored = subset[subset["at_floor_censored"]] if "at_floor_censored" in subset else subset.iloc[0:0]
            used = subset[~subset["at_floor_censored"]] if "at_floor_censored" in subset else subset
            ax.scatter(used["years_from_baseline"], used["measurement_value"], color="#2563eb", label="observed")
            if len(censored):
                ax.scatter(censored["years_from_baseline"], censored["measurement_value"],
                           color="#9ca3af", marker="x", label="floor-censored (Tobit)")
            t_line = np.linspace(subset["years_from_baseline"].min(), subset["years_from_baseline"].max(), 50)
            model_name = res["best_model"]
            model_obj = next(m for m in self.candidate_models if m.name == model_name)
            censored_mask = subset["at_floor_censored"].to_numpy() if "at_floor_censored" in subset else None
            try:
                fr = model_obj.fit(
                    subset["years_from_baseline"].to_numpy(),
                    subset["measurement_value"].to_numpy(),
                    censored_mask=censored_mask,
                    floor_val=self.detected_floor,
                    direction=self.progression_direction,
                )
                y_line = [model_obj.value_at(fr["params"], tt) for tt in t_line]
                fit_label = f"fit ({model_name}{', Tobit' if fr.get('used_tobit') else ''})"
                ax.plot(t_line, y_line, color="#dc2626", label=fit_label)
            except Exception as e:
                logger.warning("%s: could not draw fit line for plot (%s).", gid, e)
            ax.set_title(f"{gid}")
            ax.set_xlabel("Years from baseline")
            ax.set_ylabel(f"{self.measurement_name} ({self.measurement_unit})")
            ax.legend(fontsize=7)
            fig.tight_layout()
            path = os.path.join(output_dir, f"{gid}_fit.png")
            fig.savefig(path, dpi=120)
            plt.close(fig)
            paths.append(path)
        return paths

    def plot_cohort_spaghetti(self, output_path: str) -> Optional[str]:
        if not HAVE_MATPLOTLIB or self.clean_df.empty:
            return None
        fig, ax = plt.subplots(figsize=(6, 4))
        for gid in self.unique_group_ids():
            subset = self.clean_df[self.clean_df["group_id"] == gid].sort_values("years_from_baseline")
            ax.plot(subset["years_from_baseline"], subset["measurement_value"], marker="o", alpha=0.6, label=gid)
        ax.set_title(f"Cohort trajectories: {self.measurement_name}")
        ax.set_xlabel("Years from baseline")
        ax.set_ylabel(f"{self.measurement_name} ({self.measurement_unit})")
        if len(self.unique_group_ids()) <= 12:
            ax.legend(fontsize=6, ncol=2)
        fig.tight_layout()
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=120)
        plt.close(fig)
        return output_path

    def generate_markdown_report(
        self,
        output_path: str,
        trial_design: Dict[str, Any],
        sensitivity: Optional[Dict[str, Any]] = None,
        plot_dir: Optional[str] = None,
    ) -> str:
        lines = []
        lines.append(f"# TK-KODE v4 Trial Planning & SAP Report\n")
        lines.append(f"**Measurement:** {self.measurement_name} ({self.measurement_unit})\n")
        lines.append(f"**Target Progression Direction:** {self.progression_direction}\n")
        lines.append("## 1. Data Quality Audit\n")
        for k, v in self.data_quality_report.items():
            lines.append(f"- **{k.replace('_', ' ')}:** {v}")
        lines.append("\n## 2. Per-Subject Model Selection & Delta SE\n")
        lines.append("| Subject | Model | Tobit (censored pts) | R² | 1yr % Change | Delta SE | Low Confidence? |")
        lines.append("|---|---|---|---|---|---|---|")
        for gid, res in self.per_subject_results.items():
            if "status" in res:
                lines.append(f"| {gid} | — | — | — | — | — | excluded: {res['status']} |")
                continue
            r2 = f"{res['best_model_r_squared']:.3f}" if res["best_model_r_squared"] is not None else "n/a"
            pct = f"{res['standardized_1yr_pct_change']:.2f}%" if res["standardized_1yr_pct_change"] is not None else "n/a"
            d_se = f"{res['delta_method_standard_error']:.3f}" if res["delta_method_standard_error"] is not None else "n/a"
            tobit_col = f"{'yes' if res.get('used_tobit_mle') else 'no'} ({res.get('n_points_tobit_censored', 0)})"
            lines.append(f"| {gid} | {res['best_model']} | {tobit_col} | {r2} | {pct} | {d_se} | {res['flag_low_confidence_fit']} |")

        lines.append("\n## 3. Trial Sample Size Estimate\n")
        if "error" in trial_design:
            lines.append(f"**Error:** {trial_design['error']}")
        else:
            for k, v in trial_design.items():
                lines.append(f"- **{k.replace('_', ' ')}:** {v}")

        if sensitivity and "sensitivity_grid_n_per_arm" in sensitivity:
            lines.append("\n## 4. Sensitivity Grid (Required N Per Arm)\n")
            grid = sensitivity["sensitivity_grid_n_per_arm"]
            eff_keys = list(next(iter(grid.values())).keys())
            lines.append("| Power \\ Efficacy | " + " | ".join(eff_keys) + " |")
            lines.append("|---" * (len(eff_keys) + 1) + "|")
            for power_key, row in grid.items():
                lines.append(f"| {power_key} | " + " | ".join(str(row[e]) for e in eff_keys) + " |")

        if plot_dir:
            lines.append("\n## 5. Diagnostic Plots\n")
            lines.append(f"Output directory for plots: `{plot_dir}`")

        text = "\n".join(lines)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            f.write(text)
        logger.info(f"Report written to {output_path}")
        return text

    def export_json(self, output_path: str) -> None:
        payload = {
            "measurement": f"{self.measurement_name} ({self.measurement_unit})",
            "progression_direction": self.progression_direction,
            "data_quality_report": self.data_quality_report,
            "per_subject_results": self.per_subject_results,
        }
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)


# Backward-compatible alias: earlier integrations may still import this name.
TKKodeOptimizerV3 = TKKodeOptimizer


# ---------------------------------------------------------------------------
# VERIFICATION TEST HARNESS
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=====================================================================")
    print("TK-KODE v4 (EAI Bio) - Enterprise Verification Test Run")
    print("=====================================================================")

    # Test Case 1: Degenerative Biomarker (eGFR Decline)
    simulated_decline_cohort = {
        "subject_id": [
            "S01", "S01", "S01", "S01", "S01",
            "S02", "S02", "S02", "S02",
            "S03", "S03", "S03",
            "S04", "S04", "S04", "S04",
            "S05", "S05", "S05",
        ],
        "visit_date": [
            "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01",
            "2020-02-15", "2021-02-20", "2022-03-01", "2023-02-15",
            "2020-06-01", "2021-06-05", "2022-06-10",
            "2020-03-10", "2021-03-14", "2022-03-20", "2023-03-15",
            "2020-05-01", "2021-05-10", "2022-05-05",
        ],
        "measurement_value": [
            90, 84, 79, 73, 68,
            75, 70, 66, 61,
            60, 55, 51,
            95, 89, 84, 78,
            8.0, 8.1, 8.0, # Floor plateau
        ],
    }

    df_decline = pd.DataFrame(simulated_decline_cohort)
    opt = TKKodeOptimizer(
        df_decline,
        measurement_name="eGFR",
        measurement_unit="mL/min/1.73m^2",
        progression_direction="decline",
        # Explicit floor: this demo cohort (19 rows) is below the 20-row
        # auto-detection threshold, so we supply it directly to exercise the
        # Tobit MLE path on S05's plateaued visits.
        measurement_floor=8.0,
    )

    print("\n[1] Cleaning & Floor Detection...")
    opt.clean_and_transform()
    print(json.dumps(opt.data_quality_report, indent=2))

    print("\n[2] Model Fitting (Tobit MLE where censored, else NLS) & Delta SE...")
    opt.run_all()
    for gid, res in opt.per_subject_results.items():
        if "status" in res:
            print(f"  - {res['status']}")
        else:
            r2 = res["best_model_r_squared"]
            pct = res["standardized_1yr_pct_change"]
            se = res["delta_method_standard_error"]
            print(f"  - {gid}: model={res['best_model']} tobit={res['used_tobit_mle']} "
                  f"censored_pts={res['n_points_tobit_censored']} "
                  f"r2={r2 if r2 is None else round(r2, 3)} "
                  f"1yr%chg={'n/a' if pct is None else f'{pct:.2f}%'} "
                  f"delta_se={'n/a' if se is None else f'{se:.3f}'} "
                  f"low_confidence={res['flag_low_confidence_fit']}")

    print("\n[3] Trial Sample Size Calculation (2-Yr Duration, 15% Attrition)...")
    trial_design = opt.compute_required_sample_size(
        target_power=0.80, alpha=0.05, therapeutic_efficacy=0.30,
        annual_dropout_rate=0.15, trial_duration_years=2.0
    )
    print(json.dumps(trial_design, indent=2))

    print("\n[4] Sensitivity Grid Generation...")
    sens = opt.compute_sensitivity_grid()
    print(json.dumps(sens, indent=2))

    # Test Case 2: Verification of Directional Bound Enforcement (Growth Trajectory)
    print("\n[5] Testing Directional Bound Verification (Growth Mode for sNfL)...")
    simulated_growth_cohort = {
        "subject_id": ["G01", "G01", "G01", "G01"],
        "visit_date": ["2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"],
        "measurement_value": [12.0, 18.5, 27.1, 39.4] # Increasing trajectory
    }
    df_growth = pd.DataFrame(simulated_growth_cohort)
    opt_growth = TKKodeOptimizer(
        df_growth,
        measurement_name="sNfL",
        measurement_unit="pg/mL",
        progression_direction="growth"
    )
    opt_growth.clean_and_transform()
    opt_growth.run_all()
    res_g01 = opt_growth.per_subject_results["G01"]
    print(f"  - G01 Growth Fit -> Best Model: {res_g01['best_model']} | 1yr % Change: {res_g01['standardized_1yr_pct_change']:.2f}%")

    print("\nVerification Test Harness Completed Successfully.")