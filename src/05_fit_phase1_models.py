"""
src/05_fit_phase1_models.py

Phase 1 / Phase 2 statistical analysis: for each ``(model_id, regime)``
cell, fit a fixed-effects logistic GLM of item-level correctness on
validity, inference_family, and (when CoT data is present)
``cot_condition``.

This is the **Phase 1 pipeline-validation** companion to the headline
mixed-effects model specified in ``CLAUDE.md`` §10.3 — see
``docs/methodology_decisions.md`` (2026-05-29 "Phase 1 statistical
model" and "Phase 2 GLM extension" entries) for the pre-registered
rationale and the planned graduation path.

Formula:
- No CoT data: ``correct ~ validity + inference_family`` (Phase 1).
- With CoT data: ``correct ~ validity + inference_family + cot_condition``
  (Phase 2; ``cot_condition`` is a 2-level factor with ``no_cot`` as
  the reference). No interaction terms at this phase.

Family: Binomial (logit link). Standard errors: HC3 robust (default
recommendation for small samples, MacKinnon & White 1985).

Usage
-----
    python -m src.05_fit_phase1_models

Inputs
------
    data/processed/phase1_responses.csv

Outputs
-------
    results/tables/table01_phase1_glm_coefficients.csv
        One row per ``(model_id, regime, term)``. Columns: coef, std_err,
        z, p_value, ci_lower, ci_upper, odds_ratio, odds_ratio_ci_lower,
        odds_ratio_ci_upper, n_total, n_parsed, n_correct, formula,
        fit_status, and the separation diagnostics quasi_separated,
        max_abs_coef, max_abs_std_err (see "Quasi-separation" below).
    models/phase1_glm/<model_slug>__<regime>.summary.txt
        Full statsmodels summary() text for each successful fit.

Quasi-separation
----------------
statsmodels raises ``PerfectSeparationError`` only on *complete*
separation. *Quasi*-complete separation instead converges to huge but
finite coefficients with exploding standard errors (e.g. odds ratio
~ 1e10), whose Wald p-values are not interpretable. Such fits are still
written out with ``fit_status="ok"`` but flagged ``quasi_separated=True``
when ``max_abs_coef`` or ``max_abs_std_err`` exceeds its threshold (both
on the logit scale, where legitimate effects on these data rarely exceed
~5). The deeper fix -- a Firth penalized logistic -- is a
pre-registration decision deferred to the final run; see
``docs/methodology_decisions.md``.

Cells are skipped (logged with a reason) when:
    - No rows have a non-null predicted_index for that cell,
    - The outcome `correct` is constant (no variance),
    - validity or inference_family is single-level in that cell,
    - statsmodels raises PerfectSeparationError or LinAlgError.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from src.config import RESULTS, ROOT
from src.utils import responses_table_path

DEFAULT_INPUT = responses_table_path()  # human-labeled overlay if present
DEFAULT_COEFFS = RESULTS / "tables" / "table01_phase1_glm_coefficients.csv"
DEFAULT_MODELS_DIR = ROOT / "models" / "phase1_glm"

FORMULA_NO_COT = "correct ~ validity + inference_family"
FORMULA_WITH_COT = (
    "correct ~ validity + inference_family + C(cot_condition, "
    "Treatment(reference='no_cot'))"
)

# Quasi-separation detection thresholds, on the logit scale. Legitimate
# fixed-effect coefficients on these data rarely exceed ~5; a |coef| or SE
# beyond 10 is a reliable signature of (quasi-)separation rather than a
# strong-but-real effect. See the module docstring "Quasi-separation".
SEP_COEF_THRESHOLD = 10.0
SEP_SE_THRESHOLD = 10.0


def _model_slug(model_id: str) -> str:
    """Match the runner's filesystem-safe slug (replace `/` with `--`)."""
    return model_id.replace("/", "--")


def _prepare_cell(responses: pd.DataFrame) -> pd.DataFrame:
    """
    Filter responses to rows usable for fitting: drop NaN predictions
    and coerce ``correct`` to int (0/1).

    A missing ``cot_condition`` column is back-filled to ``"no_cot"``
    so pre-Phase-2 response CSVs flow through unchanged.
    """
    out = responses.dropna(subset=["predicted_index"]).copy()
    if "cot_condition" not in out.columns:
        out["cot_condition"] = "no_cot"
    else:
        out["cot_condition"] = out["cot_condition"].fillna("no_cot")
    out["correct"] = out["correct_bool"].astype(int)
    return out


def _check_fittable(df: pd.DataFrame) -> str | None:
    """
    Return ``None`` if the cell is fittable, or a short reason string
    explaining why it must be skipped.
    """
    if df.empty:
        return "no parsed predictions"
    if df["correct"].nunique() < 2:
        return f"constant outcome (all correct={df['correct'].iloc[0]})"
    if df["validity"].nunique() < 2:
        return "validity is single-level"
    if df["inference_family"].nunique() < 2:
        return "inference_family is single-level"
    return None


def _pick_formula(df: pd.DataFrame) -> str:
    """
    Choose the GLM formula for this cell.

    With ``cot_condition`` carrying both ``no_cot`` and ``cot`` (Phase 2
    data present), include it as a fixed effect; otherwise fall back to
    the Phase 1 formula. Pre-registered in
    ``docs/methodology_decisions.md`` (2026-05-29 Phase 2 GLM entry).
    """
    if df["cot_condition"].nunique() >= 2:
        return FORMULA_WITH_COT
    return FORMULA_NO_COT


def fit_cell(df: pd.DataFrame) -> tuple[object | None, str, str]:
    """
    Fit one logistic GLM to a single ``(model_id, regime)`` subset.

    Parameters
    ----------
    df : pd.DataFrame
        Rows for one (model_id, regime). Must contain ``correct``,
        ``validity``, ``inference_family``, ``cot_condition``.

    Returns
    -------
    (results, status, formula) : tuple
        ``results`` is the fitted statsmodels GLMResultsWrapper, or
        ``None`` on skip / failure. ``status`` is a short string:
        "ok", "skipped: <reason>", or "failed: <exception>".
        ``formula`` is the formula string that was selected for this
        cell (Phase 1 vs Phase 2 form).
    """
    formula = _pick_formula(df)
    reason = _check_fittable(df)
    if reason is not None:
        return None, f"skipped: {reason}", formula
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerfectSeparationError)
            model = smf.glm(
                formula=formula,
                data=df,
                family=sm.families.Binomial(),
            )
            results = model.fit(cov_type="HC3")
    except (PerfectSeparationError, np.linalg.LinAlgError) as exc:
        return None, f"failed: {type(exc).__name__}: {exc}", formula
    except Exception as exc:  # noqa: BLE001 -- surface the reason
        return None, f"failed: {type(exc).__name__}: {exc}", formula
    return results, "ok", formula


def coefficients_table(results: object, model_id: str, regime: str) -> pd.DataFrame:
    """
    Extract a tidy coefficient table from a fitted GLMResultsWrapper.

    Returns one row per term with: coef, std_err, z, p_value, ci_lower,
    ci_upper, odds_ratio, odds_ratio_ci_lower, odds_ratio_ci_upper.
    """
    params = results.params
    se = results.bse
    zvals = results.tvalues
    pvals = results.pvalues
    ci = results.conf_int(alpha=0.05)

    rows: list[dict] = []
    for term in params.index:
        coef = float(params[term])
        rows.append(
            {
                "model_id": model_id,
                "regime": regime,
                "term": term,
                "coef": coef,
                "std_err": float(se[term]),
                "z": float(zvals[term]),
                "p_value": float(pvals[term]),
                "ci_lower": float(ci.loc[term, 0]),
                "ci_upper": float(ci.loc[term, 1]),
                "odds_ratio": float(np.exp(coef)),
                "odds_ratio_ci_lower": float(np.exp(ci.loc[term, 0])),
                "odds_ratio_ci_upper": float(np.exp(ci.loc[term, 1])),
            }
        )
    return pd.DataFrame(rows)


def _separation_diagnostics(results: object) -> dict[str, object]:
    """
    Heuristic (quasi-)separation diagnostics for one fitted GLM.

    Returns ``max_abs_coef`` and ``max_abs_std_err`` (both on the logit
    scale) plus a ``quasi_separated`` flag, True when either exceeds its
    threshold or the standard errors are non-finite. This is a practical
    signature, not a formal separation test (cf. Heinze & Schemper 2002);
    it exists so a consumer of ``table01`` can filter out diverged fits
    whose Wald p-values are meaningless.
    """
    max_abs_coef = float(results.params.abs().max())
    max_abs_se = float(results.bse.abs().max())
    se_nonfinite = not np.isfinite(max_abs_se)
    quasi = (
        max_abs_coef > SEP_COEF_THRESHOLD
        or se_nonfinite
        or max_abs_se > SEP_SE_THRESHOLD
    )
    return {
        "quasi_separated": bool(quasi),
        "max_abs_coef": max_abs_coef,
        "max_abs_std_err": max_abs_se,
    }


def fit_all(
    responses: pd.DataFrame,
    coeffs_path: Path,
    summaries_dir: Path,
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Fit one GLM per ``(model_id, regime)`` cell present in ``responses``.

    Cells are discovered from the *raw* responses (before dropping NaN
    predictions), so a model+regime combination that produced zero
    parseable predictions still appears in the fit log with a status of
    ``"skipped: no parsed predictions"`` — silent drops would hide
    important findings about regime applicability.

    Returns
    -------
    (coefficients_df, fit_log) : tuple
        ``coefficients_df`` is the long-format coefficients table (one
        row per term, only for cells that fit successfully). ``fit_log``
        has one dict per cell with ``model_id``, ``regime``,
        ``n_total`` (raw rows for that cell), ``n_parsed`` (rows with
        a non-null ``predicted_index``), ``n_correct`` (among parsed),
        and ``fit_status``.
    """
    cells = (
        responses[["model_id", "regime"]]
        .drop_duplicates()
        .sort_values(["model_id", "regime"])
    )

    all_coeffs: list[pd.DataFrame] = []
    fit_log: list[dict] = []
    summaries_dir.mkdir(parents=True, exist_ok=True)
    for _, (model_id, regime) in cells.iterrows():
        raw_sub = responses[
            (responses["model_id"] == model_id) & (responses["regime"] == regime)
        ]
        sub = _prepare_cell(raw_sub)
        n_total = len(raw_sub)
        n_parsed = len(sub)
        n_correct = int(sub["correct"].sum()) if not sub.empty else 0
        results, status, formula = fit_cell(sub)

        if results is not None:
            diag = _separation_diagnostics(results)
        else:
            diag = {
                "quasi_separated": False,
                "max_abs_coef": float("nan"),
                "max_abs_std_err": float("nan"),
            }

        fit_log.append(
            {
                "model_id": model_id,
                "regime": regime,
                "n_total": n_total,
                "n_parsed": n_parsed,
                "n_correct": n_correct,
                "formula": formula,
                "fit_status": status,
                "quasi_separated": diag["quasi_separated"],
                "max_abs_coef": diag["max_abs_coef"],
                "max_abs_std_err": diag["max_abs_std_err"],
            }
        )
        if results is None:
            continue
        coeffs = coefficients_table(results, model_id, regime)
        coeffs["n_total"] = n_total
        coeffs["n_parsed"] = n_parsed
        coeffs["n_correct"] = n_correct
        coeffs["formula"] = formula
        coeffs["fit_status"] = status
        coeffs["quasi_separated"] = diag["quasi_separated"]
        coeffs["max_abs_coef"] = diag["max_abs_coef"]
        coeffs["max_abs_std_err"] = diag["max_abs_std_err"]
        all_coeffs.append(coeffs)

        summary_path = summaries_dir / f"{_model_slug(model_id)}__{regime}.summary.txt"
        summary_path.write_text(str(results.summary()), encoding="utf-8")

    if all_coeffs:
        combined = pd.concat(all_coeffs, ignore_index=True)
    else:
        combined = pd.DataFrame(
            columns=[
                "model_id",
                "regime",
                "term",
                "coef",
                "std_err",
                "z",
                "p_value",
                "ci_lower",
                "ci_upper",
                "odds_ratio",
                "odds_ratio_ci_lower",
                "odds_ratio_ci_upper",
                "n_total",
                "n_parsed",
                "n_correct",
                "formula",
                "fit_status",
                "quasi_separated",
                "max_abs_coef",
                "max_abs_std_err",
            ]
        )
    coeffs_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(coeffs_path, index=False, encoding="utf-8")
    return combined, fit_log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to phase1_responses.csv (default: data/processed/phase1_responses.csv).",
    )
    parser.add_argument(
        "--coeffs-csv",
        type=Path,
        default=DEFAULT_COEFFS,
        help="Where to write the long-format coefficients table.",
    )
    parser.add_argument(
        "--summaries-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Where to write per-cell summary().txt files.",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.input)
    if responses.empty:
        print(f"No responses in {args.input}; nothing to fit.")
        return

    coeffs, fit_log = fit_all(responses, args.coeffs_csv, args.summaries_dir)

    try:
        out_disp = args.coeffs_csv.relative_to(ROOT)
    except ValueError:
        out_disp = args.coeffs_csv
    print(f"Wrote {len(coeffs)} coefficient rows to {out_disp}")
    print(f"Wrote per-cell summaries to {args.summaries_dir}")

    print("\nFit log (per model x regime cell):")
    log_df = pd.DataFrame(fit_log)
    print(log_df.to_string(index=False))

    if "quasi_separated" in log_df.columns and log_df["quasi_separated"].any():
        flagged = log_df[log_df["quasi_separated"]]
        print(
            f"\nWARNING: {len(flagged)} cell(s) show quasi-complete separation "
            "(|coef| or SE beyond threshold). Their coefficients and p-values "
            "are NOT interpretable -- treat them as diverged fits:"
        )
        print(
            flagged[
                ["model_id", "regime", "max_abs_coef", "max_abs_std_err"]
            ].to_string(index=False, float_format="%.2f")
        )

    fitted = coeffs[coeffs["fit_status"] == "ok"]
    if not fitted.empty:
        print("\nFitted coefficient summary (log-odds):")
        cols = [
            "model_id",
            "regime",
            "term",
            "coef",
            "std_err",
            "p_value",
            "odds_ratio",
            "quasi_separated",
        ]
        print(fitted[cols].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
