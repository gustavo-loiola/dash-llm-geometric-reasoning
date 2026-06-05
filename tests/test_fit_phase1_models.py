"""
tests/test_fit_phase1_models.py

Unit tests for ``src.05_fit_phase1_models``: the Phase 1 fixed-effects
logistic GLM fitter. Tests cover the skip conditions
(``_check_fittable``), the coefficient-table shape, and the
``fit_all`` orchestrator on synthetic data with known true effects.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_MODULE_PATH = (
    Path(__file__).resolve().parent.parent / "src" / "05_fit_phase1_models.py"
)
_SPEC = importlib.util.spec_from_file_location("fit_phase1_models", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
fit_phase1_models = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fit_phase1_models)

_prepare_cell = fit_phase1_models._prepare_cell
_check_fittable = fit_phase1_models._check_fittable
fit_cell = fit_phase1_models.fit_cell
coefficients_table = fit_phase1_models.coefficients_table
fit_all = fit_phase1_models.fit_all


def _synth_responses(
    seed: int = 42,
    n_per_cell: int = 20,
    true_validity_lo: float = 0.4,
    true_validity_hi: float = 0.85,
) -> pd.DataFrame:
    """
    Synthesize a responses DataFrame with a known positive validity
    effect (valid items are more often correct than invalid). One model,
    one regime, two families, two validity levels.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for family in ("circle_conclusion", "point_conclusion"):
        for validity, p in (
            ("invalid", true_validity_lo),
            ("valid", true_validity_hi),
        ):
            for i in range(n_per_cell):
                correct = bool(rng.random() < p)
                rows.append(
                    {
                        "item_id": f"{validity[:3]}_{family[0]}_{i:03d}",
                        "model_id": "test/modelA",
                        "regime": "raw_logprob",
                        "validity": validity,
                        "inference_family": family,
                        "predicted_index": 0,
                        "correct_bool": correct,
                    }
                )
    return pd.DataFrame(rows)


# ----- _check_fittable -----


def test_check_fittable_empty_returns_reason() -> None:
    df = _synth_responses().iloc[0:0]
    df["correct"] = []
    assert "no parsed predictions" in (_check_fittable(df) or "")


def test_check_fittable_constant_outcome_returns_reason() -> None:
    df = _prepare_cell(_synth_responses(seed=1, n_per_cell=10))
    df = df[df["validity"] == "valid"].copy()
    df["correct"] = 1  # force constant outcome
    reason = _check_fittable(df)
    assert reason is not None and "constant outcome" in reason


def test_check_fittable_single_level_validity_returns_reason() -> None:
    df = _prepare_cell(_synth_responses(seed=2, n_per_cell=10))
    df = df[df["validity"] == "invalid"].copy()
    df.loc[df.index[: len(df) // 2], "correct"] = 1
    df.loc[df.index[len(df) // 2 :], "correct"] = 0
    reason = _check_fittable(df)
    assert reason is not None and "validity is single-level" in reason


def test_check_fittable_ok_returns_none() -> None:
    df = _prepare_cell(_synth_responses(seed=3, n_per_cell=20))
    assert _check_fittable(df) is None


# ----- fit_cell -----


def test_fit_cell_returns_ok_status_on_clean_data() -> None:
    df = _prepare_cell(_synth_responses(seed=4, n_per_cell=25))
    results, status, _formula = fit_cell(df)
    assert status == "ok"
    assert results is not None
    # Validity coefficient should be positive (valid items are easier).
    coef = results.params["validity[T.valid]"]
    assert coef > 0, f"expected positive validity coefficient, got {coef}"


def test_fit_cell_returns_skipped_status_on_empty() -> None:
    df = _prepare_cell(_synth_responses()).iloc[0:0]
    results, status, _formula = fit_cell(df)
    assert results is None
    assert status.startswith("skipped:")


def test_fit_cell_returns_skipped_on_constant_outcome() -> None:
    df = _prepare_cell(_synth_responses(seed=5, n_per_cell=10))
    df["correct"] = 1
    results, status, _formula = fit_cell(df)
    assert results is None
    assert status.startswith("skipped:")


# ----- coefficients_table -----


def test_coefficients_table_has_expected_columns() -> None:
    df = _prepare_cell(_synth_responses(seed=6, n_per_cell=20))
    results, _, _ = fit_cell(df)
    table = coefficients_table(results, "test/modelA", "raw_logprob")
    expected_cols = {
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
    }
    assert expected_cols.issubset(set(table.columns))


def test_coefficients_table_odds_ratio_matches_exp_coef() -> None:
    df = _prepare_cell(_synth_responses(seed=7, n_per_cell=25))
    results, _, _ = fit_cell(df)
    table = coefficients_table(results, "test/modelA", "raw_logprob")
    for _, row in table.iterrows():
        assert abs(row["odds_ratio"] - np.exp(row["coef"])) < 1e-9


# ----- fit_all -----


def test_fit_all_writes_csv_and_summary_files(tmp_path: Path) -> None:
    responses = _synth_responses(seed=8, n_per_cell=30)
    coeffs_path = tmp_path / "coeffs.csv"
    summaries_dir = tmp_path / "summaries"
    coeffs, log = fit_all(responses, coeffs_path, summaries_dir)

    assert coeffs_path.exists()
    summary_files = list(summaries_dir.glob("*.summary.txt"))
    assert len(summary_files) == 1
    assert "test--modelA__raw_logprob" in summary_files[0].name

    log_df = pd.DataFrame(log)
    assert log_df["fit_status"].iloc[0] == "ok"


def _synth_cot_responses(seed: int = 11, n_per_cell: int = 25) -> pd.DataFrame:
    """Synthesize responses with both cot_condition values present and a
    known positive CoT effect on correctness."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    cot_lift = {"no_cot": 0.0, "cot": 0.25}
    for cot in ("no_cot", "cot"):
        for family in ("circle_conclusion", "point_conclusion"):
            for validity, base_p in (("invalid", 0.40), ("valid", 0.75)):
                p = min(0.97, base_p + cot_lift[cot])
                for i in range(n_per_cell):
                    correct = bool(rng.random() < p)
                    rows.append(
                        {
                            "item_id": f"{validity[:3]}_{family[0]}_{i:03d}",
                            "model_id": "test/modelA",
                            "regime": "raw_logprob",
                            "validity": validity,
                            "inference_family": family,
                            "cot_condition": cot,
                            "predicted_index": 0,
                            "correct_bool": correct,
                        }
                    )
    return pd.DataFrame(rows)


# ----- cot_condition handling -----


def test_pick_formula_returns_phase1_when_no_cot_only() -> None:
    df = _prepare_cell(_synth_responses(seed=21, n_per_cell=20))
    formula = fit_phase1_models._pick_formula(df)
    assert formula == fit_phase1_models.FORMULA_NO_COT


def test_pick_formula_returns_phase2_when_both_conditions_present() -> None:
    df = _prepare_cell(_synth_cot_responses(seed=22, n_per_cell=20))
    formula = fit_phase1_models._pick_formula(df)
    assert "cot_condition" in formula
    assert formula == fit_phase1_models.FORMULA_WITH_COT


def test_fit_cell_with_cot_includes_cot_term() -> None:
    df = _prepare_cell(_synth_cot_responses(seed=23, n_per_cell=30))
    results, status, formula = fit_cell(df)
    assert status == "ok"
    # The C(cot_condition, ...) treatment contrast appears as a single
    # extra term in the fitted parameters.
    assert any("cot_condition" in t for t in results.params.index), list(
        results.params.index
    )
    assert "cot_condition" in formula


def test_fit_cell_no_cot_uses_phase1_formula() -> None:
    """When only one cot_condition is present, the formula stays the
    Phase 1 form and no cot_condition coefficient is emitted."""
    df = _prepare_cell(_synth_responses(seed=24, n_per_cell=25))
    results, status, formula = fit_cell(df)
    assert status == "ok"
    assert formula == fit_phase1_models.FORMULA_NO_COT
    assert not any("cot_condition" in t for t in results.params.index)


def test_fit_all_records_formula_in_coeffs_and_log(tmp_path: Path) -> None:
    """The formula chosen for each cell is recorded in both outputs so
    a reader can confirm which Phase the fit was under."""
    responses = _synth_cot_responses(seed=25, n_per_cell=20)
    coeffs, log = fit_all(
        responses,
        tmp_path / "coeffs.csv",
        tmp_path / "sum",
    )
    log_df = pd.DataFrame(log)
    assert "formula" in log_df.columns
    assert "formula" in coeffs.columns
    assert log_df["formula"].iloc[0] == fit_phase1_models.FORMULA_WITH_COT


# ----- quasi-separation diagnostics -----


class _FakeResults:
    """Minimal stand-in exposing the ``params``/``bse`` attributes that
    ``_separation_diagnostics`` reads, so the detector can be unit-tested
    without fitting a (near-)separated GLM (which would be flaky)."""

    def __init__(self, params: dict[str, float], bse: dict[str, float]) -> None:
        self.params = pd.Series(params)
        self.bse = pd.Series(bse)


def test_separation_diagnostics_flags_diverged_fit() -> None:
    """A huge coefficient (the OR ~ 1e10 signature) is flagged."""
    res = _FakeResults(
        params={"Intercept": 23.8, "validity[T.valid]": -49.0},
        bse={"Intercept": 5.0, "validity[T.valid]": 8.0},
    )
    diag = fit_phase1_models._separation_diagnostics(res)
    assert diag["quasi_separated"] is True
    assert diag["max_abs_coef"] == 49.0


def test_separation_diagnostics_flags_exploding_se() -> None:
    """A moderate coefficient with an exploding SE is also flagged."""
    res = _FakeResults(
        params={"Intercept": 1.2, "validity[T.valid]": 2.0},
        bse={"Intercept": 1.0, "validity[T.valid]": 1500.0},
    )
    diag = fit_phase1_models._separation_diagnostics(res)
    assert diag["quasi_separated"] is True


def test_separation_diagnostics_clean_fit_not_flagged() -> None:
    """A well-behaved fit (the real Qwen-3B verbalized_fc numbers) is not."""
    res = _FakeResults(
        params={"Intercept": -0.76, "validity[T.valid]": 1.65},
        bse={"Intercept": 0.40, "validity[T.valid]": 0.52},
    )
    diag = fit_phase1_models._separation_diagnostics(res)
    assert diag["quasi_separated"] is False


def test_fit_all_emits_separation_columns(tmp_path: Path) -> None:
    """The separation diagnostics appear in both outputs, and clean
    synthetic data is not flagged."""
    responses = _synth_responses(seed=31, n_per_cell=25)
    coeffs, log = fit_all(responses, tmp_path / "c.csv", tmp_path / "s")
    log_df = pd.DataFrame(log)
    for col in ("quasi_separated", "max_abs_coef", "max_abs_std_err"):
        assert col in coeffs.columns
        assert col in log_df.columns
    assert not coeffs["quasi_separated"].any()


def test_fit_all_skips_unparseable_cells_and_logs_them(tmp_path: Path) -> None:
    """A model whose regime returned all NaN predictions should be logged
    as skipped, not crash."""
    responses = _synth_responses(seed=9, n_per_cell=20)
    extra = responses.iloc[:10].copy()
    extra["model_id"] = "test/modelB"
    extra["regime"] = "verbalized_fc"
    extra["predicted_index"] = None
    extra["correct_bool"] = None
    all_responses = pd.concat([responses, extra], ignore_index=True)

    coeffs_path = tmp_path / "coeffs.csv"
    coeffs, log = fit_all(all_responses, coeffs_path, tmp_path / "sum")
    log_df = pd.DataFrame(log)
    skipped = log_df[log_df["model_id"] == "test/modelB"]
    assert len(skipped) == 1
    assert skipped["fit_status"].iloc[0].startswith("skipped:")
    # Only the fittable cell shows up in coeffs.
    assert set(coeffs["model_id"]) == {"test/modelA"}
