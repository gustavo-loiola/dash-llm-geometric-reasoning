"""
src/analysis.py

Statistical helpers shared by the numbered analysis scripts.

Every function here previously existed as a private copy inside individual
scripts (``_to_binary`` in seven, ``_pearson_fisher_ci`` in four, ``Z_975`` in
eight). Copies drift: by the time they were collected, ``_to_binary`` had three
distinct implementations. Nothing here changes what any script computes -- the
consolidation was verified against the committed ``results/tables`` checksums --
but it removes the mechanism by which a future edit could make two scripts
disagree about what "correct" means.

Call sites import these under their historical private names, e.g.::

    from src.analysis import to_binary as _to_binary

which keeps the call sites, and therefore ``git blame`` on the analysis logic,
unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.config import RANDOM_SEED

#: Two-sided 95% normal quantile. Was redefined identically in eight scripts.
Z_975: float = 1.959963984540054

#: Cell values that count as a truthy correctness outcome.
#:
#: The union of the three historical variants. ``src/18`` omitted the lowercase
#: ``"true"``; ``src/26``, ``27``, ``28``, ``31``, ``33`` included it; ``src/39``
#: kept the same set under a module-level name. The difference was latent, never
#: active: ``correct_bool`` in ``data/processed/`` only ever holds Python bools
#: or the strings ``"True"`` / ``"False"``, so all three agreed on all real data.
#: Taking the union means a lowercase producer would now be read consistently
#: everywhere instead of silently scoring 0 in one script and 1 in another.
#: ``tests/test_analysis_helpers.py`` locks this equivalence.
TRUTHY: frozenset = frozenset({True, 1, "True", "1", "1.0", "true"})


def seed_statsmodels_rng(seed: int = RANDOM_SEED) -> None:
    """
    Seed the legacy global NumPy RNG that ``statsmodels`` draws its variational
    starting values from.

    Call this immediately before every
    ``BinomialBayesMixedGLM.fit_vb()`` in the project.

    Parameters
    ----------
    seed : int, default RANDOM_SEED
        Seed for ``np.random.seed``.

    Notes
    -----
    ``BinomialBayesMixedGLM.fit_vb`` has no ``random_state`` argument. It
    initialises from the unseeded process-global legacy singleton in two
    places (statsmodels 0.14.6, ``genmod/bayes_mixed_glm.py``): ``_get_start``
    at line 402 draws the random-effect starting coefficients
    (``np.random.normal(size=k_vc)``), and ``fit_vb`` at line 759 draws the
    initial posterior standard deviations (``-0.5 + 0.1 * np.random.normal``).
    The optimiser then converges to a nearby local optimum, so estimates moved
    between runs of identical code: two consecutive runs of
    ``src/26_bias_moderators.py`` differed by 8.8e-05 relative. That violates
    the project's reproducibility rule (CLAUDE.md 5.1), which requires every
    stochastic operation to use an explicit seed.

    Seeding immediately before each fit, rather than once per script, makes a
    fit's result depend only on its own data. Otherwise a fit inherits whatever
    RNG state the fits before it happened to leave behind, and inserting an
    unrelated analysis upstream would silently move every downstream estimate.

    Consequence: all fits in a script start from the same draw. That is what a
    ``random_state=`` argument would do if statsmodels exposed one, and it is
    sound here because these are independent single-start fits, not a
    multi-start search over local optima. It does mean the reported estimates
    are one specific draw from the sampling distribution of starting points;
    the run-to-run spread measured above (~1e-4 relative) bounds how much that
    choice matters, which is several orders of magnitude below every reported
    standard error.
    """
    np.random.seed(seed)


def to_binary(series: pd.Series) -> pd.Series:
    """
    Coerce a correctness column to int 0/1.

    Anything not in :data:`TRUTHY` becomes 0, which deliberately includes NaN:
    an unparsed generation is a failure to answer, not missing data, so it
    scores 0 rather than dropping out of the denominator.

    Parameters
    ----------
    series : pd.Series
        A correctness column holding bools, 0/1 ints, or their string forms.

    Returns
    -------
    pd.Series
        Same index, dtype ``int``, values in {0, 1}.
    """
    return series.map(lambda v: 1 if v in TRUTHY else 0).astype(int)


def pearson_fisher_ci(
    r: float,
    n: int,
    z_crit: float = Z_975,
) -> tuple[float, float]:
    """
    Confidence interval on a Pearson correlation via the Fisher z-transform.

    Parameters
    ----------
    r : float
        Observed Pearson correlation.
    n : int
        Number of paired observations.
    z_crit : float, default Z_975
        Normal quantile for the desired two-sided level.

    Returns
    -------
    tuple of (float, float)
        Lower and upper bounds. ``(nan, nan)`` when the interval is undefined:
        fewer than 4 pairs (the transform's SE needs ``n - 3 > 0``), a
        non-finite ``r``, or ``|r| >= 1`` (``atanh`` diverges).
    """
    if n < 4 or not math.isfinite(r) or abs(r) >= 1.0:
        return float("nan"), float("nan")
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return math.tanh(z - z_crit * se), math.tanh(z + z_crit * se)


def required_sample_size(
    n_success: int, assumed_precision: float, margin: float, z: float
) -> int:
    """
    Sample size to estimate a proportion to +/-``margin`` at the z-level,
    with a finite-population correction; capped at the population size.

    Parameters
    ----------
    n_success : int
        Population of parsed successes for the model (N).
    assumed_precision : float
        Prior precision p used for sizing (conservative default 0.5).
    margin : float
        Target half-width E (e.g. 0.05).
    z : float
        Normal quantile for the confidence level.

    Returns
    -------
    int
        ``min(N, ceil(n0 * N / (n0 + N - 1)))``; 0 if ``N == 0``.
    """
    assert 0.0 < assumed_precision < 1.0, "assumed_precision must be in (0, 1)"
    assert 0.0 < margin < 1.0, "margin must be in (0, 1)"
    if n_success <= 0:
        return 0
    n0 = z * z * assumed_precision * (1.0 - assumed_precision) / (margin * margin)
    n = math.ceil(n0 * n_success / (n0 + n_success - 1.0))
    return int(min(n, n_success))
