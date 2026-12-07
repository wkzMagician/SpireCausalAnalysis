import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spire_balance.classification import (
    _reml_tau2,
    calibrate,
    calibrate_and_shrink,
    ranking_reversals,
    recommendations,
)
from spire_balance.config import Config
from spire_balance.diagnostics import effective_n, standardized_differences


def sample_cells():
    return pd.DataFrame(
        [
            dict(
                card_id="X",
                rarity="COMMON",
                phase="S1",
                copies="0",
                regime="interior",
                boundary_label="",
                effective=True,
                n_overlap=80,
                eff_players=15.0,
                delta=0.25,
                se=0.04,
                delta_eb=0.22,
                se_eb=0.035,
                lower=0.16,
                upper=0.28,
                balance_pass=True,
                diagnostics_pass=True,
            ),
            dict(
                card_id="X",
                rarity="COMMON",
                phase="S2",
                copies="0",
                regime="interior",
                boundary_label="",
                effective=True,
                n_overlap=70,
                eff_players=15.0,
                delta=0.02,
                se=0.04,
                delta_eb=0.02,
                se_eb=0.035,
                lower=-0.04,
                upper=0.08,
                balance_pass=False,
                diagnostics_pass=False,
            ),
            dict(
                card_id="X",
                rarity="COMMON",
                phase="S3",
                copies="1+",
                regime="interior",
                boundary_label="",
                effective=True,
                n_overlap=60,
                eff_players=12.0,
                delta=0.10,
                se=0.03,
                delta_eb=0.09,
                se_eb=0.028,
                lower=0.04,
                upper=0.14,
                balance_pass=True,
                diagnostics_pass=True,
            ),
        ]
    )


def test_reml_tau2_separates_noise_from_true_signal():
    rng = np.random.default_rng(123)
    # Pure noise: true tau = 0, SE = 0.15
    se_noise = np.full(40, 0.15)
    y_noise = rng.normal(0.0, se_noise)
    tau2_null, _ = _reml_tau2(y_noise, se_noise**2)
    assert np.sqrt(tau2_null) < 0.06

    # Real heterogeneity: true tau = 0.08, SE = 0.03
    se_sig = np.full(80, 0.03)
    y_sig = rng.normal(0.0, np.sqrt(0.08**2 + se_sig**2))
    tau2_sig, _ = _reml_tau2(y_sig, se_sig**2)
    assert 0.05 < np.sqrt(tau2_sig) < 0.11


def test_extrema_and_boundary_consensus_routing():
    frame = sample_cells()
    catalog = {k: dict(rarity="COMMON") for k in ["X", "MISSING"]}
    result = recommendations(
        frame, {"COMMON": dict(lambda1=-0.05, lambda2=0.10, lambda2_stage=0.20)}, catalog
    ).set_index("card_id")
    assert not result.loc["X", "formula_nerf_first"]
    assert result.loc["X", "formula_priority"]
    assert result.loc["X", "recommendation"] == "nerf_multiple_copies_priority"
    assert result.loc["MISSING", "recommendation"] == "insufficient_evidence"
    assert not result.loc["MISSING", "formula_buff"]


def test_gold_never_gets_multiple_copy_priority_and_population_gate():
    frame = sample_cells()
    frame["rarity"] = "RARE"
    result = recommendations(
        frame,
        {"RARE": dict(lambda1=-0.05, lambda2=0.10, lambda2_stage=0.20)},
        {"X": dict(rarity="RARE")},
    )
    assert not result.iloc[0].formula_priority
    result = recommendations(
        sample_cells(),
        {"COMMON": dict(lambda1=-0.05, lambda2=0.10, lambda2_stage=0.20)},
        {"X": dict(rarity="COMMON")},
        population_ready=False,
    )
    assert result.iloc[0].recommendation == "insufficient_evidence"


def test_calibrate_and_shrink_computes_deconvolved_thresholds():
    frame = sample_cells()
    shrunk, thresholds = calibrate_and_shrink(frame, Config())
    assert "COMMON" in thresholds
    assert thresholds["COMMON"]["lambda1"] < thresholds["COMMON"]["lambda2"]
    assert shrunk.loc[shrunk["regime"] == "interior", "delta_eb"].notna().all()
    assert calibrate(frame, Config())["COMMON"]["n_cells"] == 3


def test_weighted_balance_and_ess():
    x = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=float)
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    e = np.where(x == 1, 0.75, 0.25)
    before, after = standardized_differences(sparse.csr_matrix(x[:, None]), t, e)
    assert abs(before[0]) > 1
    assert after[0] == pytest.approx(0, abs=1e-12)
    assert effective_n([2, 2, 2]) == 3
    assert effective_n([100, 1, 1]) < 1.05


def test_adjacent_rank_reversals():
    ranking = pd.DataFrame(
        [
            dict(card_id="A", rarity="COMMON", causal_summary=0.2, native_lift=0.1),
            dict(card_id="B", rarity="COMMON", causal_summary=0.1, native_lift=0.2),
            dict(card_id="C", rarity="RARE", causal_summary=0.3, native_lift=0.05),
        ]
    )
    result = ranking_reversals(ranking)
    assert len(result) == 1
    assert set(result.iloc[0][["card_a", "card_b"]]) == {"A", "B"}
