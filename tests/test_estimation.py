import numpy as np
import pandas as pd
import pytest

from spire_balance.config import Config
from spire_balance.demo import make_demo
from spire_balance.estimation import (
    aipw_score,
    calibrated_dr_cell,
    cluster_mean_se,
    cross_fit,
    player_folds,
)
from spire_balance.features import HistoryFeatures
from spire_balance.io import read_records
from spire_balance.replay import replay_run
from spire_balance.schema import catalog_from, history_record


def test_calibrated_dr_double_robustness_and_strict_bounds():
    w = np.repeat([0, 1], 40)
    rng = np.random.default_rng(42)
    true_e = np.where(w == 0, 0.25, 0.75)
    t = (rng.random(len(w)) < true_e).astype(int)
    true_mu0 = np.where(w == 0, 0.25, 0.55)
    true_mu1 = true_mu0 + 0.15
    y = (rng.random(len(w)) < np.where(t, true_mu1, true_mu0)).astype(float)
    groups = np.arange(len(w))

    # Strict boundedness even under extreme inverse propensities
    res_extreme = calibrated_dr_cell(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([1, 0, 0, 0]),
        np.array([0.4, 0.4, 0.4, 0.4]),
        np.array([0.5, 0.5, 0.5, 0.5]),
        np.array([0.02, 0.02, 0.02, 0.02]),
        np.array(["a", "b", "c", "d"]),
    )
    assert -1.0 < res_extreme["delta"] < 1.0
    assert 0.0 < res_extreme["p1"] < 1.0
    assert 0.0 < res_extreme["p0"] < 1.0

    # Exact population double robustness check
    w_ex = np.repeat([0, 1], 4)
    t_ex = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    e_ex = np.where(w_ex == 0, 0.25, 0.75)
    mu0_ex = 0.1 + 0.3 * w_ex
    mu1_ex = mu0_ex + 0.2
    y_ex = np.where(t_ex, mu1_ex, mu0_ex)
    wrong = np.full(8, 0.3)
    assert aipw_score(y_ex, t_ex, wrong, wrong, e_ex).mean() == pytest.approx(0.2)
    assert aipw_score(y_ex, t_ex, mu0_ex, mu1_ex, np.full(8, 0.5)).mean() == pytest.approx(0.2)

    res = calibrated_dr_cell(y, t, true_mu0, true_mu1, true_e, groups)
    assert -1.0 < res["delta"] < 1.0
    assert np.isfinite(res["se"]) and res["se"] > 0


def test_cluster_se_counts_duplicate_opportunities_as_one_cluster():
    mean, se, g, g_eff = cluster_mean_se([1, 1, 3, 3], ["a", "a", "b", "b"])
    assert mean == 2
    assert se == pytest.approx(1)
    assert g == 2
    assert g_eff == pytest.approx(2.0)
    assert np.isnan(cluster_mean_se([1, 2], ["a", "a"])[1])


def test_player_folds_never_split_players():
    frame = pd.DataFrame(
        {
            "player_token": np.repeat([f"p{i}" for i in range(15)], 6),
            "run_id": np.repeat([f"r{i}" for i in range(30)], 3),
        }
    )
    group_col, mapping = player_folds(frame, Config())
    assert group_col == "player_token"
    assert len(mapping) == 15
    assert set(mapping.values()) == set(range(5))


def test_history_uses_prior_and_exogenous_runs_only():
    history = pd.DataFrame(
        [
            dict(
                run_id="past",
                player_token="p",
                character="FOOL",
                version="v0.113.1",
                won=1,
                ended_at=10,
            ),
            dict(
                run_id="exog",
                player_token="p",
                character="IRONCLAD",
                version="v0.112.0",
                won=1,
                ended_at=15,
            ),
            dict(
                run_id="current",
                player_token="p",
                character="FOOL",
                version="v0.113.1",
                won=0,
                ended_at=30,
            ),
            dict(
                run_id="future",
                player_token="p",
                character="FOOL",
                version="v0.113.1",
                won=0,
                ended_at=40,
            ),
        ]
    )
    frame = pd.DataFrame([dict(run_id="current", player_token="p", started_at=20)])
    encoder = HistoryFeatures(history, Config())
    wr, log_n = encoder.transform(frame)[0]
    assert log_n == pytest.approx(np.log1p(2))
    assert 0.0 < wr < 1.0


def test_cross_fit_multinomial_coherence_and_non_degenerate_outcomes(tmp_path):
    source = make_demo(tmp_path, n_runs=240)
    catalog = catalog_from(source / "cards.json")
    runs = list(read_records(source / "runs.jsonl"))
    config = Config()
    frame = pd.DataFrame([r for run in runs for r in replay_run(run, catalog, config)])
    history = pd.DataFrame(history_record(run) for run in runs)

    oof, fold_audit, utilities, (group_col, mapping) = cross_fit(frame, history, config)
    assert group_col == "player_token"
    assert len(fold_audit) == config.folds
    assert len(utilities) == 8

    # Kolmogorov axiom: sum of 3 offered card propensities per screen <= 1
    screen_sums = oof.groupby(["run_id", "choice_id"])["e_raw"].sum()
    assert (screen_sums <= 1.0 + 1e-9).all()
    assert (screen_sums > 0.0).all()

    # Non-degenerate outcome predictions: mu1 != mu0 on nearly all rows
    assert (np.abs(oof["mu1"] - oof["mu0"]) > 1e-6).mean() > 0.90
