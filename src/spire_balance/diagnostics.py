"""Subgroup bounded DR estimation, Regime I/II/III routing, and core prognostic balance."""

import numpy as np
import pandas as pd

from .estimation import calibrated_dr_cell, cluster_mean_se

CORE_BALANCE_COLS = [
    "baseline_logit",
    "hp_fraction",
    "floor",
    "deck_size",
    "player_wr_loo",
    "competitor_prob_max",
]


def effective_n(weights):
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.square(weights).sum()) if len(weights) else 0.0


def standardized_differences(matrix, treatment, propensity):
    """Weighted & unweighted SMD on low-dimensional core covariates."""
    mat = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix, dtype=float)
    treatment = np.asarray(treatment, dtype=int)
    propensity = np.asarray(propensity, dtype=float)
    moments = []
    for arm in (0, 1):
        arm_x = mat[treatment == arm]
        if not arm_x.shape[0]:
            return np.full(mat.shape[1], np.nan), np.full(mat.shape[1], np.nan)
        mean = np.mean(arm_x, axis=0)
        variance = np.maximum(np.var(arm_x, axis=0), 0.0)
        e = propensity[treatment == arm]
        weights = 1.0 / np.clip(e if arm else 1.0 - e, 1e-4, 1.0)
        weighted_mean = (weights @ arm_x) / float(np.sum(weights))
        moments.append((mean, variance, weighted_mean))
    denom = np.sqrt(0.5 * (moments[0][1] + moments[1][1]))

    def divide(diff):
        out = np.zeros_like(diff, dtype=float)
        varying = denom > 1e-12
        out[varying] = diff[varying] / denom[varying]
        return out

    return divide(moments[1][0] - moments[0][0]), divide(moments[1][2] - moments[0][2])


def summarize(oof, config, card_utilities=None):
    """Aggregate OOF predictions into Regime I/II/III cell estimates and core balance."""
    card_utilities = card_utilities or {}
    effects, balances, histograms = [], [], []
    group_col = "player_token" if "player_token" in oof else "run_id"
    work = oof.copy()
    if getattr(config, "merge_phases", False):
        work["phase"] = work["phase"].map(
            {"S1": "Early", "S2": "Early", "S3": "Late", "S4": "Late"}
        ).fillna(work["phase"])

    for (card_id, phase, copies), cell in work.groupby(
        ["card_id", "phase", "copies"], sort=True
    ):
        identifiers = dict(card_id=card_id, phase=phase, copies=copies)
        n_total = len(cell)
        n1_total = int(cell["treatment"].sum())
        n0_total = n_total - n1_total
        pick_rate = n1_total / n_total if n_total else np.nan

        # Player-clustered pick rate SE for boundary consensus detection
        _, pick_se, n_players_total, eff_players_total = cluster_mean_se(
            cell["treatment"].to_numpy(dtype=float), cell[group_col].to_numpy()
        )
        pick_lower = pick_rate - 1.96 * pick_se if np.isfinite(pick_se) else np.nan
        pick_upper = pick_rate + 1.96 * pick_se if np.isfinite(pick_se) else np.nan

        # Overlap subset (Crump trimming: e_raw in [propensity_clip, 1 - propensity_clip])
        in_overlap = cell["e_raw"].between(
            config.propensity_clip, 1.0 - config.propensity_clip
        )
        ov = cell.loc[in_overlap]
        n_ov = len(ov)
        n1_ov = int(ov["treatment"].sum())
        n0_ov = n_ov - n1_ov
        ess1 = (
            effective_n(1.0 / ov.loc[ov["treatment"] == 1, "e"])
            if n1_ov
            else 0.0
        )
        ess0 = (
            effective_n(1.0 / (1.0 - ov.loc[ov["treatment"] == 0, "e"]))
            if n0_ov
            else 0.0
        )
        n_runs = int(cell["run_id"].nunique())

        # Determine regime: interior (I), boundary_consensus (II), or underpowered (III)
        delta = se = p1 = p0 = np.nan
        n_players_ov = 0
        eff_players_ov = 0.0
        max_core_smd = np.nan
        balance_ok = False
        regime = "underpowered"

        if n1_ov >= 2 and n0_ov >= 2 and ov[group_col].nunique() >= 2:
            res = calibrated_dr_cell(
                ov["won"],
                ov["treatment"],
                ov["mu0"],
                ov["mu1"],
                ov["e"],
                ov[group_col],
            )
            delta = res["delta"]
            se = res["se"]
            p1 = res["p1"]
            p0 = res["p0"]
            n_players_ov = res["n_clusters"]
            eff_players_ov = res["eff_clusters"]

            # Core prognostic balance on the 6 continuous core confounders
            cols = [c for c in CORE_BALANCE_COLS if c in ov]
            mat = ov[cols].to_numpy(dtype=float)
            before, after = standardized_differences(mat, ov["treatment"], ov["e"])
            smd_se = (
                float(np.sqrt(1.0 / max(ess1, 1.0) + 1.0 / max(ess0, 1.0)))
                if min(ess1, ess0) > 0
                else np.inf
            )
            for name, b, a in zip(cols, before, after, strict=True):
                balances.append(
                    dict(
                        identifiers,
                        feature=name,
                        smd_before=float(b),
                        smd_after=float(a),
                        smd_se=smd_se,
                        exceeds_tolerance=bool(
                            abs(a) - 1.645 * smd_se > config.max_smd
                        ),
                    )
                )
            max_core_smd = float(np.nanmax(np.abs(after))) if len(after) else np.nan
            balance_ok = bool(
                np.all(np.abs(after) - 1.645 * smd_se <= config.max_smd)
            )

        if (
            n_ov >= config.min_cell_n
            and min(n1_ov, n0_ov) >= config.min_arm_n
            and min(ess0, ess1) >= config.min_arm_ess
            and eff_players_ov >= config.min_cluster_n
            and np.isfinite(delta)
            and np.isfinite(se)
            and se > 0
        ):
            regime = "interior"
        elif (
            n_total >= config.min_boundary_n
            and eff_players_total >= config.min_cluster_n
            and min(n1_total, n0_total) < config.min_arm_n
        ):
            regime = "boundary_consensus"

        boundary_label = ""
        if regime == "boundary_consensus":
            if np.isfinite(pick_lower) and pick_lower > 0.85:
                boundary_label = "boundary_consensus_autopick"
            elif np.isfinite(pick_upper) and pick_upper < 0.05:
                boundary_label = "boundary_consensus_unpickable"

        effects.append(
            dict(
                identifiers,
                rarity=cell["rarity"].iloc[0],
                regime=regime,
                boundary_label=boundary_label,
                n=n_total,
                n_overlap=n_ov,
                n_treated=n1_total,
                n_control=n0_total,
                n_treated_ov=n1_ov,
                n_control_ov=n0_ov,
                n_runs=n_runs,
                n_players=int(n_players_ov if n_players_ov else n_players_total),
                eff_players=float(eff_players_ov if eff_players_ov else eff_players_total),
                pick_rate=float(pick_rate),
                pick_rate_lower=float(pick_lower) if np.isfinite(pick_lower) else np.nan,
                pick_rate_upper=float(pick_upper) if np.isfinite(pick_upper) else np.nan,
                card_utility=float(card_utilities.get(card_id, 0.0)),
                p1=float(p1) if np.isfinite(p1) else np.nan,
                p0=float(p0) if np.isfinite(p0) else np.nan,
                delta=float(delta) if np.isfinite(delta) else np.nan,
                se=float(se) if np.isfinite(se) else np.nan,
                ess_treated=float(ess1),
                ess_control=float(ess0),
                overlap_fraction=float(n_ov / n_total) if n_total else 0.0,
                max_abs_core_smd=float(max_core_smd) if np.isfinite(max_core_smd) else np.nan,
                balance_pass=bool(balance_ok),
                effective=(regime == "interior"),
                diagnostics_pass=bool(regime == "interior" and balance_ok),
            )
        )

        for arm in (0, 1):
            counts, edges = np.histogram(
                cell.loc[cell["treatment"] == arm, "e_raw"], bins=np.linspace(0, 1, 21)
            )
            histograms.extend(
                dict(
                    identifiers,
                    treatment=arm,
                    bin_left=float(edges[i]),
                    bin_right=float(edges[i + 1]),
                    n=int(count),
                )
                for i, count in enumerate(counts)
            )

    return pd.DataFrame(effects), pd.DataFrame(balances), pd.DataFrame(histograms)
