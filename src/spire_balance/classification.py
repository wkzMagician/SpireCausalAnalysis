"""Hierarchical Empirical Bayes REML shrinkage and asymmetric extrema balance classification."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from scipy.stats import t as student_t


def _reml_tau2(y, se2):
    """Exact 1D REML estimate of true heterogeneity variance tau^2 >= 0."""
    y = np.asarray(y, dtype=float)
    se2 = np.asarray(se2, dtype=float)
    if len(y) < 2:
        return 0.0, float(np.mean(y)) if len(y) else 0.0

    def neg_reml_ll(tau2):
        v = tau2 + se2
        w = 1.0 / v
        sw = float(np.sum(w))
        mu = float(np.sum(w * y) / sw)
        return 0.5 * (
            float(np.sum(np.log(v)))
            + np.log(sw)
            + float(np.sum(w * (y - mu) ** 2))
        )

    upper = max(float(np.var(y, ddof=1)) * 4.0, 0.25)
    res = minimize_scalar(neg_reml_ll, bounds=(0.0, upper), method="bounded")
    tau2 = float(max(0.0, res.x))
    w = 1.0 / (tau2 + se2)
    mu = float(np.sum(w * y) / np.sum(w))
    return tau2, mu


def calibrate_and_shrink(effects, config):
    """Fit per-rarity REML Empirical Bayes model, add posterior columns, and calibrate thresholds."""
    effects = effects.copy()
    effects["eb_mu"] = np.nan
    effects["eb_tau"] = np.nan
    effects["eb_weight"] = np.nan
    effects["delta_eb"] = np.nan
    effects["se_eb"] = np.nan
    effects["z_crit"] = float(config.z)
    effects["lower"] = np.nan
    effects["upper"] = np.nan

    thresholds = {}
    z_low = float(norm.ppf(config.lower_quantile))  # negative, e.g. -1.150
    z_high = float(norm.ppf(config.upper_quantile))  # positive, e.g. +1.150
    z_stage = float(norm.ppf(config.stage_upper_quantile))  # e.g. +1.645

    interior = effects.loc[effects["regime"] == "interior"]
    for rarity, grp in interior.groupby("rarity", sort=True):
        valid = grp.loc[np.isfinite(grp["delta"]) & np.isfinite(grp["se"]) & (grp["se"] > 0)]
        if not len(valid):
            continue
        tau2, mu_global = _reml_tau2(valid["delta"].to_numpy(), valid["se"].to_numpy() ** 2)
        tau = float(np.sqrt(tau2))

        # First-copy baseline mean for threshold centering
        first_copy = valid.loc[valid["copies"] == "0"]
        if len(first_copy) >= 2:
            _, mu_first = _reml_tau2(
                first_copy["delta"].to_numpy(), first_copy["se"].to_numpy() ** 2
            )
        else:
            mu_first = mu_global

        # Stratum-specific shrinkage means when a (phase, copies) stratum has >= 4 cells
        stratum_means = {}
        for (ph, cp), sg in valid.groupby(["phase", "copies"]):
            if len(sg) >= 4:
                _, smu = _reml_tau2(sg["delta"].to_numpy(), sg["se"].to_numpy() ** 2)
                stratum_means[(ph, cp)] = smu
            else:
                stratum_means[(ph, cp)] = mu_first if cp == "0" else mu_global

        idx = valid.index
        se2 = valid["se"].to_numpy() ** 2
        prior_mu = np.array(
            [stratum_means[(r.phase, r.copies)] for r in valid.itertuples()],
            dtype=float,
        )
        if tau2 > 1e-12:
            w = tau2 / (tau2 + se2)
            delta_eb = w * valid["delta"].to_numpy() + (1.0 - w) * prior_mu
            se_eb = np.sqrt(w * se2)
        else:
            w = np.zeros_like(se2)
            delta_eb = prior_mu
            se_eb = valid["se"].to_numpy()

        # Effective player-cluster degrees of freedom for one-sided 95% critical value
        df = np.maximum(valid["eff_players"].to_numpy(dtype=float) - 1.0, 2.0)
        z_crit = np.minimum(student_t.ppf(0.95, df=df), 2.35)
        z_crit = np.maximum(z_crit, float(config.z))

        effects.loc[idx, "eb_mu"] = prior_mu
        effects.loc[idx, "eb_tau"] = tau
        effects.loc[idx, "eb_weight"] = w
        effects.loc[idx, "delta_eb"] = delta_eb
        effects.loc[idx, "se_eb"] = se_eb
        effects.loc[idx, "z_crit"] = z_crit
        effects.loc[idx, "lower"] = delta_eb - z_crit * se_eb
        effects.loc[idx, "upper"] = delta_eb + z_crit * se_eb

        # Deconvolved thresholds with MCID substantive floor
        half_low = max(abs(z_low) * tau, float(config.mcid))
        half_high = max(z_high * tau, float(config.mcid))
        half_stage = max(z_stage * tau, 2.0 * float(config.mcid))
        thresholds[rarity] = dict(
            mu_first=float(mu_first),
            mu_global=float(mu_global),
            tau=float(tau),
            lambda1=float(mu_first - half_low),
            lambda2=float(mu_first + half_high),
            lambda2_stage=float(mu_first + half_stage),
            n_cells=int(len(valid)),
            n_cards=int(valid["card_id"].nunique()),
        )

    return effects, thresholds


def calibrate(effects, config):
    """Backward-compatible wrapper returning rarity threshold dict."""
    _, thresholds = calibrate_and_shrink(effects, config)
    return thresholds


def recommendations(effects, thresholds, catalog, population_ready=True):
    """Classify cards via shrunken asymmetric extrema + Regime II boundary consensus."""
    rows = []
    for card_id, card in sorted(catalog.items()):
        if card["rarity"] not in {"COMMON", "UNCOMMON", "RARE"}:
            continue
        card_all = effects.loc[effects["card_id"] == card_id]
        cells = card_all.loc[card_all["regime"] == "interior"]
        boundary = card_all.loc[card_all["regime"] == "boundary_consensus"]
        threshold = thresholds.get(card["rarity"])
        first = cells.loc[cells["copies"] == "0"]
        copies = cells.loc[cells["copies"] == "1+"]

        buff = bool(
            len(cells)
            and threshold
            and np.isfinite(cells["upper"]).all()
            and float(cells["upper"].max()) < threshold["lambda1"]
        )
        nerf = bool(
            len(first)
            and threshold
            and np.isfinite(first["lower"]).all()
            and float(first["lower"].min()) > threshold["lambda2"]
        )
        nerf_stage = bool(
            len(first)
            and threshold
            and np.isfinite(first["lower"]).all()
            and float(first["lower"].max()) > threshold.get("lambda2_stage", threshold["lambda2"])
        )
        priority = bool(
            card["rarity"] in {"COMMON", "UNCOMMON"}
            and len(copies)
            and np.isfinite(copies["lower"]).all()
            and float(copies["lower"].min()) > 0.0
        )

        boundary_labels = sorted(
            {lbl for lbl in boundary["boundary_label"].dropna().tolist() if lbl}
        )

        buff_ok = bool(len(cells) and cells["balance_pass"].all())
        nerf_ok = bool(len(first) and first["balance_pass"].all())
        priority_ok = bool(len(copies) and copies["balance_pass"].all())

        labels = []
        if population_ready:
            if buff and buff_ok:
                labels.append("buff")
            if nerf and nerf_ok:
                labels.append("nerf_first_copy")
            elif nerf_stage and nerf_ok:
                labels.append("nerf_stage_dominant")
            if priority and priority_ok:
                labels.append("nerf_multiple_copies_priority")
            labels.extend(boundary_labels)

        rows.append(
            dict(
                card_id=card_id,
                name=card.get("name", card_id),
                rarity=card["rarity"],
                n_effective_cells=int(len(cells)),
                n_boundary_cells=int(len(boundary)),
                first_copy_phases=",".join(sorted(first["phase"].unique())),
                multiple_copy_phases=",".join(sorted(copies["phase"].unique())),
                all_eight_contexts_observed=bool(len(cells) == 8),
                formula_buff=buff,
                formula_nerf_first=nerf,
                formula_nerf_stage=nerf_stage,
                formula_priority=priority,
                boundary_consensus=";".join(boundary_labels),
                diagnostics_buff=buff_ok,
                diagnostics_nerf_first=nerf_ok,
                diagnostics_priority=priority_ok,
                recommendation=";".join(labels) if labels else "insufficient_evidence",
            )
        )
    return pd.DataFrame(rows)


def rank_comparison(effects, catalog):
    rows = []
    col = "delta_eb" if "delta_eb" in effects and effects["delta_eb"].notna().any() else "delta"
    for card_id, cells in effects.loc[effects["effective"]].groupby("card_id"):
        rows.append(
            dict(
                card_id=card_id,
                rarity=cells["rarity"].iloc[0],
                causal_summary=float(np.average(cells[col], weights=cells["n_overlap"])),
                native_lift=catalog[card_id].get("native_lift", np.nan),
                n_contexts=int(len(cells)),
            )
        )
    result = pd.DataFrame(
        rows,
        columns=["card_id", "rarity", "causal_summary", "native_lift", "n_contexts"],
    )
    for name in ("causal_summary_rank", "native_lift_rank", "rank_change"):
        result[name] = np.nan
    if len(result):
        result["native_lift"] = pd.to_numeric(result["native_lift"], errors="coerce")
        for c in ("causal_summary", "native_lift"):
            result[c + "_rank"] = result.groupby("rarity")[c].rank(
                ascending=False, method="average"
            )
        paired = result["native_lift"].notna()
        result.loc[paired, "causal_summary_rank"] = (
            result.loc[paired].groupby("rarity")["causal_summary"].rank(ascending=False)
        )
        result["rank_change"] = result["native_lift_rank"] - result["causal_summary_rank"]
    return result


def ranking_reversals(ranking):
    rows = []
    paired = ranking.dropna(subset=["native_lift", "causal_summary"])
    for rarity, group in paired.groupby("rarity"):
        for left, right in combinations(group.to_dict("records"), 2):
            causal_diff = left["causal_summary"] - right["causal_summary"]
            native_diff = left["native_lift"] - right["native_lift"]
            if causal_diff * native_diff < 0:
                rows.append(
                    dict(
                        rarity=rarity,
                        card_a=left["card_id"],
                        card_b=right["card_id"],
                        causal_difference=causal_diff,
                        native_lift_difference=native_diff,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "rarity",
            "card_a",
            "card_b",
            "causal_difference",
            "native_lift_difference",
        ],
    )
