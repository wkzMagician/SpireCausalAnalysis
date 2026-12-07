"""Player-grouped cross fitting, multinomial choice propensity, pooled outcome, and bounded DR calibration."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from .features import HistoryFeatures, StateEncoder

PHASES = ("S1", "S2", "S3", "S4")
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}


def player_folds(frame, config):
    """Balanced K-fold grouping by player_token (falls back to run_id if too few players)."""
    group_col = (
        "player_token"
        if "player_token" in frame and frame["player_token"].nunique() >= config.folds
        else "run_id"
    )
    groups = np.array(sorted(frame[group_col].unique()), dtype=object)
    if len(groups) < config.folds:
        raise ValueError(
            f"need at least {config.folds} distinct {group_col}s for grouped cross fitting"
        )
    rng = np.random.default_rng(config.seed)
    rng.shuffle(groups)
    sizes = frame.groupby(group_col).size().to_dict()
    groups = sorted(groups, key=lambda g: -sizes[g])
    loads = np.zeros(config.folds, dtype=int)
    mapping = {}
    for g in groups:
        fold = int(np.argmin(loads))
        mapping[g] = fold
        loads[fold] += sizes[g]
    return group_col, mapping


def _build_screens(decisions):
    """Collapse per-card opportunity rows into one record per (run_id, choice_id) screen."""
    screens = []
    for (run_id, choice_id), grp in decisions.groupby(
        ["run_id", "choice_id"], sort=False
    ):
        g = grp.sort_values("card_id")
        cards = g["card_id"].tolist()
        if len(cards) != 3:
            # Pad or handle screens where non-target cards were filtered out
            continue
        treatments = g["treatment"].to_numpy(dtype=int)
        chosen_idx = int(np.argmax(treatments)) if treatments.sum() == 1 else 3
        first = g.iloc[0]
        screens.append(
            dict(
                run_id=run_id,
                choice_id=choice_id,
                player_token=first["player_token"],
                started_at=first["started_at"],
                won=int(first["won"]),
                phase=first["phase"],
                phase_idx=PHASE_TO_IDX[first["phase"]],
                fold=int(first["fold"]),
                hp_fraction=float(first["hp_fraction"]),
                max_hp=float(first["max_hp"]),
                gold=float(first["gold"]),
                floor=float(first["floor"]),
                act=float(first["act"]),
                is_boss_reward=float(first["is_boss_reward"]),
                elites_defeated=float(first["elites_defeated"]),
                deck_size=float(first["deck_size"]),
                attack_fraction=float(first["attack_fraction"]),
                skill_fraction=float(first["skill_fraction"]),
                power_fraction=float(first["power_fraction"]),
                upgraded_fraction=float(first["upgraded_fraction"]),
                boss_id=str(first["boss_id"]),
                deck_counts=first["deck_counts"],
                relics=first["relics"],
                player_wr_loo=float(first["player_wr_loo"]),
                log_player_runs=float(first["log_player_runs"]),
                c0=cards[0],
                c1=cards[1],
                c2=cards[2],
                kx0=int(g["k_x"].iloc[0]),
                kx1=int(g["k_x"].iloc[1]),
                kx2=int(g["k_x"].iloc[2]),
                up0=int(g["target_offered_upgraded"].iloc[0]),
                up1=int(g["target_offered_upgraded"].iloc[1]),
                up2=int(g["target_offered_upgraded"].iloc[2]),
                chosen_idx=chosen_idx,
                row_ids=g["row_id"].tolist(),
            )
        )
    return pd.DataFrame(screens)


class MultinomialChoiceModel:
    """Pooled conditional multinomial logit over {c0, c1, c2, skip}.

    Guarantees sum_{a in {c0, c1, c2, skip}} P(A = a | W) == 1 on every screen.
    """

    def __init__(self, card_vocab, d_full, d_core, l2=2.0):
        self.card_to_idx = {c: i for i, c in enumerate(card_vocab)}
        self.n_cards = len(card_vocab)
        self.d_full = d_full
        self.d_core = d_core
        self.l2 = float(l2)
        self.params = None

        # Parameter layout slices
        m = self.n_cards
        pos = 0
        self.s_skip_phase = slice(pos, pos + 4)
        pos += 4
        self.s_skip_z = slice(pos, pos + d_full)
        pos += d_full
        self.s_alpha = slice(pos, pos + m)
        pos += m
        self.s_card_phase = slice(pos, pos + m * 4)
        pos += m * 4
        self.s_card_dup = slice(pos, pos + m)
        pos += m
        self.s_card_z = slice(pos, pos + m * d_core)
        pos += m * d_core
        self.s_global = slice(pos, pos + 2)  # kx_linear, upgraded
        pos += 2
        self.n_params = pos

    def _unpack(self, theta):
        m = self.n_cards
        return (
            theta[self.s_skip_phase],
            theta[self.s_skip_z],
            theta[self.s_alpha],
            theta[self.s_card_phase].reshape(m, 4),
            theta[self.s_card_dup],
            theta[self.s_card_z].reshape(m, self.d_core),
            theta[self.s_global],
        )

    def _encode_screens(self, screens):
        n = len(screens)
        c_idx = np.full((n, 3), -1, dtype=int)
        for j, col in enumerate(("c0", "c1", "c2")):
            c_idx[:, j] = [self.card_to_idx.get(c, -1) for c in screens[col]]
        kx = screens[["kx0", "kx1", "kx2"]].to_numpy(dtype=float)
        dup = (kx >= 1).astype(float)
        up = screens[["up0", "up1", "up2"]].to_numpy(dtype=float)
        phase = screens["phase_idx"].to_numpy(dtype=int)
        return c_idx, kx, dup, up, phase

    def _utilities(self, theta, z_full, z_core, c_idx, kx, dup, up, phase):
        skip_p, skip_z, alpha, c_phase, c_dup, c_z, glob = self._unpack(theta)
        n = len(phase)
        u = np.zeros((n, 4), dtype=float)
        # Skip utility (index 3)
        u[:, 3] = skip_p[phase] + z_full @ skip_z
        # Offered cards (indices 0, 1, 2)
        for j in range(3):
            idx = c_idx[:, j]
            known = idx >= 0
            safe_idx = np.where(known, idx, 0)
            card_score = (
                alpha[safe_idx]
                + c_phase[safe_idx, phase]
                + c_dup[safe_idx] * dup[:, j]
                + np.sum(c_z[safe_idx] * z_core, axis=1)
            )
            card_score = np.where(known, card_score, 0.0)
            u[:, j] = card_score + glob[0] * np.minimum(kx[:, j], 4.0) + glob[1] * up[:, j]
        return u

    def fit(self, screens, z_full, z_core):
        c_idx, kx, dup, up, phase = self._encode_screens(screens)
        y = screens["chosen_idx"].to_numpy(dtype=int)
        n = len(y)
        rows = np.arange(n)
        m = self.n_cards

        # Penalty weights: stronger shrinkage on interactions than main effects
        reg = np.full(self.n_params, self.l2, dtype=float)
        reg[self.s_skip_phase] = 0.5 * self.l2
        reg[self.s_alpha] = 0.5 * self.l2
        reg[self.s_card_phase] = 3.0 * self.l2
        reg[self.s_card_dup] = 2.0 * self.l2
        reg[self.s_card_z] = 5.0 * self.l2

        def loss_and_grad(theta):
            u = self._utilities(theta, z_full, z_core, c_idx, kx, dup, up, phase)
            u_shift = u - u.max(axis=1, keepdims=True)
            exp_u = np.exp(u_shift)
            probs = exp_u / exp_u.sum(axis=1, keepdims=True)
            nll = -np.sum(np.log(np.clip(probs[rows, y], 1e-15, 1.0)))
            loss = nll + 0.5 * float(np.sum(reg * theta * theta))

            diff = probs.copy()
            diff[rows, y] -= 1.0  # d(nll)/du, shape (n, 4)

            grad = reg * theta
            # Skip gradients
            np.add.at(grad[self.s_skip_phase], phase, diff[:, 3])
            grad[self.s_skip_z] += z_full.T @ diff[:, 3]
            # Card gradients
            g_alpha = grad[self.s_alpha]
            g_cphase = grad[self.s_card_phase].reshape(m, 4)
            g_cdup = grad[self.s_card_dup]
            g_cz = grad[self.s_card_z].reshape(m, self.d_core)
            g_glob = grad[self.s_global]

            for j in range(3):
                dj = diff[:, j]
                idx = c_idx[:, j]
                known = idx >= 0
                if np.any(known):
                    ik = idx[known]
                    dk = dj[known]
                    np.add.at(g_alpha, ik, dk)
                    np.add.at(g_cphase, (ik, phase[known]), dk)
                    np.add.at(g_cdup, ik, dk * dup[known, j])
                    np.add.at(g_cz, ik, dk[:, None] * z_core[known])
                g_glob[0] += float(np.sum(dj * np.minimum(kx[:, j], 4.0)))
                g_glob[1] += float(np.sum(dj * up[:, j]))

            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(self.n_params, dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-8},
        )
        self.params = res.x
        return self

    def predict_proba(self, screens, z_full, z_core):
        c_idx, kx, dup, up, phase = self._encode_screens(screens)
        u = self._utilities(self.params, z_full, z_core, c_idx, kx, dup, up, phase)
        u_shift = u - u.max(axis=1, keepdims=True)
        exp_u = np.exp(u_shift)
        probs = exp_u / exp_u.sum(axis=1, keepdims=True)
        return probs, u

    def card_utilities(self):
        """Return dict of card_id -> (alpha_c, phase_offsets_4, dup_offset)."""
        _, _, alpha, c_phase, c_dup, _, _ = self._unpack(self.params)
        return {
            c: (float(alpha[i]), c_phase[i].copy(), float(c_dup[i]))
            for c, i in self.card_to_idx.items()
        }


class PooledOutcomeModel:
    """Two-stage pooled conditional win probability model P(V = 1 | A = a, W).

    Stage A fits baseline state log-odds g(z) across all training screens.
    Stage B fits explicit action-advantage parameters with fixed offset g(z),
    eliminating S-Learner treatment-split collapse.
    """

    def __init__(self, card_vocab, d_core, l2=2.0):
        self.card_to_idx = {c: i for i, c in enumerate(card_vocab)}
        self.n_actions = len(card_vocab) + 1  # last index = skip
        self.skip_idx = len(card_vocab)
        self.d_core = d_core
        self.l2 = float(l2)
        self.base_model = None
        self.base_const = None
        self.params = None

        m = self.n_actions
        pos = 0
        self.s_beta = slice(pos, pos + m)
        pos += m
        self.s_act_phase = slice(pos, pos + m * 4)
        pos += m * 4
        self.s_act_dup = slice(pos, pos + m)
        pos += m
        self.s_act_z = slice(pos, pos + m * d_core)
        pos += m * d_core
        self.n_params = pos

    def _base_logit(self, z_full):
        if self.base_const is not None:
            return np.full(z_full.shape[0], self.base_const, dtype=float)
        p = np.clip(self.base_model.predict_proba(z_full)[:, 1], 1e-5, 1.0 - 1e-5)
        return logit(p)

    def fit(self, screens, z_full, z_core):
        y = screens["won"].to_numpy(dtype=float)
        if len(np.unique(y)) == 1:
            self.base_const = float(logit(np.clip(y[0], 1e-4, 1.0 - 1e-4)))
            self.params = np.zeros(self.n_params, dtype=float)
            return self

        self.base_model = LogisticRegression(
            C=1.0 / max(self.l2, 1e-3), max_iter=500
        ).fit(z_full, y.astype(int))
        offset = self._base_logit(z_full)

        # Chosen action index for each screen
        chosen_idx = screens["chosen_idx"].to_numpy(dtype=int)
        phase = screens["phase_idx"].to_numpy(dtype=int)
        act_id = np.full(len(screens), self.skip_idx, dtype=int)
        act_dup = np.zeros(len(screens), dtype=float)
        for j, (ccol, kcol) in enumerate((("c0", "kx0"), ("c1", "kx1"), ("c2", "kx2"))):
            mask = chosen_idx == j
            if np.any(mask):
                act_id[mask] = [
                    self.card_to_idx.get(c, self.skip_idx)
                    for c in screens.loc[mask, ccol]
                ]
                act_dup[mask] = (screens.loc[mask, kcol].to_numpy() >= 1).astype(float)

        m = self.n_actions
        reg = np.full(self.n_params, self.l2, dtype=float)
        reg[self.s_beta] = 1.0 * self.l2
        reg[self.s_act_phase] = 3.0 * self.l2
        reg[self.s_act_dup] = 2.0 * self.l2
        reg[self.s_act_z] = 6.0 * self.l2

        def loss_and_grad(theta):
            beta = theta[self.s_beta]
            a_phase = theta[self.s_act_phase].reshape(m, 4)
            a_dup = theta[self.s_act_dup]
            a_z = theta[self.s_act_z].reshape(m, self.d_core)

            eta = (
                offset
                + beta[act_id]
                + a_phase[act_id, phase]
                + a_dup[act_id] * act_dup
                + np.sum(a_z[act_id] * z_core, axis=1)
            )
            p = expit(eta)
            nll = -np.sum(
                y * np.log(np.clip(p, 1e-15, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-15, 1.0))
            )
            loss = nll + 0.5 * float(np.sum(reg * theta * theta))

            diff = p - y
            grad = reg * theta
            np.add.at(grad[self.s_beta], act_id, diff)
            np.add.at(grad[self.s_act_phase].reshape(m, 4), (act_id, phase), diff)
            np.add.at(grad[self.s_act_dup], act_id, diff * act_dup)
            np.add.at(
                grad[self.s_act_z].reshape(m, self.d_core),
                act_id,
                diff[:, None] * z_core,
            )
            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(self.n_params, dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-8},
        )
        self.params = res.x
        return self

    def predict_all_actions(self, screens, z_full, z_core):
        """Return (Q_mat shape (n, 4), baseline_logit shape (n,)) for {c0, c1, c2, skip}."""
        offset = self._base_logit(z_full)
        m = self.n_actions
        beta = self.params[self.s_beta]
        a_phase = self.params[self.s_act_phase].reshape(m, 4)
        a_dup = self.params[self.s_act_dup]
        a_z = self.params[self.s_act_z].reshape(m, self.d_core)
        phase = screens["phase_idx"].to_numpy(dtype=int)

        q = np.zeros((len(screens), 4), dtype=float)
        # Skip (index 3)
        eta_skip = (
            offset
            + beta[self.skip_idx]
            + a_phase[self.skip_idx, phase]
            + z_core @ a_z[self.skip_idx]
        )
        q[:, 3] = expit(eta_skip)
        # Cards 0, 1, 2
        for j, (ccol, kcol) in enumerate((("c0", "kx0"), ("c1", "kx1"), ("c2", "kx2"))):
            idx = np.array(
                [self.card_to_idx.get(c, -1) for c in screens[ccol]], dtype=int
            )
            known = idx >= 0
            safe = np.where(known, idx, 0)
            dup = (screens[kcol].to_numpy() >= 1).astype(float)
            adv = (
                beta[safe]
                + a_phase[safe, phase]
                + a_dup[safe] * dup
                + np.sum(a_z[safe] * z_core, axis=1)
            )
            q[:, j] = expit(offset + np.where(known, adv, 0.0))
        return q, offset


def _solve_logistic_shift(base_logit, y, weights):
    """Solve sum_i w_i * (y_i - expit(base_logit_i + delta)) = 0 uniquely."""
    w_sum = float(np.sum(weights))
    if w_sum <= 0:
        return 0.0
    wy = float(np.sum(weights * y))
    # Tiny Jeffreys smoothing only if all weighted outcomes are strictly 0 or 1
    if wy <= 1e-12:
        target = 0.5 / (w_sum + 1.0) * w_sum
    elif wy >= w_sum - 1e-12:
        target = (w_sum - 0.5 / (w_sum + 1.0) * w_sum)
    else:
        target = wy

    def residual(delta):
        return float(np.sum(weights * expit(base_logit + delta)) - target)

    lo, hi = -12.0, 12.0
    if residual(lo) >= 0:
        return lo
    if residual(hi) <= 0:
        return hi
    return float(brentq(residual, lo, hi, xtol=1e-10, maxiter=100))


def calibrated_dr_cell(y, t, mu0, mu1, e, groups):
    """Bounded doubly-robust logistic residual calibration + cluster-robust SE.

    Guarantees delta strictly in (-1, 1) and self-normalized M-estimator influence scores.
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    mu0 = np.clip(np.asarray(mu0, dtype=float), 1e-5, 1.0 - 1e-5)
    mu1 = np.clip(np.asarray(mu1, dtype=float), 1e-5, 1.0 - 1e-5)
    e = np.clip(np.asarray(e, dtype=float), 1e-4, 1.0 - 1e-4)
    groups = np.asarray(groups)
    n = len(y)
    if n == 0:
        raise ValueError("empty cell for calibrated DR estimation")

    w1 = t / e
    w0 = (1.0 - t) / (1.0 - e)
    l1 = logit(mu1)
    l0 = logit(mu0)

    d1 = _solve_logistic_shift(l1, y, w1)
    d0 = _solve_logistic_shift(l0, y, w0)
    mu1_star = expit(l1 + d1)
    mu0_star = expit(l0 + d0)

    p1 = float(np.mean(mu1_star))
    p0 = float(np.mean(mu0_star))
    delta = p1 - p0

    # Self-normalized M-estimator influence scores
    v1 = mu1_star * (1.0 - mu1_star)
    v0 = mu0_star * (1.0 - mu0_star)
    denom1 = float(np.sum(w1 * v1))
    denom0 = float(np.sum(w0 * v0))
    kappa1 = float(np.sum(v1) / denom1) if denom1 > 1e-12 else 0.0
    kappa0 = float(np.sum(v0) / denom0) if denom0 > 1e-12 else 0.0

    psi = (
        (mu1_star - mu0_star - delta)
        + kappa1 * w1 * (y - mu1_star)
        - kappa0 * w0 * (y - mu0_star)
    )
    _, se, g, g_eff = cluster_mean_se(psi, groups, centered=True)
    return dict(
        delta=float(delta),
        p1=p1,
        p0=p0,
        se=float(se),
        n_clusters=int(g),
        eff_clusters=float(g_eff),
        psi=psi,
    )


def aipw_score(y, t, mu0, mu1, e):
    """Standard AIPW score retained for unit verification."""
    y, t, mu0, mu1, e = [np.asarray(x, dtype=float) for x in (y, t, mu0, mu1, e)]
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError("AIPW propensities must be strictly inside (0, 1)")
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


def cluster_mean_se(scores, groups, centered=False):
    """Cluster-robust CR1 sandwich SE and effective cluster count G_eff."""
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    if len(scores) != len(groups) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("finite, nonempty scores with matching group IDs required")
    mean = 0.0 if centered else float(np.mean(scores))
    s = pd.Series(scores - mean)
    by_group = s.groupby(groups)
    cluster_sums = by_group.sum().to_numpy()
    cluster_counts = by_group.size().to_numpy(dtype=float)
    g = len(cluster_sums)
    g_eff = float(cluster_counts.sum() ** 2 / np.square(cluster_counts).sum()) if g else 0.0
    se = (
        np.sqrt(g / (g - 1) * np.sum(cluster_sums**2) / len(scores) ** 2)
        if g > 1
        else np.nan
    )
    return float(np.mean(scores)), float(se), int(g), g_eff


def cross_fit(decisions, history, config):
    """Player-grouped K-fold cross-fitting of pooled multinomial choice and outcome models."""
    decisions = decisions.reset_index(drop=True).copy()
    decisions["row_id"] = decisions.index

    # Compute fold-invariant prior player skill once
    hist_encoder = HistoryFeatures(history, config, excluded_runs=None)
    decisions[["player_wr_loo", "log_player_runs"]] = hist_encoder.transform(decisions)

    group_col, mapping = player_folds(decisions, config)
    decisions["fold"] = decisions[group_col].map(mapping)

    screens = _build_screens(decisions)
    if not len(screens):
        raise ValueError("no complete three-card choice screens found")

    all_cards = sorted(decisions["card_id"].unique())
    oof_records = {}
    fold_audit = []
    utility_accum = {c: [] for c in all_cards}

    for fold in sorted(screens["fold"].unique()):
        train_sc = screens.loc[screens["fold"] != fold].reset_index(drop=True)
        test_sc = screens.loc[screens["fold"] == fold].reset_index(drop=True)
        assert not (set(train_sc[group_col]) & set(test_sc[group_col]))

        encoder = StateEncoder(config).fit(train_sc)
        z_tr, zc_tr = encoder.transform(train_sc)
        z_te, zc_te = encoder.transform(test_sc)

        choice_model = MultinomialChoiceModel(
            all_cards, z_tr.shape[1], zc_tr.shape[1], l2=config.propensity_l2
        ).fit(train_sc, z_tr, zc_tr)
        outcome_model = PooledOutcomeModel(
            all_cards, zc_tr.shape[1], l2=config.outcome_l2
        ).fit(train_sc, z_tr, zc_tr)

        for c, (a_c, _, _) in choice_model.card_utilities().items():
            utility_accum[c].append(a_c)

        probs, _ = choice_model.predict_proba(test_sc, z_te, zc_te)
        q_mat, base_logit = outcome_model.predict_all_actions(test_sc, z_te, zc_te)

        # Map screen-level coherent predictions back to each offered card row
        for i in range(len(test_sc)):
            p_row = probs[i]
            q_row = q_mat[i]
            row_ids = test_sc["row_ids"].iloc[i]
            for j, rid in enumerate(row_ids):
                e_raw = float(p_row[j])
                # Exact opportunity-cost counterfactual over the remaining 3 alternatives
                other_mask = np.arange(4) != j
                other_p = p_row[other_mask]
                denom = max(float(np.sum(other_p)), 1e-12)
                mu0 = float(np.sum(other_p * q_row[other_mask]) / denom)
                mu1 = float(q_row[j])
                comp_max_p = float(np.max(p_row[[k for k in range(3) if k != j]]))
                oof_records[rid] = (e_raw, mu0, mu1, float(base_logit[i]), comp_max_p)

        fold_audit.append(
            dict(
                fold=int(fold),
                group_col=group_col,
                n_train_screens=len(train_sc),
                n_test_screens=len(test_sc),
                n_train_players=int(train_sc["player_token"].nunique()),
                n_test_players=int(test_sc["player_token"].nunique()),
                deck_svd_dims=encoder.svd_dims,
                state_dims=int(z_tr.shape[1]),
                core_dims=int(zc_tr.shape[1]),
            )
        )

    scored_ids = sorted(oof_records.keys())
    oof = decisions.loc[decisions["row_id"].isin(scored_ids)].copy()
    oof = oof.sort_values("row_id").reset_index(drop=True)
    vals = np.array([oof_records[rid] for rid in oof["row_id"]], dtype=float)
    oof["e_raw"] = vals[:, 0]
    oof["e"] = np.clip(oof["e_raw"], config.propensity_clip, 1.0 - config.propensity_clip)
    oof["mu0"] = vals[:, 1]
    oof["mu1"] = vals[:, 2]
    oof["baseline_logit"] = vals[:, 3]
    oof["competitor_prob_max"] = vals[:, 4]
    oof["psi"] = aipw_score(oof["won"], oof["treatment"], oof["mu0"], oof["mu1"], oof["e"])

    mean_utilities = {
        c: float(np.mean(v)) if v else 0.0 for c, v in utility_accum.items()
    }
    return oof, pd.DataFrame(fold_audit), mean_utilities, (group_col, mapping)
