"""Low-dimensional fold-local state encoding and fold-invariant prior skill features."""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STATE_NUMERIC = [
    "player_wr_loo",
    "log_player_runs",
    "hp_fraction",
    "max_hp",
    "log_gold",
    "floor",
    "act",
    "is_boss_reward",
    "elites_defeated",
    "deck_size",
    "attack_fraction",
    "skill_fraction",
    "power_fraction",
    "upgraded_fraction",
]

CORE_STATE_INDICES = [0, 2, 5, 9]  # player_wr_loo, hp_fraction, floor, deck_size


def _fit_beta_prior(history, config):
    """Empirical Bayes method-of-moments Beta(alpha, beta) prior on player win rates."""
    if history is None or not len(history):
        return float(config.history_prior_wins), float(config.history_prior_losses)
    stats = history.groupby("player_token")["won"].agg(["count", "mean"])
    stats = stats.loc[stats["count"] >= 3]
    if len(stats) < 3:
        return float(config.history_prior_wins), float(config.history_prior_losses)
    m = float(np.clip(stats["mean"].mean(), 0.05, 0.95))
    v = float(stats["mean"].var(ddof=1))
    # Subtract average binomial sampling variance to estimate between-player variance
    avg_bin_var = float((m * (1.0 - m) / stats["count"]).mean())
    tau2 = max(v - avg_bin_var, 1e-3)
    strength = float(np.clip(m * (1.0 - m) / tau2 - 1.0, 2.0, 20.0))
    return m * strength, (1.0 - m) * strength


class HistoryFeatures:
    """Fold-invariant prior player skill representation.

    Uses exogenous non-target runs plus strictly pre-run completed target runs
    (excluding the current run itself). Never alters covariates by fold ID.
    """

    def __init__(self, history, config, excluded_runs=None):
        self.config = config
        self.cache = {}
        allowed = history.copy()
        if excluded_runs:
            allowed = allowed.loc[~allowed.run_id.isin(excluded_runs)].copy()
        if "outcome_available_at" not in allowed:
            allowed["outcome_available_at"] = allowed.ended_at
        is_target = (allowed["character"] == config.character) & (
            allowed["version"].isin(config.versions)
        )
        allowed["_is_exogenous"] = ~is_target
        exog = allowed.loc[allowed["_is_exogenous"]]
        self.alpha, self.beta = _fit_beta_prior(
            exog if len(exog) >= 10 else allowed, config
        )
        self.players = {
            token: group.sort_values("outcome_available_at")
            for token, group in allowed.groupby("player_token")
        }

    def transform(self, frame):
        values = []
        for row in frame.itertuples():
            cache_key = (row.run_id, row.player_token, row.started_at)
            if cache_key in self.cache:
                values.append(self.cache[cache_key])
                continue
            prior = self.players.get(row.player_token)
            if prior is None:
                n, wins = 0, 0
            else:
                mask = prior.run_id.ne(row.run_id)
                if self.config.history_pre_run_only:
                    mask &= prior.outcome_available_at.lt(row.started_at)
                n = int(mask.sum())
                wins = int(prior.loc[mask, "won"].sum())
            value = (
                (wins + self.alpha) / (n + self.alpha + self.beta),
                float(np.log1p(n)),
            )
            self.cache[cache_key] = value
            values.append(value)
        return np.asarray(values, dtype=float)


class StateEncoder:
    """Low-dimensional dense encoder for pre-decision state z(U, S_pre, F, B)."""

    def __init__(self, config):
        self.config = config
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()
        self.boss_enc = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, max_categories=12
        )
        self.decks = DictVectorizer(sparse=True)
        self.relics = DictVectorizer(sparse=True)
        self.deck_svd = None
        self.relic_svd = None
        self.deck_svd_scaler = StandardScaler()
        self.relic_svd_scaler = StandardScaler()

    @staticmethod
    def _numeric_frame(frame):
        out = frame.copy()
        out["log_gold"] = np.log1p(np.maximum(out["gold"].astype(float), 0.0))
        return out[STATE_NUMERIC].astype(float)

    def fit(self, screens):
        num = self.imputer.fit_transform(self._numeric_frame(screens))
        self.scaler.fit(num)
        self.boss_enc.fit(screens[["boss_id"]].astype(str))

        deck_mat = self.decks.fit_transform(screens["deck_counts"])
        d_comp = min(
            self.config.svd_dimensions,
            max(0, deck_mat.shape[1] - 1),
            max(0, deck_mat.shape[0] - 1),
        )
        if d_comp >= 1 and deck_mat.shape[1] >= 2:
            self.deck_svd = TruncatedSVD(
                n_components=d_comp, random_state=self.config.seed
            )
            self.deck_svd_scaler.fit(self.deck_svd.fit_transform(deck_mat))

        relic_dicts = [{r: 1.0 for r in ids} for ids in screens["relics"]]
        if any(relic_dicts):
            relic_mat = self.relics.fit_transform(relic_dicts)
            r_comp = min(
                self.config.relic_svd_dims,
                max(0, relic_mat.shape[1] - 1),
                max(0, relic_mat.shape[0] - 1),
            )
            if r_comp >= 1 and relic_mat.shape[1] >= 2:
                self.relic_svd = TruncatedSVD(
                    n_components=r_comp, random_state=self.config.seed
                )
                self.relic_svd_scaler.fit(self.relic_svd.fit_transform(relic_mat))
        return self

    def transform(self, screens):
        """Return (Z_full, Z_core) as dense float64 arrays."""
        num = self.scaler.transform(
            self.imputer.transform(self._numeric_frame(screens))
        )
        boss = self.boss_enc.transform(screens[["boss_id"]].astype(str))
        parts = [num, boss]

        deck_axes = np.zeros((len(screens), 0), dtype=float)
        if self.deck_svd is not None:
            deck_mat = self.decks.transform(screens["deck_counts"])
            deck_axes = self.deck_svd_scaler.transform(
                self.deck_svd.transform(deck_mat)
            )
            parts.append(deck_axes)

        if self.relic_svd is not None:
            relic_dicts = [{r: 1.0 for r in ids} for ids in screens["relics"]]
            relic_mat = self.relics.transform(relic_dicts)
            relic_axes = self.relic_svd_scaler.transform(
                self.relic_svd.transform(relic_mat)
            )
            parts.append(relic_axes)

        z_full = np.hstack(parts).astype(float)
        # Core low-dimensional interaction basis: 4 key scalars + top 4 deck SVD axes
        core_scalars = num[:, CORE_STATE_INDICES]
        top_deck = deck_axes[:, : min(4, deck_axes.shape[1])]
        z_core = np.hstack([core_scalars, top_deck]) if top_deck.shape[1] else core_scalars
        return z_full, z_core

    @property
    def svd_dims(self):
        return self.deck_svd.n_components if self.deck_svd is not None else 0
