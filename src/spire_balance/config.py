import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    versions: tuple[str, ...] = ("v0.113.0", "v0.113.1")
    character: str = "FOOL"
    ascension: int = 10
    folds: int = 5
    seed: int = 20261129
    min_cell_n: int = 50
    svd_dimensions: int = 10
    relic_svd_dims: int = 5
    propensity_l2: float = 2.0
    outcome_l2: float = 2.0
    propensity_clip: float = 0.03
    z: float = 1.645
    lower_quantile: float = 0.125
    upper_quantile: float = 0.875
    stage_upper_quantile: float = 0.95
    mcid: float = 0.015
    act1_early_last_floor: int = 8
    merge_phases: bool = False
    cohort_policy: str = "two_tier"
    exogenous_whitelist: bool = True
    fixed_min_runs: int = 10
    fixed_min_wr: float = 0.25
    strict_min_runs: int = 20
    strict_min_wr: float = 0.45
    fallback_min_runs: int = 10
    fallback_min_wr: float = 0.25
    gold_coverage_target: float = 0.8
    history_prior_wins: float = 2.0
    history_prior_losses: float = 2.0
    history_pre_run_only: bool = True
    min_arm_n: int = 8
    min_boundary_n: int = 30
    min_cluster_n: int = 5
    min_arm_ess: float = 8.0
    max_smd: float = 0.10

    def __post_init__(self):
        if self.cohort_policy not in {"two_tier", "fixed"}:
            raise ValueError("cohort_policy must be two_tier or fixed")
        if self.folds < 2 or self.min_cell_n < 1 or self.min_arm_n < 1:
            raise ValueError("folds >= 2 and sample limits >= 1 required")
        if self.min_cluster_n < 2:
            raise ValueError("cluster-robust inference needs at least two clusters")
        for name in (
            "z",
            "strict_min_runs",
            "fallback_min_runs",
            "fixed_min_runs",
            "min_arm_ess",
            "max_smd",
            "propensity_l2",
            "outcome_l2",
            "min_boundary_n",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.mcid < 0:
            raise ValueError("mcid must be non-negative")
        if not 0 < self.propensity_clip < 0.5:
            raise ValueError("propensity_clip must be in (0, .5)")
        if not 0 < self.lower_quantile < self.upper_quantile < 1:
            raise ValueError("invalid calibration quantiles")
        if not 0 < self.stage_upper_quantile < 1:
            raise ValueError("stage_upper_quantile must be in (0, 1)")
        if self.history_prior_wins <= 0 or self.history_prior_losses <= 0:
            raise ValueError("history smoothing priors must be positive")
        if not self.versions or not self.character:
            raise ValueError("versions and character are required")
        if not 1 <= self.svd_dimensions <= 15:
            raise ValueError("svd_dimensions must be in [1, 15]")
        if not 1 <= self.relic_svd_dims <= 15:
            raise ValueError("relic_svd_dims must be in [1, 15]")
        for name in (
            "strict_min_wr",
            "fallback_min_wr",
            "fixed_min_wr",
            "gold_coverage_target",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be a probability")

    def player_eligible(self, n, wr):
        if self.cohort_policy == "fixed":
            return n >= self.fixed_min_runs and wr >= self.fixed_min_wr
        return (n >= self.strict_min_runs and wr >= self.strict_min_wr) or (
            n >= self.fallback_min_runs and wr >= self.fallback_min_wr
        )

    def as_dict(self):
        return asdict(self)


def load_config(path: str | Path | None = None) -> Config:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    if "versions" in data:
        data["versions"] = tuple(data["versions"])
    return Config(**data)
