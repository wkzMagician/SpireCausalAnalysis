# 尖塔数学：基于因果概率图与 $do$-演算的《杀戮尖塔 2》单卡平衡性评估

本项目实现《杀戮尖塔 2》（*Slay the Spire 2*）`v0.113.0` / `v0.113.1` 版本 **愚者（FOOL）**、A10、标准单人模式的单卡机会成本因果平衡性评估：`pick(x)` 相对 `no pick(x)` 的条件胜率差 $\Delta p(x \mid c, k)$。

核心方法详见方法论文档：[causal_balance_methodology.md](docs/causal_balance_methodology.md)（另提供 [LaTeX 源码](docs/causal_balance_methodology.tex) 与 [Word 文档](docs/causal_balance_methodology.docx)）。

## 核心方法与特性

- **因果概率图与后门调整**：控制决策前五类混杂变量（玩家先验水平 $U$、决策前资源与牌组/遗物低维 SVD 状态 $S_{\text{pre}}$、楼层与时期 $F$、本幕预定首领与精英进度 $B$、同屏三选一竞争牌 $O$）。
- **玩家分组交叉拟合**：按 `player_token` 进行 K 折分组交叉拟合（避免同一玩家跨局信息泄露），先验水平 $U$ 仅使用本局开始前已完成的其他对局并经经验贝叶斯 Beta 先验平滑。
- **条件多项选择模型 + 两阶段胜率模型**：
  - `MultinomialChoiceModel`：在 $\{c_0, c_1, c_2, \text{skip}\}$ 上联合拟合条件多项逻辑回归，严格满足 Kolmogorov 公理 $\sum_a \hat{\pi}(a \mid W) = 1$。
  - `PooledOutcomeModel`：两阶段逻辑回归显式拟合各动作相对基准局势的胜率增益，避免单卡 S-Learner 树分裂退化。
- **有界双重稳健校准与聚类标准误**：采用 Robins 等（2007）对数几率加权残差校准，保证反事实胜率严格落在 $(0,1)$、$\widehat{\Delta p} \in (-1,1)$，并输出按玩家聚类的 CR1 稳健标准误与有效簇数 $G_{\text{eff}}$。
- **三态分流与层级经验贝叶斯去噪**：
  - 将情景划分为内部重叠格（Regime I）、高玩共识边界格（Regime II，识别必抓/无人抓取的极端牌）与样本不足格（Regime III）。
  - 在同稀有度内部重叠格上以 REML 估计真实强度方差 $\hat{\tau}_R^2$，计算经验贝叶斯后验 $\widetilde{\Delta p}$、剥离抽样误差的稀有度阈值 $(\lambda_1, \lambda_2, \lambda_2^{\text{stage}})$ 与非对称极值平衡准则。
- **严谨的数据边界**：支持模拟演示、官方 NDJSON 回放向前重放（`verified_forward_replay`）与严格无同层并发变更的原生 `.run` 前向重建（`exact_native_forward`），绝不拿终局卡组或层末状态回填决策前快照。数据规范见 [数据契约](docs/data-contract.md)。

## 项目结构

```text
├── config.toml                   # 默认研究配置（固定门槛 WR >= 20%）
├── config.sensitivity25.toml     # 敏感性对照配置（WR >= 25%）
├── config.protocol.toml          # 原始两级高玩队列配置
├── pyproject.toml                # 包定义与依赖声明
├── requirements-lock.txt         # 验证环境精确依赖版本
├── docs/                         # 方法论文档、数据契约、队列说明与图表
│   ├── causal_balance_methodology.md
│   ├── data-contract.md
│   ├── native-cohort.md
│   └── figures/
├── scripts/                      # 实验复现、全卡表导出与 v0.114 对照绘图脚本
│   ├── run_causal_experiment.py
│   ├── run_expanded_2phase.py
│   ├── export_card_table.py
│   └── plot_all_six_v0114.py
├── src/spire_balance/            # 核心 Python 包
└── tests/                        # 单元测试与端到端合成管线测试
```

## 安装与快速演示

在 Windows PowerShell 中：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,report]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\spire-balance.exe --config config.toml demo --output outputs\demo
```

`demo` 命令会生成 960 局带模拟标记的合成数据并完整执行准备、交叉拟合、校准、REML 收缩与报告输出，结果位于 `outputs/demo/analysis/`（模拟数据仅用于管线验证，不代表真实卡牌强度）。

## 实验数据集下载（GitHub Releases）

本研究所使用的 **愚者（FOOL）`v0.113.0` + `v0.113.1` / A10 / 标准单人** 全部轨迹及复现配套数据（数据来源：Spire Codex 公开导出）已打包发布在 GitHub Releases：

- **Release 页面**：[v0.113 愚者 A10 轨迹与复现数据集 (`v0.1.0-data`)](https://github.com/wkzMagician/SpireCausalAnalysis/releases/tag/v0.1.0-data)
- **压缩包直链**：[`fool-v0.113-a10-native-and-repro.tar.gz`](https://github.com/wkzMagician/SpireCausalAnalysis/releases/download/v0.1.0-data/fool-v0.113-a10-native-and-repro.tar.gz)（约 12.63 MB，附 `SHA256SUMS.txt`）

压缩包内含 26 个文件，解压至仓库根目录即自动落位到 `data/`：
- `data/native-study/pool/shards/`：全部 3,252 局 `v0.113.0`/`v0.113.1` 愚者 A10 标准单人原生 `.run` 轨迹分片（8 个 `.jsonl.gz`，含 1,348 局可识别账号对局 + 1,904 局匿名对局）
- `data/causal-v2/combined-runs.jsonl` & `data/rerun-20261130-wr20/verified/runs.jsonl`：合并前向重建后的 1,314 局标准决策轨迹与 309 局官方回放核验轨迹
- `data/player-history/history.jsonl`：候选账号全版本 A10 标准单人历史战绩（37,237 条）
- `data/raw/definitions/`、`data/rerun-20261130-wr20/verified/cards.json`、`data/archived/v0.113.1/zhs/cards.json`、`data/reference/metrics-v0.113.*.json`：匹配补丁版本的中英文卡库、角色/遗物定义与原生 Lift 指标

下载并解压到仓库根目录后，即可直接复现全部实验与图表：

```powershell
# 在仓库根目录解压（Windows 10/11 与 Linux/macOS 均自带 tar）
tar -xzf fool-v0.113-a10-native-and-repro.tar.gz
```

## 数据采集与真实实验流程

FOOL 是 **public-beta 原生角色**，本项目使用上游归档定义并校验 Git blob SHA 与文件 SHA256，确保卡库与目标补丁版本严格一致。

### 1. 命令行采集与标准估计

```powershell
.\.venv\Scripts\spire-balance.exe --config config.toml definitions
.\.venv\Scripts\spire-balance.exe --config config.toml replay-index
.\.venv\Scripts\spire-balance.exe --config config.toml player-history
.\.venv\Scripts\spire-balance.exe --config config.toml collect-replays
.\.venv\Scripts\spire-balance.exe --config config.toml native-metrics
.\.venv\Scripts\spire-balance.exe --config config.toml convert-replays
.\.venv\Scripts\spire-balance.exe --config config.toml prepare --history data\player-history\history.jsonl --runs data\verified\runs.jsonl --cards data\verified\cards.json --history-complete --output data\prepared
.\.venv\Scripts\spire-balance.exe --config config.toml estimate --prepared data\prepared --output outputs\analysis
```

普通 `.run` 池扩样与容量审计流程详见 [普通日志扩样说明](docs/native-cohort.md)。可选环境变量 `SPIRE_CODEX_API_KEY` 仅通过 HTTP 请求头传递，不会写入任何输出文件。

### 2. 合并池实验与图表脚本

当本地已准备好 `data/` 目录中的冻结数据时，可直接运行：

```powershell
# 主实验（WR >= 20% / 25% 合并回放与原生 .run 池）
.\.venv\Scripts\python.exe scripts\run_causal_experiment.py

# 导出 79 张愚者奖励卡汇总 CSV 与 Markdown 统计表
.\.venv\Scripts\python.exe scripts\export_card_table.py --out-dir outputs\causal-v2-wr20

# 全池放宽 + 两时期合并（Early / Late）实验
.\.venv\Scripts\python.exe scripts\run_expanded_2phase.py

# 绘制全部 6 张 v0.114.0 平衡改动四象限对照图
.\.venv\Scripts\python.exe scripts\plot_all_six_v0114.py
```

## 主要输出文件说明

| 文件 | 内容 |
| --- | --- |
| `report.md` | 队列规模、分稀有度 REML 阈值、建议清单、Top 10 正/负向去噪效应与共识边界卡 |
| `effects.csv` | 逐卡逐情景的原始/去噪 $\Delta p$、聚类 SE、上下界、Regime 分类、两臂样本/ESS 与核心 SMD |
| `recommendations.csv` | 非对称极值公式命中状态、平衡诊断与最终建议（`buff`、`nerf_first_copy`、`nerf_stage_dominant`、`nerf_multiple_copies_priority`、`boundary_consensus_*`） |
| `balance_smd.csv` | 6 项核心预后混杂变量加权前后的标准化均值差（SMD）及容差检验 |
| `overlap_histogram.csv` | 按情景和处理臂分组的未截断倾向概率直方图数据 |
| `thresholds.json` | 分稀有度 REML 先验均值 $\hat{\mu}_{R,0}$、真实标准差 $\hat{\tau}_R$ 与校准阈值 |
| `card_utilities.json` | 条件多项选择模型学得的各卡揭示性偏好效用 $\alpha_x$ |
| `nuisance_oof.parquet` | 折外 `e_raw`、`e`、`mu0`、`mu1`、`baseline_logit`、`psi` 等逐行预测 |
| `group_folds.csv` / `fold_audit.csv` | 玩家分组折分配与每折训练/测试屏数、SVD 维度审计 |
| `lift_rank_comparison.csv` / `ranking_reversals.csv` | 同稀有度因果摘要与原生 Lift 的排名对比及反转对 |
| `metadata.json` | 配置、源码与准备文件 SHA256、依赖版本及数据完整性声明 |

## 数据接口参考

- [Spire Codex Developers](https://spire-codex.com/developers)
- [Spire Codex OpenAPI](https://spire-codex.com/openapi.json)
- [导出 Manifest](https://spire-codex.com/api/exports/runs/manifest)
- [上游导出路由](https://github.com/ptrlrd/spire-codex/blob/main/backend/app/routers/exports.py)

`data/` 与 `outputs/` 目录默认被 `.gitignore` 忽略，不纳入版本控制。
