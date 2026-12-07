# 普通 `.run` 样本扩展与人数核对

当前主队列按用户修订要求只使用 Spire Codex，固定为全版本、全角色 A10 标准单人历史至少10局、胜率至少20%。保留所有合格目标对局，目标规模约500局，不强制截断到500。25%队列用于对照；原两级高玩方案保存在 `config.protocol.toml`。

```powershell
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml select-cohort --output data\cohorts\codex-wr20
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.sensitivity25.toml select-cohort --output data\cohorts\codex-wr25
```

选择命令会冻结原始轨迹、账号白名单及其全版本历史，并保留输入文件SHA256。历史未核实的账号不会进入白名单。`history_audit.json`中的完整性仅针对入选账号的平台查询结果，不代表收录玩家从未上传的对局。此时的原始对局数、含三选一记录的局数和最终通过因果重建质检的局数分别统计。

原事件回放研究与普通对局扩展分别保留，原分析结果位于 `outputs/real-analysis/`。
普通 `.run` 的索引不是事件回放索引，完整原始导出筛选结果也不是已认证的因果轨迹。

```powershell
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml native-index --output data\native-study
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml fetch --limit 20000 --output data\raw
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml native-pool --raw data\raw --output data\native-study\pool
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml player-history --candidates data\native-study\candidates-expanded.jsonl --output data\player-history
.\.venv\Scripts\python.exe -m spire_balance.cli --config config.toml cohort-capacity --output outputs\native-capacity
```

`candidates-expanded.jsonl` 是目标版本普通索引的已识别账号，加上从已缓存普通/回放索引中补回的账号。
初次收集可用 `candidates.jsonl`。导出断点恢复应沿用原 `--limit`。

容量表同时给出历史局数、胜率门槛、实际贡献账号、目标版本去重局数及含三选一记录的局数。
只有历史完整的账号才参与门槛比较，失败或未查询账号单列，不当作零胜率。
所有门槛比较都是容量审计，不会更改 `config.toml` 中 20局/50% 与 10局/35% 的主分析设定。

研究是否可行还取决于决策前卡组、资源、Boss 等控制变量的可靠重建。
不能用最终卡组或后续遭遇的 Boss 回填，也不能将匿名局计入可识别账号白名单。
重建后仍须逐卡逐情景核对 N≥50、处理臂样本和重叠度；总对局数并不替代这些检查。
