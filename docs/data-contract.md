# 决策级数据契约：spire-balance/v1

输入是 UTF-8 JSONL，每行一局；也可读独立 JSON `.run` 或 `.json` 文件。gzip 通过文件魔数识别。目录输入递归读取 `.run`、`.jsonl`、`.gz`；卡库为独立 JSON 文件。

## 卡库

卡库必须含目标角色的**完整可研究牌池**及任何可能出现在卡组/候选项中的其他牌。ID 归一化会去掉 `CARD.` 等前缀并转大写。同一 ID 不允许重复。升级状态不是不同卡名，记录在卡牌实例上。

以下均为示例模拟 ID，不能代替真实 FOOL 卡库：

```json
[
  {"id":"STRIKE_FOOL","name":"模拟打击","character":"FOOL","type":"ATTACK","rarity":"BASIC"},
  {"id":"DEMO_0","name":"模拟牌 0","character":"FOOL","type":"ATTACK","rarity":"COMMON","native_lift":0.02},
  {"id":"DEMO_1","name":"模拟牌 1","character":"FOOL","type":"SKILL","rarity":"UNCOMMON"},
  {"id":"DEMO_2","name":"模拟牌 2","character":"FOOL","type":"POWER","rarity":"RARE"}
]
```

也接受公开 API 的 `color`、`type_key`、`rarity_key`。`native_lift` 可选，只用于结果排序对比；竞争牌模型默认使用训练折内的抓取率，避免全数据 Lift 泄露结果。卡库稀有度支持 COMMON/UNCOMMON/RARE/BASIC/SPECIAL 等非奖励类型；后者不进入阈值和建议。

## 对局与事件

```json
{
  "schema":"spire-balance/v1",
  "state_provenance":"instrumented_pre_decision",
  "run_id":"unique-run-id",
  "player_token":"stable-pseudonymous-token",
  "version":"v0.113.1",
  "character":"FOOL",
  "ascension":10,
  "mode":"standard",
  "player_count":1,
  "won":true,
  "started_at":"2026-11-01T10:00:00Z",
  "ended_at":"2026-11-01T11:00:00Z",
  "completed_floors":45,
  "was_abandoned":false,
  "is_custom_game":false,
  "modifiers":[],
  "initial_state":{
    "deck":[{"id":"STRIKE_FOOL","upgraded":false}],
    "hp":60,"max_hp":75,"gold":100,"relics":[],
    "boss_id":"PREDETERMINED_ACT1_BOSS",
    "elites_defeated":0,
    "previous_combat_damage":0
  },
  "events":[
    {"type":"state","floor":2,"act":1,"values":{"hp":55,"gold":115,"previous_combat_damage":5}},
    {"type":"choice","choice_id":"floor2-screen0","floor":2,"act":1,"act_floor":2,
     "is_boss_reward":false,"options":["DEMO_0","DEMO_1","DEMO_2"],"chosen":"DEMO_0"},
    {"type":"upgrade_card","floor":3,"act":1,"card":{"id":"DEMO_0","upgraded":false}},
    {"type":"gain_card","floor":4,"act":1,"card":{"id":"DEMO_1","upgraded":false}},
    {"type":"remove_card","floor":5,"act":1,"card":{"id":"STRIKE_FOOL","upgraded":false}}
  ]
}
```

顶层历史信息必须可靠，即使本局未被白名单选中。时间可用 Unix 秒或带 UTC 时区的 ISO 时间；不允许无时区时间。`ended_at` 用于保证玩家水平特征只读取决策前已知的历史胜负。

`state_provenance` 仅允许：

- `instrumented_pre_decision`：采集器在决策前直接记录的状态。
- `verified_forward_replay`：经独立核实、从初始状态向前重放的完整事件。
- `exact_native_forward`：原生 `.run` 中严格排除同层并发变更后的前向状态重建。
- `synthetic`：模拟数据，强制标记报告为演示。

该字段是对数据来源的声明，不能仅改字段名就将原生日志变为已验证数据。原始来源、采集器版本和重放验证证据应保存在数据的随附记录中。

事件按真实发生顺序排列；同层可以多个事件，不按事件类型重新排序：

|type|语义|
|---|---|
|`state`|在事件发生时覆盖 `values` 中列出的状态，可含完整 `deck` 和 `relics` 快照；不得包含未来状态|
|`gain_card`|增加卡牌；用于事件/商店等来源；不得重复记录 `choice` 自动加入的牌|
|`remove_card`|移除一张匹配 ID 与升级状态的牌；移除不存在的牌报错|
|`upgrade_card`|升级一张匹配实例；必须准确记录被升级前的状态|
|`choice`|严格三张不同候选牌，一张或零张被选择；`chosen:null` 表示跳过|

`choice` 先为每张目标角色候选牌输出旧状态样本，再将所选牌加入卡组。因此同一三选一里所选牌不会增加自己的 `k_x`，也不会污染另两张牌的特征。

进入新幕必须先有 `state` 事件，明确新幕预先确定的 `boss_id` 并重置 `elites_defeated`。不得读取后来真正打到或死亡于哪个 Boss 来补值。精英战斗完成、资源奖励、遗物变动与药水效果应在正确时间写入状态。选牌前打过精英则计入旧状态；未来精英不计入。

`previous_combat_damage` 是已经结束的上一场战斗受伤量，用于安慰剂结果，并不直接加入调整集。缺失时保留主结果估计，但安慰剂诊断失败，不会发布依赖它的正式建议。

若原生 `.run` 的一个楼层中有多次奖励、转化、复制或遗物触发，适配器必须证明顺序，或在每次选择前记录完整快照；不能在不确定时任意假定“先选牌后拿遗物”等顺序。

## 历史输入

官方历史列表可使用仅承载历史结果的 `spire-balance/history-summary/v1` 格式：

```json
{"schema":"spire-balance/history-summary/v1","run_id":"hash","player_token":"token","version":"v0.111.1","character":"FOOL","ascension":10,"mode":"standard","player_count":1,"won":1,"completed_floors":30,"was_abandoned":false,"outcome_available_at":"2026-11-01T12:00:00Z"}
```

这里的 `outcome_available_at` 是服务器已收到该结果的时刻，不是伪造的对局开始/结束时间。严格 U 只用该时刻早于目标局开始的结果，并排除当前局及整个验证折。摘要无需、也不能充当目标对局的事件轨迹；目标局真实时间和完整状态仍来自配对回放与 `.run`。原生 `.run` 只有活动时长时，未知的真实完成时刻不会由活动时长猜补。

标准单人历史列表不返回完整 modifiers 载荷；这个来源限制会进入 `history_audit.json`。目标回放另核对记录器的玩法模组标记，研究结论限定于通过来源和重建审核的可用队列。

`--history` 可直接读取原生导出，它只提取 `run_hash`、`player_token`、版本、角色、模式、胜负、时间和对局范围信息。也可传入上述标准格式；历史标准格式无需 `initial_state/events/state_provenance`。

历史应包括目标对局；目标 ID 的胜负、玩家、版本、时间必须与轨迹一致。去重按 run_id；冲突重复报错。匿名对局不进入白名单，不能用 Steam ID 代替导出方的稳定 `player_token`。

原生格式没有可靠的“第一层已完成”专门标志时，对首节点就放弃的局使用明确的保守过滤：`was_abandoned=true` 且只有 0–1 个历史节点则排除；正常战斗失败仍计为失败。标准格式应由采集器明确提供 `completed_floors`。

## 数据交付检查

运行 `audit` 检查原生输入字段；使用完整历史与验证后的卡库/轨迹运行 `prepare`。检查 `prepare_audit.json` 的拒绝数、严格及备选人群覆盖、金卡分母、每格样本，以及 `rejections.jsonl` 的原因。即使某些轨迹被拒绝，只要该局历史战绩有效，仍可计入玩家完整历史。
