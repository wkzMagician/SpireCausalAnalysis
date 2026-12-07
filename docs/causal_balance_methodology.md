# 基于因果概率图与 $do$-演算的《杀戮尖塔》单卡平衡性评估原理

**A Causal Probabilistic Framework for Single-Card Balance Evaluation via Causal Bayesian Networks and $do$-Calculus**

---

## 摘要

在《杀戮尖塔》（*Slay the Spire*）等序贯卡牌构筑游戏中，玩家在战斗奖励界面的三选一抓牌行为并非随机分配，而是综合牌组现状、生命资源、楼层进度、本幕首领（Boss）、个人水平及同屏竞争卡牌做出的策略选择。直接统计持牌胜率或抓取率会混入严重的选择偏倚与幸存者偏倚。本文在朱迪亚·珀尔（Judea Pearl）的结构因果模型与因果贝叶斯网络框架下，系统阐述单卡平衡性评估的统计原理：首先构建刻画三选一抓牌机制的因果有向无环图（Causal DAG），确立特定游戏时期与同名牌持有状态下的 $do$-演算条件胜率差 $\Delta p(x \mid c, k)$ 为核心目标量；其次依据后门准则界定五类混杂变量集 $W$，并通过 $do$-演算将干预概率精确转化为选牌条件概率 $P(A = a \mid W)$ 与结果条件概率 $P(V = 1 \mid A = a, W)$ 的数学期望；进而结合条件多项逻辑模型、条件胜率逻辑模型与加权残差校准给出有界双重稳健估计量及玩家聚类标准误；最后利用正态层级经验贝叶斯模型分离有限样本抽样误差与卡牌真实强度方差，在同稀有度分布上标定阈值并建立非对称极值平衡准则。

**关键词**：因果概率模型；因果有向无环图；$do$-演算；后门调整；多项选择模型；双重稳健估计；经验贝叶斯收缩

---

## 1. 问题定义与目标因果量

### 1.1 干预目标与情景划分

在固定游戏版本、角色与进阶等级的标准单人环境下，考察任意目标卡牌 $x$ 出现在三选一奖励界面时的决策问题。每次三选一界面由目标牌 $x$、另外两张同屏竞争牌 $y, z$ 以及“跳过（`skip`）”共同构成四元互斥可行动作集合 $\mathcal{A} = \{x, y, z, \text{skip}\}$。记玩家实际选择的动作为随机变量 $A \in \mathcal{A}$，并定义针对卡牌 $x$ 的二元选择指示变量：

$$
T_x = \mathbb{I}(A = x) \in \{0, 1\}
$$

其中 $T_x = 1$（即 `pick(x)`）表示抓取卡牌 $x$；$T_x = 0$（即 `no pick(x)`）表示放弃卡牌 $x$，并按自然决策倾向转向同屏替代方案 $\{y, z, \text{skip}\}$ 之一。记本局游戏的最终通关结果为二元随机变量 $V \in \{0, 1\}$（$V = 1$ 表示胜利，$V = 0$ 表示失败）。

卡牌构筑游戏中的单卡价值具有显著的阶段分工与边际收益递减特征。为准确刻画卡牌的设计定位，引入二维决策前情景变量 $(C, K_x)$：

1. **游戏时期 $C \in \{S_1, S_2, S_3, S_4\}$**：按游戏进程拐点划分为第一幕前半过渡期（$S_1$）、第一幕后半及首领奖励定型期（$S_2$）、第二幕中期成型期（$S_3$）与第三幕后期决战期（$S_4$）。
2. **已有同名牌状态 $K_x \in \{0, 1+\}$**：按决策发生前牌组中已持有的卡牌 $x$ 张数 $k_x \in \mathbb{N}_0$ 划分为首次抓取（$K_x = 0$，对应 $k_x = 0$）与复数抓取（$K_x = 1+$，对应 $k_x \ge 1$）。

在情景 $(C = c, K_x = k)$ 下，抓取卡牌 $x$ 相对于放弃卡牌 $x$ 的真实因果效应定义为 **$do$-演算条件胜率差**：

$$
\Delta p(x \mid c, k) = P\big(V = 1 \mid do(T_x = 1),\, C = c,\, K_x = k\big) - P\big(V = 1 \mid do(T_x = 0),\, C = c,\, K_x = k\big)
$$

### 1.2 机会成本口径与稀有度内生尺度

采用 $T_x = 1$ 对比 $T_x = 0$ 的机会成本口径具有明确的博弈论含义：在真实对局中，抓牌决策并非在真空中决定是否向牌组塞入一张牌，而是权衡“选择 $x$”与“执行当前菜单下最优替代选择”的相对净收益。

在这一口径下，不同稀有度 $R \in \{\text{普通}, \text{罕见}, \text{稀有}\}$ 天然对应不同的效应基准：一方面，低稀有度卡牌单局出现频率高，当前时点执行 $do(T_x = 0)$ 后，后续楼层仍有较高概率再次遇到并抓取该牌，这一内生期权效应会使普通牌的单步效应绝对幅度温和向零收缩；另一方面，首领奖励池中的稀有牌同屏竞争对手均为稀有牌，替代方案的平均强度更高。因此，$\Delta p(x \mid c, k)$ 衡量的是卡牌 $x$ 在所属掉落生态中的超额胜率贡献，后续平衡性阈值 $\lambda_1(R), \lambda_2(R)$ 按稀有度分层标定。

---

## 2. 因果有向无环图模型（Causal DAG）

### 2.1 图结构与变量拓扑关系

围绕单次三选一奖励决策，按物理因果先后次序将整局游戏中的相关随机变量组织为如图 1 所示的因果有向无环图（Causal Bayesian Network）：

![杀戮尖塔三选一抓牌决策的因果有向无环图](figures/causal_dag_clean.png)

```mermaid
flowchart LR
    subgraph Pre["决策前阶段（Pre-decision）"]
        U["玩家水平 U"]
        Spre["决策前资源状态 S_pre (含 K_x)"]
        F["当前楼层与时期 F (含 C)"]
        B["已知地图与首领 B"]
        RNGc["选牌随机流 cardRng"]
        O["三选一候选池 O = {x, y, z}"]
        A["抓牌决策 A ∈ {x, y, z, skip} (T_x = I(A=x))"]
    end

    subgraph Post["决策后阶段（Post-decision）"]
        Spost["决策后状态 S_post"]
        Mops["后续路线与运营 M_ops"]
        Mcomb["后续战斗表现 M_combat"]
        RNGm["战斗随机流 combatRng"]
        V["最终胜利 V ∈ {0, 1}"]
    end

    U --> Spre
    U --> A
    U --> Mops
    U --> Mcomb
    RNGc -.-> O
    Spre -.-> O
    F -.-> O
    O --> A
    O --> Spost
    Spre --> A
    Spre --> Spost
    F --> A
    F --> Mcomb
    B --> A
    B --> Mcomb
    A ==> Spost
    Spost ==> Mops
    Spost ==> Mcomb
    Mops ==> Mcomb
    Mcomb ==> V
    RNGm -.-> Mcomb
```

### 2.2 节点内涵与因果边机制解析

图 1 将全部变量划分为**决策前先决变量**、**核心决策变量**、**决策后中介变量**与**独立随机数流**四个组成部分：

1. **决策前先决变量（蓝色节点）**：
   - **玩家水平 $U$**：表征玩家对角色构筑体系的理解深度与战斗微操能力。$U$ 一方面影响前期积累形成的当前状态（$U \to S_{\text{pre}}$）与当下的抓牌判断（$U \to A$），另一方面持续作用于后续路线规划（$U \to M_{\text{ops}}$）和战斗发挥（$U \to M_{\text{combat}}$）。
   - **决策前资源状态 $S_{\text{pre}}$**：包含选牌瞬间已确定的永久牌组构成（含目标牌已有张数 $K_x$）、持有遗物集合、当前生命值与上限、金币及药水储备。$S_{\text{pre}}$ 决定当前卡组的协同需求与短板（$S_{\text{pre}} \to A$），并直接继承至决策后牌组与资源池（$S_{\text{pre}} \to S_{\text{post}}$）；此外，特定掉落类遗物也会改变候选牌稀有度权重（$S_{\text{pre}} \to O$）。
   - **当前楼层与时期 $F$**：包含连续楼层号 `floor`、所属幕数及阶段划分 $C$。楼层进度既改变稀有度掉落概率（$F \to O$）与玩家的抓牌倾向（$F \to A$，如前期偏重即时过渡、后期偏重体系上限），同时反映剩余路程长度与幸存阶段（$F \to M_{\text{combat}}$）。
   - **已知地图与首领 $B$**：玩家进入每一幕时即可查看本幕首领类型与精英路线分布。玩家会针对即将面对的首领机制提前抓取对策牌（$B \to A$），而首领与路线强度本身直接决定后续战斗难度（$B \to M_{\text{combat}}$）。
   - **三选一候选池 $O = \{x, y, z\}$**：由选牌随机流 `cardRng` 结合当前楼层及遗物修正生成。同屏竞争牌 $y, z$ 的强弱直接左右玩家是否抓取 $x$（$O \to A$）；同时在 `no pick(x)` 情形下，$y$ 或 $z$ 可能被抓入牌组改变新状态（$O \to S_{\text{post}}$）。

2. **核心决策与前向因果路径（红色粗边与绿色中介节点）**：
   - **抓牌决策 $A \in \{x, y, z, \text{skip}\}$**：玩家的实际行动把对应的卡牌（或空集）并入牌组，形成**决策后状态 $S_{\text{post}}$**（$A \to S_{\text{post}}$）。
   - **后续路线运营 $M_{\text{ops}}$ 与后续战斗表现 $M_{\text{combat}}$**：更新后的牌组实力决定玩家后续是否敢于挑战高收益精英路线、在营火升级还是休息、在商店删牌及后续楼层的抓牌决策（$S_{\text{post}} \to M_{\text{ops}}$），并共同决定后续每场战斗的战损与遗物滚雪球效应（$S_{\text{post}} \to M_{\text{combat}}, M_{\text{ops}} \to M_{\text{combat}}$），最终传导至**游戏胜利 $V$**（$M_{\text{combat}} \to V$）。

3. **隔离的底层随机数流（灰色虚线节点）**：
   - 游戏底层将生成奖励牌的 `cardRng` 与控制战斗内洗牌及怪物意图的 `combatRng` 独立维护。两者之间不存在有向连接，`combatRng` 仅作为外生噪声作用于后续战斗结果（`combatRng` $\to M_{\text{combat}}$），与当次选牌决策条件独立。

根据因果贝叶斯网络的马尔可夫分解定理，全图观测与隐变量的联合分布可表示为：

$$
P(U, S_{\text{pre}}, F, B, O, A, S_{\text{post}}, M_{\text{ops}}, M_{\text{combat}}, V) = P(U, S_{\text{pre}}, F, B)\,P(O \mid S_{\text{pre}}, F)\,P(A \mid U, S_{\text{pre}}, F, B, O)\,P(S_{\text{post}} \mid A, S_{\text{pre}}, O)\,P(M_{\text{ops}}, M_{\text{combat}}, V \mid S_{\text{post}}, U, F, B)
$$

---

## 3. 后门调整集与 $do$-演算识别推导

### 3.1 变量因果角色分类

在图 1 的拓扑结构上应用珀尔后门准则（Backdoor Criterion），可将模型外的背景节点、不可控中介节点与充分调整集严格区分开来：

| 变量集合 | 包含节点 | 在因果图中的路径作用与处理原则 |
| :--- | :--- | :--- |
| **最小充分混杂集 $W$（需控制）** | $U, \; S_{\text{pre}}, \; F, \; B, \; O$ | 阻断 $A$ 与 $V$ 之间的全部五条后门路径：<br>1. $A \leftarrow U \to M_{\text{ops}}/M_{\text{combat}} \to V$<br>2. $A \leftarrow S_{\text{pre}} \to S_{\text{post}} \to \dots \to V$<br>3. $A \leftarrow F \to M_{\text{combat}} \to V$<br>4. $A \leftarrow B \to M_{\text{combat}} \to V$<br>5. $A \leftarrow O \to S_{\text{post}} \to \dots \to V$ |
| **中介变量集 $M$（不控制）** | $S_{\text{post}}, \; M_{\text{ops}}, \; M_{\text{combat}}$ | 全部位于核心因果链 $A \to S_{\text{post}} \to M_{\text{ops}} \to M_{\text{combat}} \to V$ 上。保持自然积分消去即可保留完整的总因果效应（含后续自然补抓与运营增益）。 |
| **独立外生随机源（无需控制）** | `cardRng`, `combatRng` | 在给定 $O, S_{\text{pre}}, F$ 后，`cardRng` 到 $V$ 的路径已被截断；`combatRng` 无指向 $A$ 的路径，不构成混杂。 |

### 3.2 $do$-演算消去推导

令充分混杂集 $W = \{U, S_{\text{pre}}, F, B, O\}$。由于情景变量 $(C, K_x)$ 分别包含在 $F$ 与 $S_{\text{pre}}$ 中，记 $W = \{C, K_x, W_{\text{rest}}\}$，其中 $W_{\text{rest}}$ 表示 $W$ 中除 $(C, K_x)$ 外的其余混杂分量。对任意 $t \in \{0, 1\}$，按以下三步消去 $P(V = 1 \mid do(T_x = t), C = c, K_x = k)$ 中的 $do(\cdot)$ 算子：

1. **全概率展开**：在条件 $(C = c, K_x = k)$ 下对 $W_{\text{rest}}$ 展开：
   $$P(V = 1 \mid do(T_x = t), c, k) = \int P(V = 1 \mid do(T_x = t), w, c, k)\, dP(w \mid do(T_x = t), c, k)$$
2. **应用 $do$-演算规则 2（行动与观测交换）**：在删去决策节点出边的子图 $G_{\underline{A}}$ 中，前向因果链 $A \to S_{\text{post}}$ 被移除，而 $W = \{W_{\text{rest}}, C, K_x\}$ 阻断了全部后门路径且不含 $A$ 的任何后代节点，满足 $d$-分离条件 $(V \perp T_x \mid W_{\text{rest}}, C, K_x)_{G_{\underline{A}}}$。因此可将干预算子替换为条件观测：
   $$P(V = 1 \mid do(T_x = t), w, c, k) = P(V = 1 \mid T_x = t, w, c, k)$$
3. **应用 $do$-演算规则 3（删除无关干预）**：在删去决策节点入边的子图 $G_{\overline{A}}$ 中，$W_{\text{rest}}, C, K_x$ 均为先决变量而非 $A$ 的后代，满足 $(W_{\text{rest}} \perp T_x \mid C, K_x)_{G_{\overline{A}}}$。因此条件混杂分布不受干预影响：
   $$P(w \mid do(T_x = t), c, k) = P(w \mid c, k)$$

将上述两式代回展开式并对 $t = 1, 0$ 相减，得到观测可识别公式：

$$
\Delta p(x \mid c, k) = \mathbb{E}_{W_{\text{rest}} \mid C=c, K_x=k} \Big[ P(V = 1 \mid T_x = 1, W) - P(V = 1 \mid T_x = 0, W) \Big]
$$

进一步利用多值决策节点 $A \in \{x, y, z, \text{skip}\}$ 的互斥完备关系 $\sum_{a \in \mathcal{A}} P(A = a \mid W) = 1$：
- 当 $T_x = 1$ 时，事件等价于 $A = x$，记条件胜率函数为：
  $$\mu_1(W) \equiv P(V = 1 \mid T_x = 1, W) = P(V = 1 \mid A = x, W)$$
- 当 $T_x = 0$（即 $A \ne x$）时，由条件全概率公式，放弃 $x$ 后的条件期望胜率 $\mu_0(W)$ 精确分解为转向其余三个选项 $\{y, z, \text{skip}\}$ 的条件概率加权和：
  $$\mu_0(W) \equiv P(V = 1 \mid T_x = 0, W) = \sum_{a \in \{y, z, \text{skip}\}} \frac{P(A = a \mid W)}{1 - P(A = x \mid W)} \, P(V = 1 \mid A = a, W)$$

至此，目标因果量 $\Delta p(x \mid c, k) = \mathbb{E}_{W \mid C=c, K_x=k}[\mu_1(W) - \mu_0(W)]$ 完全由因果图上的两张基础条件概率分布——**选牌概率分布 $P(A = a \mid W)$** 与 **动作条件胜率分布 $P(V = 1 \mid A = a, W)$**——唯一确定。

---

## 4. 混杂变量的数学控制原理与双重稳健概率估计

由于混杂向量 $W = \{U, S_{\text{pre}}, F, B, O\}$ 包含连续变量、高维集合（牌组与遗物）与组合菜单（同屏三张候选牌），无法通过离散分格直接精确匹配求和。本节阐述如何将五类混杂变量映射为数学特征，并在选牌模型与胜率模型中实施联合统计控制。

### 4.1 五类混杂变量的特征化表征

将决策瞬间 $(i, t)$ 的混杂集 $W_{i,t}$ 分解为**局势状态表征向量 $z_{i,t} \in \mathbb{R}^d$**（承载 $U, S_{\text{pre}}, F, B$）与**候选菜单索引集 $\mathcal{O}_{i,t} = \{x, y, z\}$**（承载竞争环境 $O$）：

1. **玩家水平 $U$ 的表征**：利用该玩家在先验独立对局中的胜场 $w_u$ 与总场次 $n_u$，通过 Beta-Binomial 共轭先验构造平滑技能估计 $\hat{u}_i = \frac{w_u + \alpha_0}{n_u + \alpha_0 + \beta_0}$ 与对数经验量 $\log(1 + n_u)$（先验超参数 $\alpha_0, \beta_0$ 由总体边际矩匹配确定）。
2. **决策前资源状态 $S_{\text{pre}}$ 的表征**：由标量资源特征（当前生命比例 $\text{hp}/\text{max\_hp}$、最大生命值、对数金币 $\log(1+\text{gold})$、牌组总厚度 $|D|$、已有目标牌张数 $k_x$、攻击/技能/能力/升级/状态诅咒牌占比、持有遗物总数）与**流派低维子空间向量**共同组成。其中，针对高维牌组多重集与遗物集合，分别对牌组计数矩阵和遗物指示矩阵做截断奇异值分解（Truncated SVD），提取低维正交潜因子 $v_{\text{deck}} \in \mathbb{R}^{d_1}$ 与 $v_{\text{relic}} \in \mathbb{R}^{d_2}$，在保留流派协同结构的同时将特征维数约束在稠密低维空间。
3. **当前楼层与时期 $F$ 的表征**：包含连续楼层号 `floor`、幕数指示量、首领奖励指示量 `is_boss_reward` 以及时期分类变量 $C \in \{S_1, S_2, S_3, S_4\}$。
4. **已知地图与首领 $B$ 的表征**：当前幕首领类型的定类编码以及本幕当前已击败精英数。
5. **同屏竞争牌 $O = \{y, z\}$ 的耦合控制**：不同于将竞争牌简单压缩为单一均值而损失信息，或将其展开为高维稀疏独热向量，我们在下述多项选择模型与动作胜率模型中**直接对同屏全部四个可行动作 $\{x, y, z, \text{skip}\}$ 联合建模**，使竞争牌 $y, z$ 在当前局势 $z_{i,t}$ 下的精确效用和胜率直接参与分母归一化与替代期望合成。

### 4.2 双通道统计控制机制：选牌模型与胜率模型

在统计因果推断中，控制混杂变量 $W$ 存在两条互补的作用通道：**建模 $W \to A$ 以消除选择偏倚**，以及**建模 $(W, A) \to V$ 以剥离局势基准差异**。将样本按玩家账号划分为 $K$ 个互斥折叠进行交叉拟合（Cross-fitting），在每一训练折上联合全牌池所有选牌界面拟合如下两个参数化条件概率模型：

#### （1）选牌机制控制：条件多项逻辑模型 $P_\theta(A = a \mid W)$

依据离散选择理论（McFadden, 1974），在给定局势 $z_{i,t}$ 与菜单 $\mathcal{O}_{i,t} = \{x, y, z\}$ 时，为每个可行选项赋予效用函数：

- 跳过效用：$s_\theta(\text{skip}, z_{i,t}) = \alpha_{\text{skip}, C_{i,t}} + \boldsymbol{\theta}_{\text{skip}}^\top z_{i,t}$
- 候选牌 $a \in \{x, y, z\}$ 的抓取效用：
  $$s_\theta(a, z_{i,t}) = \alpha_a + \alpha_{a, C_{i,t}} + \gamma_a \mathbb{I}(k_{i,t,a} \ge 1) + \gamma_{\text{cnt}} k_{i,t,a} + \gamma_{\text{up}} \mathbb{I}(\text{up}_{i,t,a}) + \mathbf{w}_a^\top z_{i,t}^{\text{sub}}$$

其中 $\alpha_a, \alpha_{a,C}, \gamma_a$ 刻画卡牌固有偏好与时期、复数效应，$\mathbf{w}_a^\top z_{i,t}^{\text{sub}}$ 捕捉卡牌对当前血量、流派潜因子及玩家水平的条件响应，参数施加层级 $L_2$ 正则化并通过最大化多项对数似然求解。由此给出严格满足概率和等于 $1$ 的选择概率表：

$$
\hat{\pi}(a \mid W_{i,t}) \equiv \hat{P}(A_{i,t} = a \mid W_{i,t}) = \frac{\exp\big(s_{\hat{\theta}}(a, z_{i,t})\big)}{\exp\big(s_{\hat{\theta}}(\text{skip}, z_{i,t})\big) + \sum_{c' \in \{x,y,z\}} \exp\big(s_{\hat{\theta}}(c', z_{i,t})\big)}
$$

目标牌 $x$ 的倾向得分即为 $\hat{e}_{i,t,x} = \hat{\pi}(x \mid W_{i,t}) \in (0, 1)$。当同屏出现强力竞争牌 $y$ 时，$s_{\hat{\theta}}(y, z_{i,t})$ 增大使分母自然抬升，$\hat{e}_{i,t,x}$ 随之准确降低，从而在概率层面精确控制了同屏竞争混杂。

#### （2）结果机制控制：带局势基线的条件胜率模型 $P_\phi(V = 1 \mid A = a, W)$

记逻辑斯蒂函数为 $\sigma(u) = (1 + e^{-u})^{-1}$。将条件通关概率分解为**当前局势基础胜率对数几率 $g_\phi(z_{i,t})$** 与 **动作条件增益项**：

$$
\hat{Q}(W_{i,t}, a) \equiv \hat{P}(V_i = 1 \mid A_{i,t} = a, W_{i,t}) = \sigma\Big( g_\phi(z_{i,t}) + \beta_a + \beta_{a, C_{i,t}} + \eta_a \mathbb{I}(k_{i,t,a} \ge 1) + \boldsymbol{\xi}_a^\top z_{i,t}^{\text{sub}} \Big)
$$

其中 $g_\phi(z_{i,t})$ 吸收玩家水平 $U$、当前血量牌组质量 $S_{\text{pre}}$、楼层幸存红利 $F$ 以及首领难度 $B$ 对基础通关率的直接影响；$\beta_a, \beta_{a,C}, \eta_a, \boldsymbol{\xi}_a$ 则度量在相同局势基准下选择动作 $a$ 带来的胜率变化。将折外预测代入第 3.2 节识别公式，即得控制 $W$ 后的初始条件胜率对：

$$
\hat{\mu}_{1,i} = \hat{Q}(W_{i,t}, x), \qquad \hat{\mu}_{0,i} = \sum_{a \in \{y, z, \text{skip}\}} \frac{\hat{\pi}(a \mid W_{i,t})}{1 - \hat{e}_{i,t,x}}\,\hat{Q}(W_{i,t}, a)
$$

### 4.3 有界双重稳健校准与聚类标准误

为使情景子集 $\mathcal{I}_{x,c,k}$（样本量 $n = |\mathcal{I}_{x,c,k}|$）上的效应估计兼具**双重稳健性**（即选牌模型 $\hat{\pi}$ 与胜率模型 $\hat{Q}$ 只要其中之一设定一致，最终估计即渐近无偏）与**概率有界性**（胜率严格属于 $(0,1)$，胜率差严格属于 $(-1,1)$），采用对数几率加权残差校准法（Robins et al., 2007）：

在内部重叠域样本上，对初始预测 $\hat{\mu}_{1,i}, \hat{\mu}_{0,i}$ 引入标量校准参数 $(\hat{\delta}_1, \hat{\delta}_0)$：

$$
\hat{\mu}_{1,i}^* = \sigma\big(\operatorname{logit}(\hat{\mu}_{1,i}) + \hat{\delta}_1\big), \qquad \hat{\mu}_{0,i}^* = \sigma\big(\operatorname{logit}(\hat{\mu}_{0,i}) + \hat{\delta}_0\big)
$$

其中 $(\hat{\delta}_1, \hat{\delta}_0)$ 由如下一维单调逆概率加权残差归零方程唯一确定：

$$
\sum_{i \in \mathcal{I}_{x,c,k}} \frac{T_{x,i}}{\hat{e}_i}\big(V_i - \hat{\mu}_{1,i}^*\big) = 0, \qquad \sum_{i \in \mathcal{I}_{x,c,k}} \frac{1 - T_{x,i}}{1 - \hat{e}_i}\big(V_i - \hat{\mu}_{0,i}^*\big) = 0
$$

情景 $(c, k)$ 下卡牌 $x$ 的条件因果胜率差估计量即为校准后反事实胜率的样本均值差：

$$
\widehat{\Delta p}(x \mid c, k) = \frac{1}{n} \sum_{i \in \mathcal{I}_{x,c,k}} \hat{\mu}_{1,i}^* - \frac{1}{n} \sum_{i \in \mathcal{I}_{x,c,k}} \hat{\mu}_{0,i}^* \;\in\; (-1, 1)
$$

根据 M-估计渐近展开，单条观测的经验影响函数为：

$$
\hat{\psi}_i = \big(\hat{\mu}_{1,i}^* - \hat{\mu}_{0,i}^* - \widehat{\Delta p}(x \mid c, k)\big) + \hat{\kappa}_1 \frac{T_{x,i}(V_i - \hat{\mu}_{1,i}^*)}{\hat{e}_i} - \hat{\kappa}_0 \frac{(1 - T_{x,i})(V_i - \hat{\mu}_{0,i}^*)}{1 - \hat{e}_i}
$$

其中自归一权重因子 $\hat{\kappa}_1 = \frac{\sum_j \hat{\mu}_{1,j}^*(1-\hat{\mu}_{1,j}^*)}{\sum_j (T_{x,j}/\hat{e}_j)\hat{\mu}_{1,j}^*(1-\hat{\mu}_{1,j}^*)}$，$\hat{\kappa}_0$ 对称定义。考虑到同一局内多次选牌共享终局 $V$ 且同一玩家的多局对局共享潜在操作特征，将影响函数按独立玩家账号 $u \in \{1, \dots, G\}$ 聚合求和得 $S_u = \sum_{i \in \mathcal{I}_{x,c,k} : u(i)=u} \hat{\psi}_i$，得到聚类稳健标准误：

$$
SE_{x,c,k} = \sqrt{\frac{G}{G - 1} \cdot \frac{1}{n^2} \sum_{u=1}^{G} S_u^2}
$$

*(注：对于高水平群体中抓取率趋近 $1$ 或 $0$ 的极端卡牌，因某侧条件概率缺乏观测样本支撑而不满足内点正值性条件，其平衡性信号直接由多项选择模型中的揭示性偏好效用 $\alpha_x + \alpha_{x,c}$ 与聚类抓取率区间单独表征。)*

---

## 5. 层级经验贝叶斯去噪与非对称极值平衡准则

### 5.1 正态层级收缩剥离抽样方差

由有限样本估计得到的 $\widehat{\Delta p}_{x,c,k}$ 围绕真实因果效应 $\Delta p_{x,c,k}$ 存在方差为 $SE_{x,c,k}^2$ 的估计误差。在同稀有度 $R$ 下建立正态两层概率模型（Morris, 1983）：

$$
\Delta p_{x,c,k} \sim \mathcal{N}\big(\mu_{R,c,k},\; \tau_R^2\big), \qquad \widehat{\Delta p}_{x,c,k} \mid \Delta p_{x,c,k} \sim \mathcal{N}\big(\Delta p_{x,c,k},\; SE_{x,c,k}^2\big)
$$

其中 $\mu_{R,c,k}$ 为稀有度 $R$ 在情景 $(c, k)$ 的总体均值，$\tau_R^2$ 为同稀有度卡牌之间的**真实因果强度方差**。由全方差定律，观测估计值的边际方差为 $\operatorname{Var}(\widehat{\Delta p}_{x,c,k}) = \tau_R^2 + SE_{x,c,k}^2$。通过限制极大似然（REML）估计出扣除抽样误差后的真实强度方差 $\hat{\tau}_R^2$ 与均值 $\hat{\mu}_{R,c,k}$ 后，由高斯共轭定理得到每个情景下真实因果效应的后验均值与后验标准差：

$$
w_{x,c,k} = \frac{\hat{\tau}_R^2}{\hat{\tau}_R^2 + SE_{x,c,k}^2}
$$

$$
\widetilde{\Delta p}_{x,c,k} = w_{x,c,k}\,\widehat{\Delta p}_{x,c,k} + (1 - w_{x,c,k})\,\hat{\mu}_{R,c,k}, \qquad \widetilde{SE}_{x,c,k} = \sqrt{w_{x,c,k}} \cdot SE_{x,c,k}
$$

当某情景样本充足（$SE_{x,c,k} \ll \hat{\tau}_R$）时，权重 $w_{x,c,k} \to 1$，后验保留原始观测值；当某情景样本偏少、标准误较大时，估计值按信噪比自动向同稀有度基准平滑收缩，抑制小样本极值波动。

### 5.2 稀有度阈值标定与非对称极值准则

在剥离抽样误差后的同稀有度首张真实效应先验分布 $\mathcal{N}(\hat{\mu}_{R,0}, \hat{\tau}_R^2)$ 上，取下分位点 $q_{\text{low}}$（如 $12.5\%$）与上分位点 $q_{\text{high}}$（如 $87.5\%$）标定增强底线 $\lambda_1(R)$ 与削弱上线 $\lambda_2(R)$：

$$
\lambda_1(R) = \hat{\mu}_{R,0} + \Phi^{-1}(q_{\text{low}})\,\hat{\tau}_R, \qquad \lambda_2(R) = \hat{\mu}_{R,0} + \Phi^{-1}(q_{\text{high}})\,\hat{\tau}_R
$$

结合卡牌设计的非对称定位要求，设卡牌 $x$ 满足样本支撑的有效情景集合为 $\mathcal{S}_x$（其中 $K_x = 0$ 与 $K_x = 1+$ 下的有效时期子集分别记为 $\mathcal{C}_{x,0}$ 与 $\mathcal{C}_{x,1+}$），给定单侧显著性水准对应的分位系数 $z$（如 95% 单侧置信水准下 $z = 1.645$），三类核心平衡性准则表述如下：

1. **增强准则（全情景弱势牌）**：
   $$
   \max_{(c, k) \in \mathcal{S}_x} \Big(\widetilde{\Delta p}_{x,c,k} + z \cdot \widetilde{SE}_{x,c,k}\Big) < \lambda_1(R)
   $$
   其含义为：遍历首张抓取与复数抓取的全部有效时期，即便在最适合该卡发挥的优势情景下，其真实胜率贡献的后验上界依然低于同稀有度底线 $\lambda_1(R)$，表明该牌缺乏有效出场空间（同时覆盖 $K_x = 1+$ 可保护依赖多张同名叠加发力的特定体系牌）。

2. **首张削弱准则（跨时期泛用超模牌）**：
   $$
   \min_{c \in \mathcal{C}_{x,0}} \Big(\widetilde{\Delta p}_{x,c,0} - z \cdot \widetilde{SE}_{x,c,0}\Big) > \lambda_2(R)
   $$
   其含义为：在首次抓取（$K_x = 0$）的所有有效时期中，即便在最不契合该牌的弱势时期，其真实胜率贡献的后验下界仍显著高于上限阈值 $\lambda_2(R)$（排除 $K_x = 1+$ 可避免正常的第 2、3 张边际递减掩盖首张泛用超模）。对于在单一特定时期效应极端突出的卡牌，可对称考察单时期上分位超界条件 $\max_{c \in \mathcal{C}_{x,0}} (\widetilde{\Delta p}_{x,c,0} - z \cdot \widetilde{SE}_{x,c,0}) > \lambda_2^{\text{stage}}(R)$ 以识别局部阶段生态失衡。

3. **复数削弱准则（无边际递减超模牌）**：
   $$
   \min_{c \in \mathcal{C}_{x,1+}} \Big(\widetilde{\Delta p}_{x,c,1+} - z \cdot \widetilde{SE}_{x,c,1+}\Big) > 0
   $$
   其含义为：针对高频出现的普通与罕见牌，在牌组已持有至少一张的前提下，各时期继续抓取复数副本的后验收益下界依然严格为正，表明该牌突破了牌库稀释与边际收益递减机制，具备最高削弱优先级。

---

## 参考文献

1. Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
2. McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in Econometrics* (pp. 105–142). Academic Press.
3. Robins, J. M., Sued, M., Lei-Gomez, Q., & Rotnitzky, A. (2007). Comment: Performance of double-robust estimators when "inverse probability" weights are highly variable. *Statistical Science*, 22(4), 544–559.
4. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68.
5. Morris, C. N. (1983). Parametric empirical Bayes inference: Theory and applications. *Journal of the American Statistical Association*, 78(381), 47–55.
6. Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
