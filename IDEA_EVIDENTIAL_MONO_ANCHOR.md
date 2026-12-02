# Evidential Mono-Anchor（证据融合基准线 / EMA）— 项目主线定稿

## 1. 核心定位
在多源视觉推理 RLVR（基于 `Qwen2.5-VL-3B` 与 `verl`，面向 `LLVIP` 红外、`SpatialQA` 深度、`nuScenes` 6 视角、`OCR-VQA` 双图富文本）中，将 MARS 的“单图奖励简单算术平均锚点（`mean`）”升级为基于主观逻辑 / Dempster-Shafer 证据理论（TMC / ECML）的 **证据融合基准线（Evidential Mono-Anchor, EMA）**。

## 2. Motivation（为什么要改）
1. **多图互害普遍存在**：`Qwen2.5-VL-3B` 单看红外 / 单看彩色的表现常高于两图同看，传统 GRPO/DAPO 只在多图组内比高低，无法感知跨源退化。
2. **MARS 的“简单平均（`mean`）”不分好图烂图**：
   - 当某张图模糊/全黑/无目标而瞎猜时（如夜间全黑 RGB、深度图噪点、`nuScenes` 6 个摄像头中 5 个未拍到目标的盲视角），`0` 分烂图会直接把单源及格线拉低（如 `1.0` 与 `0.0` 平均只剩 `0.5`，6 视角甚至被拉低到 `0.17`），失去锚定约束力；
   - 当两张图都很笃定但答案冲突时，简单平均只会糊涂取中间值；
   - 当只有弱图靠低置信度蒙对（如二分类 `Yes/No` 或四选一蒙中）时，若硬取最好单图（`max`），又会把瞎猫碰死耗子的假高分当成满分标尺过度惩罚多图探索。
3. **3 张图以上的可扩展性缺口**：MARS 主要针对双源设计，未给出 $\ge 3$ 视图下抗盲区稀释且免手调权重的统一标尺构造。

## 3. Method（怎么改）
1. **零额外前向提取单图意见 $\omega_v = (\mathbf{b}_v, u_v)$**：
   - 每张图 $v \in \{1, \dots, V\}$ 单独采 $m$ 条单图回答（$m \in [2, 4]$）；
   - 直接复用 rollout 已算出的答案 token 对数概率（`old_logprob`）与 $m$ 条采样的一致性作为证据量，构造该视图对候选答案的把握度 $\mathbf{b}_v$ 与不确定度 $u_v$（满足 $\sum_k b_{v,k} + u_v = 1$）。
2. **$O(VK)$ 结合律证据合票（TMC / Dempster-Shafer Combination）**：
   - 将 $V$ 张图的意见按结合律两两合成 $\omega_\oplus = \omega_1 \oplus \omega_2 \oplus \dots \oplus \omega_V$：
     $$b_{\oplus, k} = \frac{1}{1 - C}\left(b_{1,k} b_{2,k} + b_{1,k} u_2 + b_{2,k} u_1\right), \quad u_\oplus = \frac{u_1 u_2}{1 - C}, \quad C = \sum_{i \neq j} b_{1,i} b_{2,j}$$
   - 天然支持 $V \ge 3$（如 `nuScenes` 6 视角），复杂度仅 $O(VK)$。
3. **替换优势函数中的锚点标尺**：
   - 用融合后对正确答案的投影概率 $P_\oplus(a^*)$（折算至奖励尺度）替换 MARS 的单图平均分，计算 GRPO / DAPO 优势。核心代码仅需改动单图采样数 $m$、答案 token `old_logprob` 提取与 `core_algos.py` 优势归一化处。

### 三大自适应性质（免手调权重）
- **烂图自动弃权**：瞎猜/盲视角的不确定度 $u_v \to 1$，合票时自动退化为弃权，绝不拉低好图的及格线；
- **多图共识抬升标尺**：多张图高把握且一致时，$u_\oplus$ 显著下降，$P_\oplus(a^*)$ 自动升高；
- **冲突按把握度裁决**：两图答案打架时按各自把握度裁决，自动在 `mean` 与 `max` 之间平滑切换。

## 4. 相关工作切分与必引基线
- **MARS** (`arXiv:2605.25437`, NeurIPS 2026)：单图 `mean` 锚点主基线。
- **ASTERISM** (`arXiv:2611.32316`, 2026-11-24)：token 级比较全图与最好单图（`max`）概率差重加权 GRPO 优势。我们工作在答案级带不确定度与冲突裁决的证据融合锚点，与之正交，且必须纳入基线与对比讨论。
- **随机丢图 / 噪声参照类（消融/引用）**：ECG-R1 (`2602.04279`)、MAPLE (`2602.11596`)、FrameGRPO (`2610.26022`)、NoisyRollout (`2504.13055`)。
- **其他密切相关需跟踪对比**：RelMLLM (`2611.19493`，RGB+IR 可靠性分层奖励但未改优势锚点)、MIRROR (`2607.21552`)、CAD、GUPO。

## 5. 核心对比矩阵
- 主表基线：`Base`、`CoT-SFT`、`GRPO`、`DAPO`、`MARS (mean)`、`ASTERISM`、**`Evidential Mono-Anchor (Ours)`**。
- 核心机制消融（同代码同起点三组正面对照）：**`mean`（MARS 原版） vs `max`（取最好单图） vs `Evidential`（证据融合，Ours）**，多随机种子报均值与方差。


---

## 6. v3 进化定稿：基于多视图聚类思想的不完备自加权共识锚点（MVC-RL）

结合 v2 实验现象复盘，我们将核心锚点机制升级为 **`MVC-RL`（版本 `v3`）**，将成熟多视图聚类（MVC / IMVC）的两大经典原则严格映射进 RL 优势归一化（完整实验规划见 `EXPERIMENT_PLAN_MVC_RL.md`）：

1. **不完备视图缺失屏蔽（Incomplete-View Masking）**：单看未能捕获目标真值的空图/黑图（如 `nuScenes` 空马路摄像头、`SpatialQA` 全黑深度图、`LLVIP` 全黑夜视图）判定为缺失视图，直接令权重 $w_v = 0$（既不拉低平均分，也不投反对票）。
2. **簇内紧致度自加权（Intra-View Cluster Compactness）**：对答出目标的单视图连采 $m$ 次，计算回答两两亲和度（一致率 / 预测框 IoU）并乘以扣除随机蒙题底分 $1/K$ 后的 `<answer>` 区段概率，自动筛除靠运气蒙对的模糊离群视图。
3. **加权多视图共识闭式解**：统一将 `Vanilla GRPO` ($w_v=0$)、`MARS` ($w_v=1$) 与 `Hard Max` 纳入同一加权共识最小化目标下的特例。
