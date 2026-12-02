# Red-Team Audit Request: Coop-MARS (v4.2) — Motivation, Exact Math, Implementation, and Empirical Anomalies

请你作为顶会（ICML / NeurIPS）审稿人兼 RLVR 系统架构师，对我们正在做的多图视觉推理强化学习方法 **Coop-MARS (v4.2)** 进行**最严苛的找茬与诊断（Find Bugs & Bottlenecks）**。

我们目前的核心困惑是：**离线探针（不训练）显示我们的权重归因把 Advantage 漂移降低了约 60%，且因果打乱对照（Shuffled）非常干净；但真正在单卡 H20 上跑完 24 步 RL 后，相比原版等权 MARS 的实测盲测涨幅只有 `+1.75 ~ +2.5` 分左右，且线上日志暴露了明显的梯度偏置与熵发散现象。**

请你不要客气，直接挑出我们在 **数学公式、RL 梯度动力学、工程实现细节、训练-评测对齐、超参配置** 上的所有潜在 Bug、隐患和设计缺陷，并给出能真正把实训涨幅拉开的最小改动方案。

> 如果你有本地文件读取权限，完整代码位于：`d:\Users\kun.z\Desktop\cvpr\mp\v4_coop_mars\`
> - 核心加权公式：`coop_mars_anchor.py`
> - 子集遮挡打分：`subset_prob_scorer.py`
> - `verl` DAPO Trainer 接线：`trainer_integration_v4.py`（及补丁说明）
> - 离线 16-Subset 探针：`probe_v4_16subsets.py`
> - 训练与评测编排：`run_v4_phase2_duel.py`、`run_v4_overnight_17h.py`
> - 单元测试：`test_v4_cpu_regression.py`
>
> 如果你没有本地文件权限，下面已经完整给出了**一字不差的核心公式、实现逻辑、超参和真实训练日志数据**，可直接基于下文审查。

---

## 1. 研究动机（Motivation）与边界约束

### 1.1 基线背景：MARS（Mono-Anchored Advantage Normalization）
原版 **MARS** 在多源/多图 GRPO 训练时，针对每道包含 $V$ 张图的题目 $x$：
1. 生成 $G$ 条多图 CoT 回答，获得标量奖励 $\{R^{\text{multi}}_g\}_{g=1}^G$（答对 + 格式正确 = `1.5`，答错 + 格式正确 = `0.5`，格式错误 = `0.0`）；
2. 对每张图 $i \in \{1,\dots,V\}$ 单独做 1 次单图回答，获得单图锚点奖励 $\{R^{\text{mono}}_i\}_{i=1}^V$；
3. 把 $G$ 个多图奖励和 $V$ 个单图奖励**等权（权重全为 1）拼在一起**计算均值和标准差，用来归一化多图轨迹的 Advantage：
   $$\mu_{\text{MARS}} = \frac{\sum_{g=1}^G R^{\text{multi}}_g + \sum_{i=1}^V 1 \cdot R^{\text{mono}}_i}{G + V}, \qquad \sigma_{\text{MARS}} = \sqrt{\frac{\sum_{g=1}^G (R^{\text{multi}}_g - \mu)^2 + \sum_{i=1}^V 1 \cdot (R^{\text{mono}}_i - \mu)^2}{G + V}}$$
   $$A_g = \frac{R^{\text{multi}}_g - \mu_{\text{MARS}}}{\sigma_{\text{MARS}} + \varepsilon}$$
   *（注：单图轨迹仅作统计锚点，不对其反传策略梯度；只有 $G$ 条多图轨迹参与策略梯度更新。）*

### 1.2 我们要解决的问题
在实际多图输入（例如多视角相机、混入损坏帧/黑屏帧/无关图/同域干扰图的检索结果）中，不同视图对当前问题的作用截然不同：
- **独立有效图 / 冗余正例图**：单看就能答对；
- **串联互补必需图**：单看答不对，但和别的图组合时必不可少（抽掉会掉分）；
- **纯废图（黑屏 / 街景 / 无关视角）**：毫无信息，单看必错；
- **误导干扰图（Decoy）**：不仅没帮上忙，混在全图里还会带偏模型。

原版 MARS 给所有 $V$ 张图的单图锚点赋予相同权重 `1`，导致无关废图和误导图的低分单图奖励混入锚点池，稀释了锚点均值 $\mu$ 并扭曲了归一化标准差 $\sigma$。

### 1.3 硬性约束（不可妥协）
1. **测试推理 100% 不改**：推理端必须是原版单次多图生成（Single-pass multi-image CoT），绝不在测试时做选图、剪枝或多趟投票。
2. **单一干净机制**：只在训练端改进 MARS 的单图锚点权重 $w = (w_1, \dots, w_V)$，**不加**对比辅助 Loss，**不加**内部 Attention 词级信用重分配（避开 CICA / OVC / VAttnPO 赛道）。

---

## 2. 当前完整方法细节（Method: Coop-MARS v4.2）

### Step A：两个免生成（Zero-Generation）子集观测值
对当前 batch 中保留下来的每个唯一题目（共 $V$ 张图，全集记为 $\mathcal{V}$）：
- 用当前策略模型做 teacher-forcing 前向，只计算直接答案的似然效用 $u(S) \in [0, 1]$（其中 $S \subseteq \mathcal{V}$ 为保留的视图子集）：
  - **遮挡方式**：保持原始 $V$ 个图像槽位、`image_grid_thw` 和 M-RoPE 位置编码完全不变；对于被遮掉的视图 $j \notin S$，将其在归一化后 `pixel_values` 中对应的 ViT patch 张量直接置 `0.0`（等价于输入 CLIP 均值灰图 `RGB=(123,117,104)`）。
  - **效用 $u(S)$ 定义**：为了在无 CoT 前缀下直接读答案概率，子集打分器把原始 prompt 里的 CoT 指令替换为直接作答后缀 `"Answer directly with ONLY the final answer: <answer>"`：
    - 若是选择题（如 `A/B/C/D`），对候选选项首 token 的 log-prob 做候选内 softmax，取正确选项概率 $u(S) = P_{\text{cand}}(y^* \mid S)$；
    - 若是开放短答，取 `<answer>gt</answer>` 答案词的几何平均概率 $u(S) = \exp(\text{mean\_logprob}(y^* \mid S))$。
- 每道题共评估 $\le 2V+2$ 个去重子集：$\emptyset, \mathcal{V}, \{i\}, \mathcal{V}\setminus\{i\}$，得到每张图的两个量：
  $$\Delta^{\text{solo}}_i = u(\{i\}) - u(\emptyset) \quad (\text{单看信息增益})$$
  $$\Delta^{\text{rem}}_i = u(\mathcal{V}) - u(\mathcal{V}\setminus\{i\}) \quad (\text{在场边际贡献 / 抽掉损失})$$

### Step B：零超参权重映射（SoftAvg）与总预算守恒
1. 原始非负得分（`v4_coop_mars`）：
   $$s_i = \max\!\Big(0,\; 0.5 \cdot \max(\Delta^{\text{solo}}_i, 0) + 0.5 \cdot \Delta^{\text{rem}}_i\Big)$$
   （对比消融组 `v4_solo_mars` 用 $s_i = \max(0, \Delta^{\text{solo}}_i)$。）
2. 底噪保护：若 $\sum_{i=1}^V s_i \le 0.02$，回退等权 $\alpha_i = 1/V$；否则 $\alpha_i = s_i / \sum_{j=1}^V s_j$。
3. **总锚点预算强制守恒 $\sum_{i=1}^V w_i = V$**：
   $$w_i = V \cdot \alpha_i$$
   *（例如 4 张图里有 2 张有效真书、2 张黑屏废图时，$\alpha = [0.5, 0.5, 0, 0] \implies w = [2.0, 2.0, 0.0, 0.0]$。）*

### Step C：加权 MARS Advantage 计算与训练实现细节
1. **单图锚点生成方式（注意与原版 MARS 的一处差异）**：
   - 原版 MARS 测第 $i$ 张图的单图奖励 $R^{\text{mono}}_i$ 时，是把第 $i$ 张图重复 $V$ 遍喂给模型：`[I_i, I_i, ..., I_i]`；
   - 我们在 `v4_*` 模式下改成了固定槽位均值灰图占位：`[Gray, ..., I_i, ..., Gray]`（用贪心 `do_sample=False, temp=0` 生成 CoT 并用 `vqa.compute_score` 打分得到 $R^{\text{mono}}_i \in \{0.0, 0.5, 1.5\}$）。
2. **动态组过滤（Filter Groups）**：
   - 在 `v4_*` 模式下，仅根据 $G=8$ 条多图回答自身的标准差过滤：保留 $\text{std}(R^{\text{multi}}_{1..G}) > 10^{-6}$ 的题目（过滤全对或全错的多图组），最多重采样 `max_num_gen_batches=3`。
3. **加权归一化公式**：
   $$W_{\text{tot}} = G + \sum_{i=1}^V w_i = G + V$$
   $$\mu(w) = \frac{\sum_{g=1}^G R^{\text{multi}}_g + \sum_{i=1}^V w_i R^{\text{mono}}_i}{W_{\text{tot}}}, \qquad \sigma(w) = \sqrt{\frac{\sum_{g=1}^G (R^{\text{multi}}_g - \mu(w))^2 + \sum_{i=1}^V w_i (R^{\text{mono}}_i - \mu(w))^2}{W_{\text{tot}}}}$$
   $$A_g = \frac{R^{\text{multi}}_g - \mu(w)}{\sigma(w) + \varepsilon}$$
4. **策略优化超参（基于 `verl` 的 `recipe.dapo.main_dapo`，基座 `Qwen2.5-VL-3B` CoT-SFT 模型）**：
   - `adv_estimator = grpo`（无 Critic 网络）
   - `train_batch_size = 16`, `ppo_mini_batch_size = 16`（即每批 on-policy 只做 1 次梯度步），`rollout.n = 8`，`lr = 1e-6`，`total_training_steps = 24`（764 题训练集只走了 384 题 ≈ 0.5 epoch）
   - `clip_ratio_low = 0.2`, `clip_ratio_high = 0.28`, `clip_ratio_c = 10.0`, `loss_agg_mode = token-mean`
   - `use_kl_loss = True`, `kl_loss_coef = 0.005`, `kl_loss_type = low_var_kl`（*注：事后核对发现原版 MARS 的 `run_dapo_qwen2.5_3b.sh` 设的是 `use_kl_loss=False`、`n=12`、`total_epochs=2`*）

---

## 3. 已跑出的真实实验数据与反常现象（Anomalies）

### 3.1 阶段一：44 道全新未见样本离线探针（`ocrvqa[800:844]`，不训练）—— 表现极好
以 4 槽位干净参考 `[I1, I2, Blank, Blank]` 下固定 `w=[2, 2, 0, 0]` 的 Advantage 为参考真值，测加入 `+2 黑图` 或 `+2 假图` 后的 Advantage 平均绝对漂移（MAE，越低越好）：
- `+2 黑图`：`Uniform MARS = 0.2177` | `Solo = 0.0645` | `Coop = 0.0791` | `Coop-Shuffled = 0.3051` | `Exact-16 Shapley = 0.0831`
- `+2 假图`：`Uniform MARS = 0.2043` | `Solo = 0.1071` | `Coop = 0.0887` | `Coop-Shuffled = 0.2551` | `Exact-16 Shapley = 0.0966`
- 24 张合成串联/反事实卡片上与精确 16-subset Shapley 的 Spearman 相关系数：`Coop = 0.8615` vs `Solo = 0.7441`。

### 3.2 阶段二：24 步实训盲测主表（目前已完成 8 个模型）—— 涨幅偏小！

| 模型组 | 步数 | Haystack 2图 | 4图 | 6图 | 8图 | **Haystack 均分** | NuScenes 退化 | SpatialQA 退化 | 通用 OOD 均分 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cot_sft` (起点) | 0 | 66.0 | 43.0 | 35.0 | 37.0 | **45.25** | 67.67 | 65.83 | 51.22 |
| `s42_grpo` | 24 | 70.0 | 57.0 | 48.0 | 42.0 | **54.25** | 68.00 | 65.83 | 50.46 |
| `s42_coop_shuffled` (打乱对照) | 24 | 70.0 | 55.0 | 49.0 | 43.0 | **54.25** | 67.67 | 64.17 | 50.36 |
| `s42_mars_uniform` | 24 | 71.0 | **61.0** | 50.0 | 43.0 | **56.25** | 68.00 | 66.25 | 50.16 |
| `s42_v4_solo_mars` | 24 | 71.0 | 56.0 | 47.0 | **54.0** | **57.00** | 68.00 | 68.33 | 50.17 |
| `s42_v4_coop_mars` | 24 | **75.0** | 56.0 | **51.0** | 50.0 | **58.00** | **68.67** | 67.08 | 49.95 |
| `s2027_mars_uniform` | 24 | 71.0 | 58.0 | 50.0 | 43.0 | **55.50** | 67.33 | 65.00 | 50.09 |
| `s2027_v4_solo_mars` | 24 | 74.0 | **64.0** | 51.0 | 50.0 | **59.75** | — | — | 50.56 |

### 3.3 线上训练日志扒出来的三大反常证据（重点！！）

| 训练监控指标（24 步全程统计） | `s42_grpo` | `s42_mars_uniform` | `s42_coop_shuffled` | **`s42_v4_solo_mars`** | **`s42_v4_coop_mars`** |
|---|---:|---:|---:|---:|---:|
| 多图训练奖励 `score/mean` (头3步→末3步) | `1.133 → 1.128` | `1.148 → 1.130` | `1.125 → 1.099` | `1.167 → 1.130` | `1.135 → 1.117` |
| **多图平均优势 `advantages/mean`** | **`+0.0004`** | **`+0.1027`** | **`+0.1309`** | **`-0.1874` (!!)** | **`-0.1567` (!!)** |
| **最负单条优势 `advantages/min`** | `-2.486` | `-2.172` | `-2.724` | **`-3.165` (顶满!)** | **`-3.170` (顶满!)** |
| **最大单条优势 `advantages/max`** | `+2.139` | `+2.022` | `+2.649` | `+1.662` (被压缩!) | `+1.792` (被压缩!) |
| **`actor/pg_loss` 均值** | `-0.0011` | `-0.1031` | `-0.1316` | **`+0.1876` (反号!)** | **`+0.1570` (反号!)** |
| **策略熵 `entropy` (头3步→末3步)** | `0.434 → 0.417` | `0.431 → 0.392` | `0.436 → 0.355` | **`0.430 → 0.528` (发散!)** | **`0.434 → 0.496` (发散!)** |
| **末 3 步 `kl_loss`** | `0.0126` | `0.0115` | `0.0117` | **`0.0316` (2.7x!)** | **`0.0223` (2.0x!)** |

此外还查明一个**训练-评测干扰物不一致**：
- 训练集 `ocrvqa_wellposed_v4_train764` 里，2 张目标书封旁边拼的 2 张无关图大量是**纯黑图 (`missing_black.jpg`)、噪点遮挡图、自然街景 (`sa1b`)**（部分题也拼书封）；且线上统计 `v4_delta_solo_mean = +0.1451`，而 `v4_delta_rem_mean = -0.0023`。
- 而盲测 `Haystack V4/V6/V8`（基于 `OCR-VQA_100_eval.json`）往里塞的 2/4/6 张干扰图 **100% 全是其他真实的清晰书籍封面**！

---

## 4. 请你重点审查并回答的具体问题

1. **【核心公式 Bug 审查】总锚点预算 $\sum w_i = V$ 导致的“净负优势偏置（`E[A_multi] = -0.16 ~ -0.19`）”**：
   - 在 2 张真书 + 2 张废图的题上，单看 1 张干净真书没有干扰，几乎必拿满分 `1.5`；而看 4 张混杂图的多图回答均分只有 `1.12`。当我们把权重设为 `[2, 2, 0, 0]` 时，相当于往 8 条多图池子里塞了 **4 个满分 `1.5` 锚点**，导致多图回答整体处于净负优势（7 对 1 错时，7 条正确轨迹只得 `+0.30`，1 条错误轨迹挨 `-3.17` 重罚，策略熵反向炸开）！
   - 同时，之前离线探针之所以没发现这个问题，是不是因为离线探针自己把“干净参考真值”也错误地定义成了 `w = [2, 2, 0, 0]`（4 倍权重）而非真实 2 图 MARS 的 `w = [1, 1, 0, 0]`（总重为有效视图数 $W_{\text{eff}} \le V$）？
   - **怎么修最干净、最有理论依据？** 比如：
     - (a) 让每个视图权重 $w_i \in [0, 1]$（废图归 `0` 剔除，有效图最多为 `1`，总锚点权重 $W_{\text{eff}} = \sum w_i \le V$ 自适应缩小，而不是把剩余有效图放大到 $V$）？如果 $w_i \in [0, 1]$，如何把 $\Delta^{\text{solo}}_i, \Delta^{\text{rem}}_i \in [-1, 1]$ 无超参或少超参地映射到 $[0, 1]$？
     - (b) 还是仍然会出现“哪怕 `[1, 1, 0, 0]`（塞入 2 个无干扰满分 `1.5`），只要单图无干扰比多图带干扰更容易，多图平均优势依然偏负”的问题？MARS 原论文设计单图锚点时，本意就是惩罚“合看不如单看”（逼模型忽略干扰赶上单图），为什么在我们的 `token-mean` GRPO 里净负优势会导致熵爆炸而不是学会忽略干扰？是否需要对多图组的最终 advantage 重新零均值化，或者限制负向惩罚幅度？

2. **【打分器与策略的不一致审查】子集打分器 vs CoT 生成策略的 Gap**：
   - 训练和推理都是 `<think>...</think><answer>...</answer>` CoT 生成，但子集打分器为了免生成提速，改成了 `"Answer directly with ONLY the final answer: <answer>"` 读首词概率，且用 `pixel_values = 0` 遮图。这里是否存在严重的分布/校准错位？有没有更严谨或更轻量的做法？

3. **【单图锚点构造审查】`[Gray, I_i, Gray, Gray]` vs 原版 MARS 的 `[I_i, I_i, I_i, I_i]`**：
   - 我们为了保持槽位一致，测 $R^{\text{mono}}_i$ 时用了 3 张灰图 + 1 张原图（同时 prompt 写着“给你四张图……”）；原版 MARS 用的是把同一张图复制 4 份。这会不会引入意外偏差？另外能不能把原版 MARS 自己跑出来的 `anchor_mode=mean`（原版代码分支）和我们的 `v4_mars_uniform` 做严格等价性核对？

4. **【数据与训练设置审查】为什么 24 步 `score/mean` 几乎没涨，以及训练-评测干扰物错位怎么干净解决？**：
   - 在不污染盲测且不引入“多张书封导致匿名问题指代不明（ill-posed）”的前提下，训练集该如何构造同域干扰图，才能和 Haystack 评测对齐？
   - 对比原版 MARS 配置（`use_kl_loss=False`, `n=12`, `total_epochs=2`）与我们当前配置（`use_kl_loss=True`, `n=8`, `24 steps`），哪些训练配置真正卡住了收敛上限？

5. **【其他我们没意识到的致命 Bug】**：
   - 请检查动态组过滤 `filter_groups`（只按多图 std 过滤，不看单图锚点）、`token-mean` 长度偏置、子集效用在开放题/判断题/选择题上的尺度差异等任何我们遗漏的漏洞。

请按 **P0（致命，必须立刻改）/ P1（重要，显著影响涨点）/ P2（次要完善）** 分级列出问题，并给出一套**逻辑完全自洽、尽量零花哨机制、最有可能在下一轮实训中稳定赢原版 MARS 3~5 分以上**的具体改进方案。
