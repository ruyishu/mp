# Role & Review Objective

请你同时以 **ICML 多模态强化学习（RLVR）领域 Area Chair（审稿视角）** 和 **一线核心算法作者（改进视角）** 的双重身份，对我们正在做的多视图/多图视觉推理 RL 后训练项目进行**深度挑刺、理论审查与方法升级**。

我们的目标是拿出一套**逻辑自洽、无漏水点、不与现有工作简单撞车、且在 3B 多模态模型上能稳定跑出显著涨点（冲击 ICML）** 的方案。请直接给出最硬核的数学诊断、撞车评估与可落地的改进方案（精确到公式、伪代码与训练细节）。

---

## 一、硬性边界条件（不可违背）

1. **推理阶段（Inference）必须 100% 保持原样**：
   - 测试时只能做**标准单次多图前向生成** $y \sim \pi_\theta(y \mid x, \mathcal{I})$（其中 $\mathcal{I} = \{I_1, \dots, I_V\}$）。
   - **严禁**任何测试期删图/筛图（Test-time View Pruning）、测试期逐张单图探针、或多轮 Agent 裁剪调用。所有创新必须 **100% 发生在 RL 训练阶段**。
2. **基座与训练框架**：
   - 模型：`Qwen2.5-VL-3B-Instruct`（经过轻量 CoT 冷启动 SFT checkpoint `cot_sft`，输出格式 `<think>...</think><answer>...</answer>`）。
   - 框架：基于 `verl` 的 **DAPO / GRPO**（FSDP 训练 + vLLM 采样，在 MARS 官方开源仓库上改造）。
   - 算力现实：快速迭代在单卡 `NVIDIA H20 (96GB)`（`train_batch_size=16`, `rollout.n=8`, `lr=1e-6`, `steps=16~32`，单轮耗时约 1.5~2 小时）；定型后可上 `8× H20` 跑原生高分辨率（如 `1280×1024` `LLVIP`）与多 Seed。

---

## 二、完整研究动机（Motivation）与基线痛点

### 1. 核心现实问题：多图视觉推理中的「缺失视图 + 干扰视图 + 跨图互补」共存
真实多源/多图场景（6 相机自动驾驶 `nuScenes`、RGB+红外检测 `LLVIP`、多视角空间推理 `SpatialQA`、多图文档对比 `OCR-VQA`、多图大海捞针 `Haystack`）天然是不完备且异质的：
- **缺失/退化视图（Missing / Degraded Views）**：如 `nuScenes` 6 个环视相机中通常有 4~5 个根本拍不到目标物体，或存在黑屏、过曝、模糊、遮挡。
- **干扰视图（Distractor Views）**：无关视图里包含高显著性干扰内容，劫持 VLM 跨图注意力（导致模型看的越多错的越多，在 `Haystack V=2→8` 上准确率暴跌 `24%~33%`）。
- **跨图关系/互补视图（Relational / Complementary Views）**：单张图信息不足，必须联合两张或多张有效视图才能推理出答案。

### 2. 标准 GRPO / DAPO 与基线 MARS 的结构性缺陷
标准 GRPO 对同一题采样 $G=8$ 条多图轨迹 $\{y_i\}_{i=1}^G$，奖励 $R_i = R_{\text{fmt}}(y_i) + R_{\text{acc}}(y_i)$（格式对 `0.5`，答案对 `1.0`，满分 `1.5`），组内归一化优势：
$$\hat{A}_i = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^G)}{\text{std}(\{R_j\}_{j=1}^G) + \varepsilon}$$
- **基线 MARS（`arXiv:2605.25437`, *Mono-Anchored Advantage Normalization*）**：对每张单图 $v \in \{1,\dots,V\}$ 跑 1 次贪心单图生成得到 $\{R^{\text{mono}}_1, \dots, R^{\text{mono}}_V\}$，与多图奖励等权拼在一起算均值与标准差：
  $$\mu_{\text{MARS}} = \frac{\sum_{i=1}^G R^{\text{multi}}_i + \sum_{v=1}^V R^{\text{mono}}_v}{G + V}, \quad \hat{A}_i = \frac{R^{\text{multi}}_i - \mu_{\text{MARS}}}{\sigma_{\text{all}} + \varepsilon}$$
- **MARS 的两大硬伤**：
  1. **等权盲锚点稀释**：所有缺失/黑屏/干扰视图在单图测试时都得 $R^{\text{mono}}_v = 0.5$，等权 $w_v=1$ 会把 $\mu_{\text{MARS}}$ 大幅拉低，让平庸甚至靠蒙的多图轨迹白拿正优势 $\hat{A}_i > 0$（实测 `Haystack V=8` 上 MARS 掉到 `41%`，比不加锚点的 Vanilla DAPO `53%` 还低 `12%`）。
  2. **纯标量基线瓶颈**：改 $\mu, \sigma$ 只缩放整条序列的一个标量乘子，**Actor Loss 里没有任何 token 级/分布级梯度迫使模型抑制废图干扰、聚焦有效视图**。

---

## 三、相关工作与撞车边界（审稿人必查）

1. **MARS** (`arXiv:2605.25437`)：多图 RL 中用等权单图奖励拼入 GRPO 标量基线。
2. **ASTERISM / CICA** (`arXiv:2611.32316`)：多图 RL 中逐张去掉图像（Leave-One-Out）做反事实采样，重加权标量 advantage 乘子（不改 Actor 分布级对比损失）。
3. **PAPO** (*Perception-Aware Policy Optimization*, ICLR) / **CFPO** (`arXiv:2606.23206`) / **VPPO** (`arXiv:2510.09285`) / **DVRP** (`arXiv:2601.06801`)：**单图** RLVR 中将原图全涂黑构造 $I_{\text{mask}}$，在 Actor Loss 中加入 $-\gamma D_{\text{KL}}(\pi_\theta(y|I) \,\|\, \pi_\theta(y|I_{\text{mask}}))$ + **Double Entropy**。

> **创新定位要求**：如果只是“把多张图全涂黑做 PAPO”（`PAPO-Multi`），或“逐张去图乘标量 advantage”，审稿人会直接判为 **PAPO + CICA 的平凡组合**。我们的切入点是将**不完备多视图聚类（IMVC）**引入 RLVR：**在线把多张未标注图像自动划分为有效视图簇 $\mathcal{V}^+$ 与废图/干扰簇 $\mathcal{V}^-$，在 Actor Loss 中把模型输出推离“仅暴露真实干扰/废图簇 $\mathcal{I}_{\text{waste}}$”的硬负例分布（而非仅推离全黑语言先验），并向去噪后的干净簇 $\mathcal{I}_{\text{clean}}$ 对齐**。

---

## 四、最新修复后的完整方法实现（`IMVC-BiCo v5`）

我们在排除了前期实现 Bug 后，当前已在代码中落地的 **v5 完整公式与训练逻辑**如下：

### Step 1：对齐视图占位符的在线单图探针（`dapo_ray_trainer.py`）
对每个训练题（含 $V$ 张图），采样 $G=8$ 条多图轨迹，同时对每个视图 $v \in \{1,\dots,V\}$ 独立采样 $m=2$ 条响应（`temperature=0.75, top_p=0.92, max_tokens=512`）：
- **场景/单实体任务**（如 `nuScenes`、`SpatialQA`、`LLVIP`）：将 `raw_prompt_ids` 中的 `<|vision_start|><|image_pad|><|vision_end|>` 裁剪为 **1 个**，真实传入单图 `[I_v]`（避免复制 $V$ 份图像造成的伪多图幻觉与 4~6 倍冗余视觉编码）。
- **配对判同属性任务**（如含 `same / not the same` 的双书对比题）：保留 2 个视觉占位符并传入 `[I_v, I_v]`，将其转化为单视图实体属性提取器。

### Step 2：防关系反转的 IMVC 可靠性评估与互补实体分簇（`evidential_anchor.py`）
1. **关系否定伪正例屏蔽（Relational Negation Guard）**：
   解析题面选项表，若单视图采样输出的答案对应跨视图否定/拒答项（如 `not the same`, `different`, `none of the above`, `cannot tell`——单张图在逻辑上不可能验证“两图不同”，凡输出此类选项必为盲猜/废图），强制令其单视图任务准确率 $a_{v,j} = 0$。否则 $a_{v,j} = \mathbb{I}(R_{v,j} \ge R_{\text{fmt}})\cdot\text{clip}(R_{v,j} - R_{\text{fmt}}, 0, 1)$。
2. **簇内语义紧致度 $\gamma_v$ 与底线校准置信度 $\tilde{c}_v$**：
   - $\gamma_v \in [0,1]$：$m$ 次采样提取答案的两两语义一致率（VQA 精确匹配 / Grounding 预测框 Hungarian mIoU）。
   - 根据题型自动推断随机猜测底线 $p_0$（Yes/No 为 `0.50`，选择题 `0.25`，开放问答 `0.05`，Grounding `0.02`），计算校准置信度 $\tilde{c}_v = \text{clip}\big(\frac{\bar{c}_v - p_0}{1 - p_0}, 0, 1\big)$。
   - 单视图可靠性：$\phi_v = \text{clip}\big(\bar{a}_v \cdot \gamma_v (0.15 + 0.85\tilde{c}_v),\, 0,\, 1\big)$，融合度 $\Phi_{\text{fused}} = 1 - \prod_{v=1}^V (1 - \phi_v)$。
3. **在线正/负视图簇划分 $(\mathcal{V}^+, \mathcal{V}^-)$ 与互补关系恢复**：
   - 常规题：$\mathcal{V}^+ = \{v \mid \phi_v \ge 0.20\}$，$\mathcal{V}^- = \{v \mid \phi_v \le 0.05\}$。
   - **跨图互补恢复（当 $\max_v \phi_v = 0$，例如标准答案恰为 `not the same` 时）**：统计各视图输出**具体非否定实体**的一致性与校准置信度得分 $e_v = f^{\text{ent}}_v \cdot \gamma_v (0.15 + 0.85\tilde{c}_v)$。若至少 2 个视图高置信提取出**互不相同的具体实体**（$e_v \ge 0.40$，如书 A 提取出作者 `Fodor's`、书 B 提取出 `HCPro`），而其余废图/黑屏图输出否定/混乱项（$e_v \le 0.12$），则自动恢复有效实体视图为 $\mathcal{V}^+$、盲视图为 $\mathcal{V}^-$，同时保持标量 $\Phi_{\text{fused}} = 0$（不在标量均值中注入错误的单图分）。

### Step 3：严格方差过滤与无偏 IMVC 标量优势基线
1. **对称动态组过滤（DAPO Dynamic Filtering）**：严格只保留多图采样存在正负区分度（$\text{std}(\{R^{\text{multi}}_i\}_{i=1}^G) > 10^{-6}$）的题目（剔除 `0/8` 全错死局题与 `8/8` 全对题），保证每个训练组必有正样本指路、避免全负梯度导致的概率质量挤散。
2. **无偏期望视图锚点**：使用每个视图真实的样本均值奖励 $r_v = \bar{s}_v = \frac{1}{m}\sum_{j=1}^m R_{v,j}$，总锚点预算 $W_{\text{tot}} = 0.5 \cdot G \cdot \Phi_{\text{fused}}$，$w_v = W_{\text{tot}} \frac{\phi_v}{\sum_u \phi_u}$：
   $$\mu_{\text{MVC}} = \frac{\sum_{i=1}^G R^{\text{multi}}_i + \sum_{v=1}^V w_v r_v}{G + W_{\text{tot}}}, \quad \hat{A}_i = \frac{R^{\text{multi}}_i - \mu_{\text{MVC}}}{\sigma_{\text{MVC}} + \varepsilon}$$

### Step 4：Actor 跨簇硬负例推远与干净簇对齐（`dp_actor.py`）
对 XML 结构 token（`<think>`, `</think>`, `<answer>`, `</answer>`）置掩码 $M^{\text{tok}}_{i,t}=0$ 保护格式；仅在多图**答对轨迹**（$R^{\text{multi}}_i \ge R_{\text{fmt}} + 0.5$）上激活对比损失：
1. **硬负例废图簇推远（Waste-Cluster Push-Away $\mathcal{L}_{\text{push}}$）**：
   - 若 $|\mathcal{V}^+|\ge 1$ 且 $|\mathcal{V}^-|\ge 1$：仅将 $\mathcal{V}^+$ 对应视觉 patch 置 `0.0`，**保留真实干扰/噪声视图 $\mathcal{V}^-$ 可见**构造硬负例输入 $\mathcal{I}_{\text{waste}}$；若无分簇则退化为全视图置零 $[0]^V$。
   - 损失函数（$\gamma_{\text{push}}=0.03,\; c_{\max}=1.2,\; \eta_{\text{ent}}=0.003$，两段解耦顺序反向显存仅 62GB）：
     $$\Delta_{i,t} = \log \pi_\theta(y_{i,t} \mid \mathcal{I}, y_{i,<t}) - \log \pi_\theta(y_{i,t} \mid \mathcal{I}_{\text{waste}}, y_{i,<t})$$
     $$\mathcal{L}_{\text{push}} = -\gamma_{\text{push}} \cdot \mathbb{E}_{M_{\text{push}}}\big[\text{clip}(\Delta_{i,t}, -1.0, c_{\max})\big] + \eta_{\text{ent}} \cdot \mathbb{E}_{M_{\text{push}}}\big[\mathcal{H}(\pi_\theta(\cdot|\mathcal{I})) + \mathcal{H}(\pi_\theta(\cdot|\mathcal{I}_{\text{waste}}))\big]$$
2. **干净簇一致性对齐（Clean-Cluster Pull-Alignment $\mathcal{L}_{\text{pull}}$，可选开关）**：
   - 仅在答对轨迹且 $0 < |\mathcal{V}\setminus\mathcal{V}^-| < V$ 时，将 $\mathcal{V}^-$ 置零构造 $\mathcal{I}_{\text{clean}}$，以 `stop-grad` 最小化截断 `low_var_kl`（$\gamma_{\text{pull}}=0.01$）：
     $$\mathcal{L}_{\text{pull}} = \gamma_{\text{pull}} \cdot \mathbb{E}_{M_{\text{pull}}}\Big[\text{clip}\!\Big(\text{KL}_{\text{low\_var}}\big(\pi_\theta(\cdot|\mathcal{I}) \,\|\, \text{sg}[\pi_\theta(\cdot|\mathcal{I}_{\text{clean}})]\big),\, 0,\, 5.0\Big)\Big]$$

---

## 五、前期实验参考数据（v5 修复前基线摸底）

1. **天然 6 相机 `nuScenes`（干净集 / 50% 相机物理退化［噪声/模糊/黑屏］均值）**：
   - `Vanilla_DAPO`: `79.0% / 68.67%` | `MARS_Mean`: `80.0% / 67.33%` | `MVC_v3 (仅标量)`: **`82.0%`** / `68.33%` | `旧版 IMVC_BiCo`: `81.0% / 68.67%`
2. **含噪四视图 `ocrvqa_noisy_v4`（32 steps, `Seed=42`）**：
   - `Vanilla_DAPO`: `V2=74%, V4=62%, V6=50%, V8=50%` (Haystack 均值 `54.00%`) | 千级通用 OOD 均值 `50.27%`
   - `MARS_Mean`: `V2=76%, V4=57%, V6=45%, V8=49%` (Haystack 均值 `50.33%`) | 千级通用 OOD 均值 **`51.53%`**
   - `PAPO-Multi (全涂黑)`: **`V2=78%, V4=69%`**, `V6=52%, V8=53%` (Haystack 均值 **`58.00%`**) | 千级通用 OOD 均值 `49.29%`
   - *(注：旧版 `IMVC-BiCo` 因混入 `0/8` 全错组 + `not the same` 正负簇反转 + 负样本硬拉 3 个 Bug 导致 `V4=57%, V8=59%`；目前上述 3 个 Bug 已在 v5 代码中全部修复并通过单测，同时新建了消除指代歧义的跨模态场景干扰集 `ocrvqa_wellposed_v4`。)*

---

## 六、请你重点审查并给出修改升级方案（5 个核心问题）

请你站在 **ICML 审稿人与资深算法作者**角度，对上述 **v5 方案**做最严苛的把关与重构建议：

1. **ICML 新颖性与理论漏洞挑刺**：
   - 当前 **v5 方案**在 ICML 审稿人眼里还有哪些明显软肋？（例如：`Step 2` 的关系否定屏蔽 + 互补实体恢复是否会被审稿人批评为针对选择题/特定题型的启发式规则 `heuristic hack`？如何将其提炼成**任务无关、无需解析选项文本的第一性原理机制**？）
2. **核心机制升级：如何用「零额外生成开销」且「天然兼容任意跨图互补题」的方式替代单图采样探针？**
   - 单图采样探针需要额外生成 $V\times m$ 次（算力开销接近翻倍），且在开放式跨图几何/时序/比较推理（如 `SpatialQA` 深度前后关系、多帧变化）上单图本身无法独立作答。
   - 如果改为**直接在多图已生成的正样本轨迹 $y^+$（或直接对 `<answer>` 段）做 Leave-One-View-Out / Shapley / 视觉注意力归因前向计算**来划分 $(\mathcal{V}^+, \mathcal{V}^-)$，会不会遇到“`<think>` 里已经把干扰图也顺手描述了一遍导致对数概率照样下降”的归因污染？你有什么**数学上干净、完全不依赖题型启发式、且开销极低**的分簇或反事实信用分配机制？
3. **Actor 对比目标（$\mathcal{L}_{\text{push}} / \mathcal{L}_{\text{pull}}$）与视觉屏蔽方式优化**：
   - 在 $\mathcal{L}_{\text{push}}$ 中，对负分支 $\log \pi_\theta(y^+ \mid \mathcal{I}_{\text{waste}})$ **保留反向梯度**（主动压低看废图说出正确答案的概率）与 **加 `stop_grad`** 哪个更不容易伤及通用 OOD 能力（注意 `PAPO-Multi` 的通用 OOD 从 `50.27%` 掉到了 `49.29%`）？
   - 把归一化后的 `pixel_values` 置 `0.0`（等价常数灰图）vs 在 LLM self-attention mask 里直接把对应视图的 `<|image_pad|>` 视觉 token 屏蔽掉，哪种在理论上和 `Qwen2.5-VL` 架构上更合理？
   - $\mathcal{L}_{\text{pull}}$（$\gamma_{\text{pull}}=0.01$）还有保留价值吗，还是只做「硬负例废图簇推远」更干净？
4. **最具说服力的 ICML 实验设计与 Benchmark 组合**：
   - 在 `nuScenes`（6 相机自动驾驶）、`LLVIP`（RGB+红外检测）、`SpatialQA`、`OCR-VQA` 以及公开多图评测集（`MUIRBench / BLINK / Mantis / MMStar`）上，怎样组织主表（Main Table）和消融实验（跟 `Vanilla`、`MARS`、`ASTERISM`、`PAPO-Multi 全涂黑`、`随机涂黑` 对比），才能让审稿人一眼信服？
5. **代码级最小改动建议**：
   - 请直接给出你修改后的**最终目标函数完整公式** + **核心步骤伪代码**，以及最优先跑的 **2~3 组生死线验证实验配置**。
