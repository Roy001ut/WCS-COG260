> **2026-12-01：本计划已作废，仅作历史资料。** 从 proposal 重新设计，见 [HANDOFF-2026-12-01.md](HANDOFF-2026-12-01.md)。

> **设计讨论中（2026-12-01）：§2 未批准，暂不执行任何任务。** 待定：主检验（模拟显示需要校准）、样例模型归一化、教授反馈的落实。§2.4 中"T1、T2 ≈ 0 支持无额外信息"的说法尚无模拟依据。

# WCS 项目完成计划（Completion Plan）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从已提交的 proposal 走到全部交付：全量分析、两个检验、图表、可复现代码、个人 Q&A 材料、4–6 页 cogsci 报告。

**Architecture:** 先修求解器、内层 CV 和对照模型，再冻结设计，然后在没参与过试点的说话者上做一次确认性运行。所有图表只从保存下来的逐色片结果生成，报告里的数字只从 `outputs/report_numbers.json` 抄。

**Tech Stack:** Python 3.11（`.venv`）、numpy、scipy.special、pandas、matplotlib、nbformat/nbconvert、pypdf；测试用标准库 `unittest`。

**Spec:** `docs/project_spec_v2.md`。两者冲突时以本文件 §2 为准，冲突处都在 §1 说明了原因。取代 `docs/project_plan.md`。

## Global Constraints

- 只用 WCS；不与 CLICS 合并。
- Smart App Control（SAC）已由 Roy 于 2026-12-01 12:43 关闭，sklearn、statsmodels、pandas 均可用。若重新开启 SAC，未签名的 `.pyd` 可能再次被间歇性拦截；届时不绕过。冻结 `.venv`，不升级包。
- 全量运行最多 10 个进程，每个进程设 `OMP_NUM_THREADS=1`。20 个进程实测 `MemoryError`（总内存 31 GB，空闲约 12 GB）。
- 项目不是 git 仓库：每个任务结束把改动文件复制到 `backups/<日期>-taskN/`。要改用 git 先问用户。
- 报告：4–5 页，**最多 6 页**，必须用 `github.com/rlevy/cogsci-template`，否则零分。说明只豁免代码附录，所以参考文献按**计入 6 页**处理。
- 代码附录要在每个代码块上方标明作者，报告按章节用颜色标作者。**作者标注由 Roy 和 David 按实际情况填写，不由 Claude 代填。** Claude 写的部分按课程 AI 政策披露。
- 迟交每小时扣 1 分。Q&A 和报告的日期尚未告知：下文用 D0、D1… 表示。

## Review Focus

1. 盲区：某个词在一折里训练色片少于 3 张 → 该词测试色片对**所有**模型同样不计分，并计数。测试在 Task 2。
2. 词没有"其他说话者"的目标（约 2%）→ 目标回退到 0，D-lang 与 D-langcent 的回退集合必须一致。测试在 Task 3。
3. 单个说话者求解失败或出 NaN → 整次运行不中断，记录到失败表，并从**所有**模型里一起剔除。测试在 Task 4。
4. 运行中断 → 重跑时跳过已完成的语言，结果与一次跑完相同。测试在 Task 4。
5. 语言只有 1 位合格说话者 → bootstrap 和置换检验仍能运行，不产生 NaN。测试在 Task 5。

---

## 1. 现状核对（2026-12-01 实测）

### 1.1 已完成
| 项 | 状态 |
|---|---|
| 数据、纳入规则（2,243 人 / 107 语言） | 完成，两种独立实现一致 |
| 9 个模型、两种 CV、试点 214 人 | 完成，但有 §1.2 的问题 |
| Proposal（2 页 + 8 页附录） | 合并版 `proposal/COG260_proposal_Han_Jin.pdf`，与 Downloads 中的副本逐字节相同。**是否已交、有无反馈：待用户确认** |
| 环境 | pandas、matplotlib、nbconvert、pypdf、sklearn、statsmodels 可用（SAC 已关，2026-12-01 实测） |

### 1.2 必须改的问题

| # | 问题 | 证据 | 处理 |
|---|---|---|---|
| A | **主检验 D-lang − D-cent 不干净。** D-lang 用了其他说话者的信息，D-cent 只有本人训练色片。其他说话者的焦点在 H3 下也是从他们的类别里读出来的，所以 H3 同样预测它 > 0 | 逻辑上两边信息不等。加对照 D-langcent（其他说话者的**命名**质心）后，修好调参（§2.4）的试点：blocked D-lang − D-langcent = **−0.002** [−0.009, 0.005]，random −0.001 [−0.003, 0.001]。另外 proposal 报的 +0.010 修好调参后变成 **+0.002** [−0.005, 0.010]，不再显著 | 主检验改为 D-lang − D-langcent（§2.3）。proposal 里"可能支持 H1"的试点说法应撤回 |
| B | D-focus 同样缺对照：焦点在命名之后收集，可能概括了整个类别 | 修好调参后 blocked：D-focus − D-ownfull（本人**全部**色片的质心）= −0.003 [−0.011, 0.005] | 加对照 D-ownfull。它看得到测试色片，只作对照，不算竞争模型 |
| C | 求解器没收敛 | L-BFGS 在 λ ≤ 1 时约 17% 失败，残余梯度最大 2.5；λ ≥ 10（试点所用）时概率差 ≤ 0.01。牛顿法：所有 λ 下梯度 < 1e-6，6–9 步，约 2 ms，快 10–60 倍 | 换牛顿法（Task 1）。试点 D 系列数字基本可信，但全量必须用新求解器 |
| D | **内层调参太吵，且切法不匹配。** 只用一个约 1/5 的验证片；外层是 blocked 时内层仍随机切 | 网格加宽后 D-0 反而变差：random −0.957 → −0.966，blocked −1.093 → −1.113；λ = 0.1 被选中 31–33%，ε 落到新下限 1e-4 的占 61–67% | 内层改多折，切法与外层一致（Task 2） |
| E | "放宽网格就能解决目标模型差于 D-0"**诊断错了** | 只放宽网格（s 含 0、λ 0.1–10⁴）：D-cent − D-0 仍为 −0.015（random）、−0.030（blocked）。改内层 CV 后才缩到 +0.001 和 −0.004。原因是调参噪声，不是网格 | 撤回原说法；不把"与 D-0 的差"当假设证据 |
| F | R-cons 不是"天花板" | 试点 −1.305，比多数个人模型差 | 报告里只叫 reference |
| G | E-kde 弱于 Nosofsky 的 GCM：没有注意权重，而 D-0 可以给各维度不同权重 | 代码 | 加 E-gcm 和同等自由度的 G-cent-w（Task 3），作敏感性分析 |
| H | 原 spec 的随机截距模型 SE 偏小（原先记的「导入被拦」已不成立） | 110 种语言试跑：系数几乎相同，随机截距 SE 约为聚类稳健 SE 或随机斜率 SE 的 1/3（d_own：0.0035 / 0.0119 / 0.0130） | 主分析改为随机截距 + 随机斜率（Roy 2026-12-01 决定，**看过数据后定的**，报告须写明）；去均值 + 语言层 bootstrap 作核对（Task 8） |

### 1.3 已交 proposal 中的错误（报告里必须写对）
| 原文 | 正确 |
|---|---|
| "4.6% … excluded **because they were named with words that have no focus**" | 4.6% = **空白回答 2.5% + 没有焦点的词 2.1%** |
| 34.7% / 1.0% | 另有 0.1% 无命名记录；各自取整后加起来是 35.8% |
| "clean H1 vs H3 test" | 见 A |
| D 系列 "identical free parameters" | 权重数相同，但 D-0 只调 λ，其他还调 s，超参数不同 |
| "convention ceiling" | 见 F |
| H2 "especially … irregular or split" | 没有分析支持；Task 9 补分析，否则删除 |

**我之前给你的建议里有一条也错了：** 我说 p = .016 "Holm 校正后很可能不显著"。实际算出来，blocked 内 4 个比较的 Holm p = **.032（显著）**；两种 CV 共 8 个比较则为 .080。已提交的正文没有采用那句话。更重要的是 A：无论显著与否，这个比较都不能支持 H1。

### 1.4 参考文献
卷期页已核对：Nosofsky 1986、Rosch 1973（经二手来源）、Shepard 1987、Regier, Kay & Cook 2005、Abbott, Griffiths & Regier 2016。**尚未读原文**，引用具体结论前必须读。Abbott et al.（PMC5056040）用类别范围预测 WCS 焦点，是与 H3 最接近的前人工作，报告必须讨论。

---

## 2. 冻结的设计（开始 Task 6 之前双方确认，之后不改）

### 2.1 假设
- **主假设 H1：** 最佳样例携带类别范围之外的信息，因此能改进对命名的预测。
- **主要备择 H3：** 最佳样例由类别范围得出，没有额外信息。
- **次要备择 H2：** 类别是全部实例的集合；存全部实例的模型胜过任何单中心或线性边界模型。

### 2.2 样本
- **确认性（主）：** 去掉 214 位试点说话者和色片少于 100 张的人：**2,011 人 / 106 语言**。试点参与了设计，所以不能再当确认证据。
- **敏感性：** 全部 2,243 人；只留确认性样本中有 ≥ 5 位说话者的语言（去掉 9 种）。

### 2.3 比较与判决

主方案为 **blocked CV**（事先理由：原型的作用在外推时最该体现），random 为次要方案。两个方案各自对 4 个检验做 Holm。

| ID | 比较 | H1 | H2 | H3 |
|---|---|---|---|---|
| **T1 主** | D-lang − D-langcent | > 0 | 无预测 | ≤ 0 |
| T2 | D-focus − D-ownfull | > 0 | 无预测 | ≤ 0 |
| T3 | G-cent − E-kde | ≥ 0 | < 0 | ≥ 0 |
| T4 | D-0 − E-kde | ≥ 0 | < 0 | ≥ 0 |

- 描述性，照样报告：proposal 原定的 D-lang − D-cent、D-focus − D-cent，以及 D-langcent − D-cent。报告里用一段写明为什么换主检验。
- **判决：** T1 的 CI 全 > 0 且 Holm p < .05 → 支持 H1；T1 的 90% CI 全在 ±0.01 bits/chip 内 → 实际上无增益；T1 的 CI 全 < 0 → 反对 H1；两条同时成立（显著 > 0 但 90% CI 全在界内）→ 写"有统计上可检出但可忽略的增益"，不算支持 H1；其余 → 无定论。T1 和 T2 方向相反时以 T1 为准并报告分歧。**T3 和 T4 必须都 < 0** 才算支持 H2；一正一负写作"取决于比较对象"。
- ±0.01 bits/chip 约等于每人 315 张色片合计 3 bits。这是约定值，需双方确认。
- 试点已经看过 T1–T4（下表），预期 T1、T2 约为 0。**即使结果不支持 H1 也照实报告**，这完全能拿分：评分要的是"support or refute"。

### 2.4 调参规则（冻结）
| 参数 | 网格 |
|---|---|
| ε | 1e-3, 1e-2, 3e-2, 0.1, 0.2（不再降到 1e-4：每人约 315 张色片估不出） |
| λ | 0.1, 1, 10, 100, 1000, 10000 |
| s | 0, 1/80², 1/40², 1/20², 1/10² |
| σ | 4, 6, 8, 11, 15, 20, 28, 40 |
| h | 2, 3, 4, 6, 8, 11, 15, 20 |
| w_L（E-gcm / G-cent-w） | 0.25, 0.5, 1, 2, 4 |

内层：外层 random → 分层 5 折；外层 blocked → 剩下的每条色相带轮流做验证。训练色片少于 3 张的词在验证时不计分。

**依据（试点 214 人）：** 选择标准是所有模型的平均留出得分，但做选择时也看到了 T1–T4 的试点结果，所以确认性分析只用没参与试点的人。

| | 旧：单次验证片 + 宽网格 | 新：匹配内层 CV |
|---|---|---|
| D-0 random / blocked | −0.966 / −1.113 | **−0.949 / −1.089** |
| D-cent random / blocked | −0.981 / −1.143 | **−0.948 / −1.093** |
| D-lang random / blocked | −0.981 / −1.132 | **−0.946 / −1.090** |
| λ = 0.1 被选中（D-0） | 31–33% | 9% |

修好后的 T1–T4（试点，**探索性，不作证据**）：

| | blocked | random |
|---|---|---|
| T1 | −0.002 [−0.009, 0.005] | −0.001 [−0.003, 0.001] |
| T2 | −0.003 [−0.011, 0.005] | −0.001 [−0.004, 0.002] |
| T3 | −0.171 [−0.194, −0.148] | −0.197 [−0.217, −0.177] |
| T4 | +0.062 [0.036, 0.087] | +0.001 [−0.015, 0.015] |

所以预期：T1、T2 ≈ 0（支持"无额外信息"）；T3 强烈 < 0 但 T4 在 blocked 下 > 0，H2 得不到一致支持。ε 下限 1e-3 被选 27–40%，说明后不再改。代码与输出：`scripts/diagnostics_2026-12-01/`。

### 2.5 仍需你们拍板
| 决定 | 我的建议 |
|---|---|
| 主方案用 blocked | 同意；不同意须在 Task 6 之前改 |
| ±0.01 等价界 | 同意 |
| 最少 100 张色片 | 同意（去掉 21 人，报告两种） |
| 是否先告诉教授换了主检验 | **建议告诉**：一句话说明"发现原对照信息不对等，补了对照"。这体现的是严谨 |

---

## 3. 文件结构

| 文件 | 职责 |
|---|---|
| `scripts/wcs_models.py`（改） | 模型、求解器、内层 CV |
| `scripts/wcs_stats.py`（新） | bootstrap、置换、Holm、等价、clear win |
| `scripts/run_full.py`（新） | 全量运行，按语言断点续跑 |
| `scripts/gradedness.py`（新） | 第二检验 |
| `scripts/robustness.py`（新） | 敏感性分析 |
| `scripts/make_figures.py`（新） | 图 1–4、表 1、`report_numbers.json` |
| `scripts/make_final_notebook.py`（新） | 自包含的最终 notebook |
| `tests/test_*.py`（新） | `python -m unittest discover tests` |
| `outputs/full/L###.npz` | 每种语言一个：逐色片 bits 与预测概率 |
| `report/`、`qa/` | LaTeX 报告；Roy 和 David 各自的材料 |

所有命令在 `wcs_analysis\` 下用 `.venv\Scripts\python.exe` 运行。

---

## 4. 任务

### Task 1: 牛顿求解器
**Files:** Modify `scripts/wcs_models.py`（`fit_softmax`）；Create `tests/test_solver.py`
**Interfaces:** Produces `fit_softmax(X, y, K, T, lam, b_ridge=1e-4, tol=1e-6, maxit=100) -> (W (K,3), b (K,), info: dict)`，`info = {"grad": float, "nit": int, "ok": bool}`。更新 `d_model` 解包三个返回值。

- [ ] 测试（20 位说话者 × λ ∈ {0.1, 1, 10, 100, 1000, 10000}）：`info["ok"]` 且 `info["grad"] < 1e-6`；目标函数值 ≤ 旧 L-BFGS + 1e-6；`lam=1e8` 时 `np.allclose(W, T, atol=1e-3)`；T 含 NaN 行时 W 全有限
- [ ] 运行确认失败（当前只返回两个值）
- [ ] 实现：4K×4K 完整 Hessian + `np.linalg.solve` + Armijo 回溯，从 `T` 起步；惩罚沿用 `shrinkage_penalty` 的 NaN→0 规则。保留旧实现为 `_fit_softmax_lbfgs`，只供测试
- [ ] 运行通过；备份

### Task 2: 匹配的内层 CV 与计分计数
**Files:** Modify `scripts/wcs_models.py`（`_select`、`_fit_and_predict`、`evaluate_speaker`、网格常量）；Create `tests/test_cv.py`
**Interfaces:** 模型签名改为 `model(sp, Xtr, ytr, Xte, inner) -> (logp, meta)`，`inner` 为训练色片的内层折编号；`evaluate_speaker(...) -> (out, info, probs, n_dropped)`，`probs[m]` 形状 `(n, K)`，未计分行为 NaN。

- [ ] 测试：blocked 的 `inner` 等于外层剩余色相带编号；改动测试色片标签不改变除 D-ownfull 外任何模型所选超参数；一个词训练色片为 2 张时该词测试色片在所有模型都是 NaN 且 `n_dropped` 增加对应数量；K = 2 能跑通
- [ ] 运行确认失败 → 实现（§2.4 网格；内层得分对折求和后取最大；并列取列表中靠前者）→ 通过
- [ ] 备份

### Task 3: 对照与公平性模型
**Files:** Modify `scripts/wcs_models.py`（`Speaker`、`build_speakers`、`MODELS`）；Create `tests/test_controls.py`
**Interfaces:** `Speaker` 新增 `lang_cent (K,3)`、`own_full (K,3)`。新增模型键 `"D-langcent"`、`"D-ownfull"`、`"E-gcm"`、`"G-cent-w"`。

- [ ] `lang_cent`（并据此重算 `lang_focus`）定义：先求每位**其他**说话者该词全部色片的 CIELAB 质心，再平均，每人一票；与 `lang_focus` 同样的说话者集合规则：只用**同时**给过该词焦点和命名的人，两边的人完全相同
- [ ] 测试：`isnan(lang_cent) == isnan(lang_focus)` 逐词相等；改动本人命名不影响 `lang_cent`；`own_full` 等于手算质心；w_L = 1 时 E-gcm 等于 E-kde（`allclose`）
- [ ] 失败 → 实现 → 通过；备份

### Task 4: 可续跑的全量运行
**Files:** Create `scripts/run_full.py`、`tests/test_run_full.py`
**Interfaces:** CLI `run_full.py --workers 10 --langs all --out outputs/full`。每种语言写 `L{lnum:03d}.npz`：`bits_{scheme}_{model}`、`prob_{scheme}_{model}`、`spkr`、`cnum`、`y`、`words`、`theta`、`eps`、`n_dropped`；失败写 `outputs/full/failures.csv`（lnum, spkr, scheme, model, error）。函数 `load_full(out_dir) -> DataFrame[lnum, spkr, scheme, model, cnum, bits]`。

- [ ] 测试：2 种语言跑两次，第二次跳过且文件不变；注入一个抛异常的模型 → 运行完成，`failures.csv` 有一行，该说话者从所有模型中被剔除；先写 `.tmp` 再改名，残留 `.tmp` 会重算
- [ ] 一个语言一个作业；随机种子固定 0；λ 路径另存：对 D-focus、D-lang、D-cent、D-langcent 记录每个 λ（s 在内层选定）的留出 bits，供图 3
- [ ] 失败 → 实现 → 通过；备份

### Task 5: 统计模块
**Files:** Create `scripts/wcs_stats.py`、`tests/test_stats.py`
**Interfaces:** `lang_means(d)`、`cluster_boot(d, n=10000, seed=0, level=.95)`、`signflip_p(d, n=10000, seed=0)`、`holm(p)`、`equivalence(d, bound=.01)`（90% CI 是否落在界内）、`clear_wins(bits_a, bits_b) -> (share_a, share_b, share_tie)`（|Δ| > 2 倍配对 SE）。

- [ ] 测试：`holm([.1892,.0160,.0002,.0002])` = `[.1892,.0320,.0008,.0008]`；全零差 → p = 1；常数差 0.05 的 CI 包含 0.05；某语言只有 1 人不产生 NaN；模拟 H0 200 次，p < .05 的比例在 [.02, .09]；与旧 notebook 函数在试点数据上一致
- [ ] 失败 → 实现 → 通过；备份

### Task 6: 冻结并全量运行
- [ ] 双方确认 §2，写日期和姓名到 `docs/design_freeze.md`
- [ ] 试跑 5 种语言，用实测时间推算总时间（基准：9 个模型、214 人、10 进程 = 957 秒，全量约 2.8 小时；加 E-gcm、G-cent-w 和 λ 路径后按 3.5 小时准备）
- [ ] `run_full.py --workers 10` 后台运行
- [ ] QA：107 个 npz；失败 < 1%；同一说话者所有模型计分色片数相同；D 系列 `ok` 比例 100%；用 pilot 说话者对照旧 `pilot_results.csv`，G 和 E-kde 系列方向一致
- [ ] 把 λ、s、σ、h、ε 选中频率存成表：任一**端点**（不含 s = 0 和 ε 下限）被选超过 40% 时，在报告里说明，**不再改网格**

### Task 7: 主结果图表
**Files:** Create `scripts/make_figures.py`；输出 `report/figures/*.pdf`、`outputs/report_numbers.json`
- [ ] **图 1**：语言 61、说话者 5：真实命名、G-focus、D-focus、E-kde 预测，圈出焦点，四联图，预测用折外概率
- [ ] **图 2（主图）**：x = 语言层 Δ（bits/chip）及 95% CI，y = T1–T4 加 3 个描述性比较；blocked 与 random 并排；画 0 线与 ±0.01 灰带
- [ ] **图 3**：x = λ（对数），y = 比 D-0 的增益，四条线（focus、lang、cent、langcent）
- [ ] **表 1**：行 = 模型（含对照）；列 = 可调超参数个数、信息来源（本人训练 / 他人焦点 / 他人命名 / 看得到测试色片）、random 与 blocked 平均 bits（95% CI）、clear win 比例（对 D-0）、ε 中位数
- [ ] 每个数字写入 `report_numbers.json`，键形如 `T1_blocked_delta`；检查：图中数值与 JSON 一致

### Task 8: 第二检验（渐变性）
**Files:** Create `scripts/gradedness.py`、`tests/test_gradedness.py`
实测可行：35,683 个"语言×色片"点，语言内标准化回归系数：距本词焦点 **+0.26**，距边界 **−0.53**，VIF 1.05。（用"最近任一焦点"定义时焦点系数只有 0.12，因此两种都报。）
- [ ] 变量（每语言，众数命名图上）：`d_own` 到该词语言级焦点质心；`d_near` 到最近焦点质心（spec 原定义）；`d_boundary` 到最近异词色片；`H` 命名熵，plug-in 与 Miller–Madow 各一份
- [ ] **主分析（Roy 2026-12-01 决定）**：`H ~ d + d_boundary + (1 + d + d_boundary | language)`，statsmodels `mixedlm(..., re_formula="~d+d_boundary")`，`d` 分别取 `d_own` 和 `d_near`。变量用**全局**标准化：语言内标准化会让随机截距方差为 0。必须检查收敛并报告随机效应方差
- [ ] **核对**：语言内去均值 OLS（语言固定效应），标准误用按语言 bootstrap 10,000 次；与主分析并列报告，Methods 写明选择是看过数据后、因 SE 做的
- [ ] **H3 对照模型（Roy 2026-12-01 决定，未看系数前）**：`H ~ d_own + d_centroid + d_boundary + L + chroma + K + (1 + d_own + d_centroid + d_boundary | language)`，`d_centroid` 为到语言级命名质心的距离。H1 要求 `d_own` 在控制 `d_centroid` 后系数仍 > 0，与 T1 是同一逻辑。盲测已收敛（REML、ML）；语言内 corr(d_own, d_centroid) = 0.78，VIF 约 3，所以 `d_own` 不显著只能写「分不开」，不能写支持 H3
- [ ] 模型曲线：G-focus、G-lang 一组；G-cent、D-cent、E-kde 一组。由 `prob_*`（random）每人抽样 1,000 次，用**相同人数与估计量**算熵
- [ ] **图 4**：x = `d_own` 十等分箱，y = 熵，真实 + 模型，阴影为 bootstrap CI
- [ ] 测试：两词两色片的手算例子熵 = 1 bit；去均值后每语言均值为 0；众数并列时取字母序靠前者

### Task 9: 稳健性（按优先级，时间不够从后面砍）
输出 `outputs/robustness.csv`（行 = 检查，列 = T1–T4 的 Δ、CI）和附录表：
- [ ] 1. 全 2,243 人；语言 ≥ 5 人
- [ ] 2. 剔除"焦点不在本人同词色片"的词
- [ ] 3. 多色片焦点：取离本词训练质心最近的一片；另一版剔除多色片焦点的词
- [ ] 4. E-gcm 替换 E-kde、G-cent-w 替换 G-cent，重算 T3、T4
- [ ] 5. 形状：按类别在 CIELAB 的连通分量数（8 邻域色卡）分"连通 / 分裂"，比较 E-kde − G-cent（补 H2 的 "irregular or split"）
- [ ] 6. 覆盖率 0.9
- [ ] 7. "其他"类合并被排除词（不含空白）
- [ ] 不做：CAM16、层级贝叶斯、学习曲线，写进 future work

### Task 10: 可复现代码
**Files:** Create `scripts/make_final_notebook.py`；输出 `report/final_analysis.ipynb` 与 PDF
- [ ] 把 `wcs_load`、`wcs_models`、`wcs_stats`、`gradedness`、`make_figures` 的代码**内联**进 notebook，不 import `scripts/`；数据路径是唯一可改变量
- [ ] 默认读 `outputs/full` 生成所有图表；`RUN_FULL=False`，为 True 时全量重算。另附一个单语言即时重跑单元格，与保存结果 `allclose`
- [ ] 每个代码块首行 `# Written by: ____`，Roy/David 按实际填写
- [ ] 代码行 ≤ 88 字符，避免 PDF 截断；每个输出目视检查
- [ ] 从空白内核 Run All 成功；数值与 `report_numbers.json` 一致；PDF 用 Edge 打印（本机无 LaTeX，nbconvert 走 HTML）

### Task 11: 报告
- [ ] 从 `github.com/rlevy/cogsci-template` 取 `cogsci_full_paper_template.tex`、`cogsci.sty`、`apacite.sty`、`apacite.bst`、`CogSci_Template.bib`（12-01 已读仓库确认用 **apacite + BibTeX**；不要用 Overleaf 上改成 biblatex 的新版）。引用命令：括号用 `\cite{}`，句中用 `\citeA{}`；proposal 里的 `\citep/\citet` 要全部替换
- [ ] **取消注释 `\cogscifinalcopy`**，否则标题显示 "Anonymous CogSci submission"；把示例作者换成 David Han 和 Roy Jin。模板的终稿允许参考文献多占 1 页，但课程写 "no more than 6 pages"，按 6 页含参考文献执行
- [ ] 在 Overleaf 编译空模板成功后再写正文（本机无 LaTeX）
- [ ] 页数预算（双栏，共 5.5 页）：

| 节 | 分值 | 页 | 必写内容 |
|---|---|---|---|
| Abstract | 1 | 0.2 | 假设、方法、结果、结论各一句 |
| Introduction | 2 | 0.9 | 一个主假设 H1、备择 H3 与 H2；依据：Rosch、Regier et al.、Abbott et al.；为何要信息对等的对照 |
| Methods | 3 | 1.5 | 样本 §2.2、模型、CV、调参、T1–T4、统计；**与 proposal 的差异**单列一段（§1.2 A–E） |
| Results | 3 | 1.6 | 图 2、表 1 先；T1 → T2 → T3/T4 → 图 4 → 稳健性一句话；每句对应 JSON 键 |
| Discussion | 2 | 0.8 | 支持/反对；局限（§1.3 更正后的数字）；扩展；结论 1–2 段 |
| 分工 + References | 2 | 0.5 | 颜色标作者；≥ 5 条，全部读过原文 |

- [ ] 语言：T1 若为 0，写 "no detectable gain"，不写 "H1 is false"；试点数字不出现在 Results
- [ ] AI 使用披露，措辞按课程政策
- [ ] 检查：正文每个数字都能在 JSON 找到；≤ 6 页；所有引用在列表里

### Task 12: Q&A（每人各自完成）
- [ ] 每人 5–6 分钟、不超过 5 页：问题与假设 / 数据与设计 / 图 2 / 图 4 / 局限。顶部写 `YOUR NAME (partner: PARTNER NAME)` 与项目标题
- [ ] **Claude 只出提纲和模拟提问，措辞由本人写**（个人评分）
- [ ] 必须能不看稿回答：为何换主检验；D-langcent 控制了什么；收缩惩罚与 4 行代码；blocked 为何重要；为何语言为单位；D-ownfull 为何可以看测试色片；Holm 怎么算；E-kde 与 GCM 的区别；焦点 35.8% 的含义；什么结果会推翻 H1
- [ ] 每人模拟一次，计时

### Task 13: 提交前总检查
- [ ] 按评分 7 项逐条打勾；PDF 可打开；姓名正确；代码附录完整；作者标注完成
- [ ] 提前一天提交

---

## 5. 时间表（相对天数；确定日期后倒排）

| 天 | 任务 | 产出 | 负责（按 proposal 分工） |
|---|---|---|---|
| D0 | §2 确认；Task 1–2 | 测试通过 | Roy；David 审 |
| D1 | Task 3–4 | 续跑脚本 | Roy；David 审 |
| D2 | Task 5–6 | 全量结果 | David 统计；Roy 运行 |
| D3 | Task 7 | 图 1–3、表 1 | David |
| D4–5 | Task 8 | 图 4 | Roy |
| D5–6 | Task 9 前 4 项 | 稳健性表 | David |
| D6 | Task 12 初稿（Q&A 通常早于报告） | 各自 slides | 各自 |
| D7–9 | Task 10–11 | notebook、报告初稿 | 共同 |
| D10 | Task 13 | 提交 | 共同 |

**时间不够的砍法：** Task 9 的 5–7 → 图 3 → Task 8 的模型曲线。**不能砍：** Task 1–7、Task 10、Task 11。

## 6. 风险

| 风险 | 触发 | 应对 |
|---|---|---|
| pandas 再被拦 | ImportError | 在策略放行前，全量可在 Colab/学校机器跑；先跑完 Task 6 就不再依赖运行环境 |
| 内存 | `MemoryError` | 降到 6 进程；每个作业只载入一种语言 |
| T1 ≈ 0 | CI 跨 0 | 按 §2.3 报告；T2、图 4 是补充证据，不事后换主检验 |
| 换主检验被质疑 | Q&A | §1.2 A 的证据；原比较照样报告 |
| Overleaf 模板版本不一致 | 编译错误 | 只用 GitHub 仓库原文件 |
| 教授对 proposal 有反馈 | Quercus 评语 | 在 D0 之前并入 §2 |

## 7. 评分对照
| 报告评分 | 任务 |
|---|---|
| Abstract 1 · Intro 2 | 11 |
| Methods 3 + 代码作者 2 | 1–6、10、11 |
| Results 3 | 6–9、11 |
| Discussion 2 · 分工 1 · References 1 | 11 |
| Q&A 5 | 12 |
