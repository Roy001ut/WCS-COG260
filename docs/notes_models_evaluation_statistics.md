# 笔记：G 族模型、评价与统计流程

2026-12-01，Roy 与 Claude 的问答整理。描述的是**现有代码和 proposal 的做法**（`scripts/wcs_models.py`、`scripts/run_pilot.py`）；设计在重新讨论中，若有改动以批准的设计为准。

用途：final report 的 Methods 要让读者**读一遍就懂**。每一节先给直觉和例子，最后一节给可以改写进报告的英文草稿。

---

## 0. 基本对象

- **每个说话者单独建模。** 我们模拟的是一个人的脑子，参数（中心、σ、边界）是这个人自己的。
- **一条数据 = 一张色片 + 这个人叫它什么。** 一个人约 300 条。
- **色片位置：** CIELAB 空间里的一个点 x（代码中减去 (50, 0, 0) 居中）。两点的直线距离约等于看起来差多少。
- **模型的输出：** 对每个词 w 给概率 p(w|x)，所有词加起来为 1。

## 1. G 族：每个词一个中心（H1 的形式）

**公式（高斯类别模型，不是 GMM）：**

```
p(w|x) = π_w · exp(−‖x − μ_w‖² / 2σ²)  /  Σ_v π_v · exp(−‖x − μ_v‖² / 2σ²)
```

- μ_w：词 w 的中心。**不是拟合出来的，也没有初始值或迭代**；按下表直接给定或直接算出。
- σ：概率随距离下降的快慢。每人一个，所有词、所有方向共用。在训练数据内部从 {4, 6, 8, 11, 15, 20, 28, 40} 中选。
- π_w = (n_w + 0.5)/(n + 0.5K)：训练色片里用得多的词有加成。
- 失误率：p = (1−ε)·p_model + ε/K，ε 也在训练数据内部选。

**为什么是高斯：** H1 说使用一个词的概率随离最佳样例的距离平滑下降。高斯是最简单的形式，参数最少；等方差的高斯正好等于线性边界模型（D 族的基础）；E-kde 用同样的高斯相似度，所以 G 与 E 只差"一个中心还是很多实例"。局限：Shepard (1987) 的泛化定律是指数衰减，报告里要说明为什么选高斯。

**三个模型只差 μ_w 从哪里来：**

| 模型 | μ_w | 信息来源 | 每折是否重算 |
|---|---|---|---|
| G-focus | 本人指出的最佳样例（多张取平均） | 本人**说的** | 否 |
| G-lang | 同语言其他人的最佳样例：先每人取平均（一人一票），再对人平均，排除本人 | **别人说的** | 否 |
| G-cent | 本人训练色片中叫 w 的那些色片的平均（重心） | 本人**做的**（命名） | 是 |

**一维玩具例子**（色相 0 = 正红，100 = 正黄）。小明叫"红"的训练色片是 5, 10, 15, 30，叫"黄"的是 70, 85, 90, 95；他说最好的红是 0、黄是 100；其他三人的最好的红是 5、(2,8)→5、11，最好的黄是 95、90（第三人没给）。

| | 红的中心 | 黄的中心 |
|---|---|---|
| G-focus | 0 | 100 |
| G-lang | (5+5+11)/3 = 7 | (95+90)/2 = 92.5 |
| G-cent | (5+10+15+30)/4 = 15 | (70+85+90+95)/4 = 85 |

测试色片 40：G-cent 下离红 25、离黄 45，判为红。

**为什么要 G-lang：** 最佳样例是在命名之后才指的，本人的最佳样例可能只是回看自己命名的"回声"。别人的最佳样例不可能回声本人的答案。代价是它带入了别人的信息，别人的用法也可能和本人不同。

**要注意：** G-cent 用到了命名信息，G-focus 没有，所以试点中 G-cent 胜出（−1.15 对 −1.51 bits/chip）不能直接当作 H1 被否定。没有任何其他人给出最佳样例的词，G-lang 中没有中心，概率只来自失误率。

## 1b. E-kde：样例模型（H2）

**想法：** 不存中心。每个词记住所有叫过它的色片（实例）。新色片和每个词的**所有**实例比相似度，加起来，哪个词总相似度大就更可能用哪个词。

**公式：**

```
相似度   k(x, y) = exp(−‖x − y‖² / 2h²)
证据     S_w(x)  = Σ_{y ∈ 训练中叫 w 的色片} k(x, y)
概率     p(w|x)  = S_w(x) / Σ_v S_v(x)        （再加失误率 ε）
```

- h：相似度随距离下降的快慢，"多像才算像"。在训练数据内部从 {2, 3, 4, 6, 8, 11, 15, 20} 中选。
- 实例只有当前折的**训练**色片。每张色片每人只命名一次，所以测试色片不会出现在自己的实例里。
- 没有训练色片的词：S_w = 0，只剩失误率。
- 实现：`kde_logp`（`scripts/wcs_models.py`），用 log-sum-exp 防止数值下溢。

**一维例子**（h = 10；红的训练色片 5, 10, 15, 30；黄的 70, 85, 90, 95）。测试色片 40：

| 词 | 各实例距离 | 各相似度 | S_w |
|---|---|---|---|
| 红 | 35, 30, 25, 10 | .002, .011, .044, .607 | .664 |
| 黄 | 30, 45, 50, 55 | .011, .000, .000, .000 | .011 |

p(红) = .664/.675 = .98。几乎全部来自最近的实例 30：h 小时，**近处的少数实例说了算**。

**和 G-cent 的区别：** G-cent 只用实例的平均，E-kde 用实例的整个分布。设想一个词的实例在 5, 10 和 90, 95 两处（分裂的类别，比如一个词同时覆盖两块颜色）：G-cent 的中心在 50，那里没有一个实例；E-kde 在 5–10 和 90–95 附近都给高概率，在 50 附近不给。所以 H2 预测：类别越不规则，E-kde 越胜过中心模型。h 很大时，E-kde 会变得和中心模型很像。

**归一化（教授问的问题）：** 两种写法：

```
求和（现在的代码）：   S_w(x) = Σ k(x, y)                  = n_w × 平均相似度
除以类别大小：         S_w(x) = (1/n_w) Σ k(x, y)          = 平均相似度
```

求和 = 平均相似度 × n_w，等于自带一个**正比于类别大小的先验**（和 G 族的 π_w 作用相同）；除以 n_w 等于所有词先验相等。当两个词实例一样多时两者相同；不一样多时，求和会偏向大类别。
例：测试色片 50，红、黄各 4 个实例时两词总相似度相同（各 .138），p = .5。若黄有 8 个实例（每处多一个几乎相同的），求和下黄的证据翻倍，p(黄) ≈ .67；除以 n_w 则仍是 .5。
试点（探索性，214 人）：除以 n_w 的版本比求和差约 0.10–0.13 bits/chip（random −0.134，blocked −0.098），而且两种写法下 E-kde 都胜过 G-cent。也就是说人确实倾向于用常用词，求和更符合数据。最终报告要写出两种公式，并说明选了哪一种、为什么（这个选择尚待 Roy 在设计中确认）。

**和经典样例模型（Nosofsky 的 GCM）的关系：** GCM 也是"对实例的相似度求和再归一化"。区别：GCM 常用指数相似度 exp(−c·d)、每个维度有注意力权重、每个词有反应偏好。我们的版本用高斯相似度、各维度等权，偏好只来自求和带来的类别大小先验。从统计上看，它就是 Ashby & Alfonso-Reese (1995) 说的**非参数**密度估计（核密度估计，KDE），而 G 族是**参数**（一个高斯）估计。

**试点结果（bits/chip，修正内层调参后）：**

| | E-kde | G-cent | D-0 |
|---|---|---|---|
| random | −0.950 | −1.147 | −0.949 |
| blocked | −1.151 | −1.321 | −1.089 |

E-kde 明显胜过一个中心的原型（约 0.2 bits/chip，2^0.2 ≈ 1.15 倍概率），符合 H2 的预测；但在 blocked 下输给线性边界 D-0。一个可能的解释（尚未检验）：h ≤ 20 时，离所有实例都很远的色片几乎得不到证据，所以**样例模型擅长插空，不擅长外推**。

## 2. 交叉验证：训练和测试怎么分

- **训练/测试是按数据（色片）分的。** "折"（fold）不是另一种单位，**一折就是一次训练/测试切分**。
- **k 折：** 把色片分成 k 份，做 k 次，每次拿一份当测试、其余当训练。做完后**每张色片恰好当过一次测试**，而且当测试时它没参与那一次的训练。
- **为什么不只切一次：** 每人只有约 300 张色片，只切一次的话，打分只靠约 60 张，运气成分大；k 折让全部色片都参与打分。
- **为什么不按人切：** 问题是"这个人的类别长什么样"，参数不能从 A 搬到 B。人这一层用在后面的统计上。
- **"每折重算"：** G-cent 的中心是训练色片的平均，每一折训练色片不同，中心就要重算，保证算中心时看不到测试答案。G-focus、G-lang 的中心来自最佳样例任务，与命名的测试色片无关，所以不变。超参数（σ、ε 等）也只在每折的训练色片内部再切一次来选。
- **两种切法：**
  - random 5 折：随机分，考的是在见过的颜色之间"插空"。
  - blocked 10 折：按色相整块拿走（4 列一块，灰色片按亮度行），考的是向完全没见过的颜色区域"外推"，更难。
- **计分规则：** 某一折中某个词的训练色片少于 3 张时，这个词的测试色片对所有模型都不计分。

## 3. 一个人的分数

- 每张色片得到**一次**预测，来自没见过它的那一折的模型。
- 取 log₂ p(这个人实际用的词)。0 = 完全不惊讶；−1 = 相当于抛硬币；越负越惊讶。
- **对这个人的所有色片取平均**（按色片平均，不是先按折平均；blocked 各块大小不同，这样每张色片权重相同），得到这个人在这个模型下的分数，单位 bits/chip。
- **含义：** 所有 log 加起来，等于模型给"这个人全部回答同时出现"的概率取 log（对数似然）；除以色片数是平均每张。平均 −1 bit 相当于平均（几何平均）给正确词 50% 的概率。
- **为什么不用正确率：** 给正确词 51% 和 99% 都算"猜对"，但后者明显更好。三个假设预测的是概率怎么随颜色变化，log 概率能区分这种差别，并重罚"很有把握却错了"。
- **五个模型的关系：** 它们是同一个"配方"（模型形式 + 调参方法）用在 75% 重叠的训练数据上，几乎相同，用完即丢。分数评价的是**配方**：用这个人约 80% 的命名数据建模，预测他一张新色片能有多好。所以比较 G-cent 和 G-focus，比的是两种关于"脑子里存什么"的假设，不是某一个拟合结果。

## 4. 差值 Δ

- **Δ = 模型 A 的分数 − 模型 B 的分数**，在同一个人、同一批色片上计算（逐张相减再平均，等价于平均分相减）。
- Δ > 0：A 更好；Δ < 0：B 更好；Δ ≈ 0：分不出来。
- **换成概率：** 2^Δ = A 给正确词的概率是 B 的几倍（几何平均）。例：G-cent − G-focus ≈ +0.36，2^0.36 ≈ 1.28，多 28%；试点主检验 D-lang − D-cent ≈ +0.002，只多约 0.14%。
- **为什么用差：** 有的人回答一致、容易预测，有的人很乱。这种个人难度对两个模型一样，相减就抵消了，剩下的才是模型之间的差别。
- proposal 的所有预测都写成 Δ 的符号（如 H1 预测 D-lang − D-cent > 0）。
- **Δ ≈ 0 不等于两个模型一样或 H3 对**，也可能只是检验不够灵敏。需要事先知道"若 H1 为真，Δ 大约多大"。

## 5. 从每个人到结论

```
每张色片 log₂p → 每人 Δ → 每种语言 Δ → 总 Δ
                                        ├─ 两阶段 bootstrap → 95% 置信区间（多大、多稳）
                                        ├─ 符号翻转检验 → p 值（是否偶然）
                                        └─ Holm 校正（多个比较一起看）
                     另报：明显赢的说话者比例（是否普遍）
```

**第 1 层，人 → 语言：** 语言内所有说话者的 Δ 取平均。同一语言的人共用一套词，答案相似，不是独立证据；先在语言内平均，每种语言只算一票，说话者多的语言不会主导结论。

**第 2 层，语言 → 总体：** 107 种语言的 Δ 取平均，就是报告中的效应大小。

**置信区间（两阶段 bootstrap，10,000 次）：** 每次"假装重新做一次调查"：(1) 有放回地抽同样多的语言；(2) 在每个抽到的语言里有放回地抽同样多的说话者，重算语言 Δ；(3) 算总 Δ。10,000 个总 Δ 去掉两端各 2.5%，得到 95% 区间。两层都重抽，因为不确定性来自"抽到哪些语言"和"每种语言里抽到哪些人"。区间不含 0，才说效应不是偶然。

**p 值（符号翻转检验）：** 若 A、B 一样好，每种语言 Δ 的正负只是运气。随机翻转各语言 Δ 的正负号、重算平均，重复很多次，得到"没有效应时平均值的分布"，看真实值有多极端。它不假设正态分布，并直接以语言为单位。

**Holm 校正：** 有好几个比较（主检验、回声检验、H2 的比较），做得越多越容易碰巧显著。Holm 把 p 值从小到大排，依次用更严的门槛，使"至少错报一个"的概率不超过 5%。

**普遍性：** 报告多少说话者中 A 明显赢（该人的 |Δ| 超过其配对标准误的 2 倍）。平均 Δ 可能由少数人拉动，这个比例区分"大家都有一点"和"少数人很强"。

**原则：** 每一层都按**真正独立的证据单位**计数。色片在一个人内部不独立，人在一种语言内部不独立，所以推断单位是语言。区间（效应多大）比 p 值（是不是 0）更重要，proposal 也写了先报效应大小。

---

## 6. 报告用英文草稿（Methods，待按批准的设计修改）

> **Prototype models.** For each speaker we model the probability of using word *w* for a chip at CIELAB position *x* as
> p(w|x) ∝ π_w exp(−‖x − μ_w‖² / 2σ²),
> where π_w is the word's relative frequency among the training chips (with add-0.5 smoothing) and σ is a single spread shared by all of the speaker's words. The three prototype models differ only in where the centre μ_w comes from: the speaker's own best example (G-focus), the mean best example of the other speakers of the language, each speaker counted once (G-lang), or the mean of the training chips the speaker named *w* (G-cent). The centres are not fitted; only σ and the lapse rate ε are chosen, on the training chips. All models include a lapse, p = (1 − ε) p_model + ε/K.
>
> **Cross-validation.** Each speaker's chips are split into *k* folds; each fold serves once as the test set while the model is built from the remaining chips, so every chip is predicted exactly once by a model that never saw it. Quantities that depend on naming (G-cent's centres, hyperparameters) are recomputed within each training set; best examples come from a separate task and are fixed. We use random 5-fold splits (interpolation) and blocked 10-fold splits that hold out strips of four hue columns (extrapolation to unseen regions). A test chip is scored only if its word has at least three training chips in that fold.
>
> **Score.** A model's score for a speaker is the mean, over all scored chips, of log₂ p(observed word | chip): the held-out log-likelihood in bits per chip. A score of −1 means the model gave the observed word a probability of 1/2 on average (geometric mean). Unlike accuracy, this rewards a model for assigning high probability to the word the speaker actually used and penalises confident errors. Because each chip is predicted once, the score estimates how well a modelling approach, trained on about 80% of a speaker's naming, predicts new chips; the fold-specific fits themselves are not of interest.
>
> **Comparison and inference.** For two models A and B we compute Δ = score(A) − score(B) for each speaker, on the same chips; Δ > 0 means A predicts better, and 2^Δ is the ratio of the probabilities they assign to the observed words. Differencing removes how predictable a speaker is in general. Speakers of the same language share a vocabulary and are not independent, so Δ is averaged within each language and then across languages, giving each language equal weight. We report this mean with a 95% confidence interval from a two-stage cluster bootstrap (10,000 draws; resample languages, then speakers within each sampled language), a *p*-value from a sign-flip permutation test on the language means, Holm-corrected across comparisons, and the share of speakers for whom |Δ| exceeds twice its paired standard error.

---

## 7. 已知需要在报告中说明或修正的地方
- 高斯 vs 指数衰减的选择理由。
- G-cent 与 G-focus/G-lang 信息来源不对等。
- blocked 外层切分下，现有代码的内层调参仍是随机切分。
- 一个 Δ ≈ 0 的结果不能直接解读为支持 H3。
