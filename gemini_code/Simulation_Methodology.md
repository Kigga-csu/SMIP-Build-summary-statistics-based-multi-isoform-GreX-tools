# SMIP 模拟实验方法学说明文档

本文档旨在详细说明 SMIP (Summary-Level Multivariate Isoform Prediction) 框架的模拟实验设计。该模拟实验的终极科学目标是**在数学和经验层面确凿地证明：基于纯汇总级数据 (Summary-Level) 构建的 SMIP 模型，能够完美还原乃至超越基于个体级数据 (Individual-Level) 的 isoTWAS 模型**。

---

## 一、 整体架构 (Overall Architecture)

本次模拟实验采用**“个体级生成 -> 强制降维压缩 -> 汇总级推断 -> 效果验证”**的严密数学流向。

1. **个体数据生成 (Individual-level Generation):**
   基于人类真实连锁不平衡 (LD) 结构的特性，生成包含 $N$ 个样本、$P$ 个 SNP 的多变量正态基因型矩阵 $X$。根据设定的遗传结构（因果比例、共享比例等）生成权重矩阵 $B_{true}$，并结合环境噪音生成表达量 $Y$。
2. **充分统计量提取 (Sufficient Statistics Extraction):**
   这是模拟实验最核心的“破坏性转化”。我们严格禁止 SMIP 接触 $X$ 和 $Y$，而是将数据无损压缩为三个统计量：
   *   $R$：标准化后的样本 LD 矩阵 ($X^T X / (n-1)$)
   *   $C$：等效于 GWAS Z-score / $\sqrt{n}$ 的边际相关性向量 ($X^T Y / (n-1)$)
   *   $S$：表型自身的协方差矩阵 ($Y^T Y / (n-1)$)
3. **模型盲测 (Model Inference):**
   四款核心模型 (Univariate EN, SMIPSparseGroup, SMIPMRCE, SMIPSuSiEInf) 仅以 $(R, C, S)$ 为输入进行全自动超参数网格搜索与权重推断，输出预测权重 $\hat{B}$。
4. **效果验证 (Evaluation):**
   在独立的 $X_{test}$ 样本上比较 $\hat{B}$ 的预测精度，并计算 $B_{true}$ 恢复的 F1-score。

---

## 二、 与 isoTWAS 模拟实验室的异同 (Comparison with isoTWAS)

为了确保公平性与基准对齐，我们的数据生成逻辑深度“逆向工程”了 isoTWAS 官方脚本 (`SimulatePredictions_New.R`)。

### 1. 相同点 (The Same)
*   **遗传因子分配 (Genetic Architecture):**
    *   总因果位点数受控于因果比例 $p_c$。
    *   多效性 (Pleiotropy) 效应严格分为“异构体共享效应” (受控于 $p_s$) 和“异构体特异效应”。
    *   效应大小均服从相同的先验分布 $N(0, h_g^2 / N_{causal})$。
*   **环境噪音结构 (Non-Genetic Noise):**
    *   保留了极其复杂的异构体间相关性 (Isoform Co-expression) 矩阵 $V$。
    *   环境噪音分为两部分：协方差噪音 $U \sim MN(0, V)$ (占据 $\sigma_h$ 方差) 与 完全独立噪音 $E$ (占据剩余的 $1 - h_g^2 - \sigma_h$ 方差)。

### 2. 不同点 (The Differences & Upgrades)
*   **输入模态的极度受限 (Strict Input Deprivation):**
    isoTWAS 的模拟实验直接将 $X$ 和 $Y$ 灌入 glmnet 和 mvsusieR。而我们的模拟强制**斩断**了个体级通路，所有模型必须证明它们能在纯 Summary 模态下存活。
*   **针对性的极限压力测试 (Targeted Stress Testing):**
    isoTWAS 的模拟只是为了跑出一个平均 $R^2$ 来说明模型“能用”；而 SMIP 的模拟具有强烈的**“模型证明目的”**。我们将参数推向极端，故意制造常规模型无法处理的生物学困境，来证明各个多变量网络独一无二的结构优势（见后文场景针对）。
*   **无限小背景的引入 (Infinitesimal Background):**
    我们在评估模型中首次引入了官方 isoTWAS 所没有的 `SuSiE-Inf` 模型，用于挑战极度多基因 (Polygenic) 的复杂性状。

---

## 三、 核心参数设计 (Parameter Design)

*   **$N_{train}, N_{test}$ (样本量):** 设为 500 (与真实的 Mayo / ROSMAP 转录组队列样本量对齐)。
*   **$P$ (SNP数量):** 设为 500。
*   **$h_g^2$ (顺式遗传力):** 设为 0.1 或 0.25 (代表表达量的局部遗传性水平)。
*   **$p_c$ (因果变异比例):** 决定基因结构是极度稀疏 ($p_c=0.001$，1~2个致病位点) 还是多基因稠密 ($p_c=0.1$，约 50 个致病位点)。
*   **$p_s$ (共享比例):** 控制 eQTL 是广泛影响所有异构体 ($p_s=1.0$) 还是独立调控特异剪接体 ($p_s=0.0$)。
*   **$\sigma_h$ (共表达混杂方差):** 控制非遗传因素导致的异构体表达共变性，这是衡量模型抗环境噪音干扰能力的核心指标。

---

## 四、 极限压力测试场景针对 (Targeted Stress Test Scenarios)

这四个场景并非随意组合，而是犹如“靶向药”一般，精准打击单变量基线的死穴，以彰显各组 SMIP 多变量架构的不可替代性：

### 场景 1: 极端多效性网络 (High Pleiotropy)
*   **参数配置:** $p_s = 1.0$ (100% 共享), $p_c = 0.01$, $\sigma_h = 0.1$
*   **生物学假设:** 该基因的转录受强效的 Promoter (启动子) 或 Enhancer (增强子) 突变驱动，因果 SNP 会同时且同向地拉高该基因所有亚型的表达量。
*   **SMIP 胜出机制:** **Sparse-Group (稀疏组Lasso)**。单变量模型因为信号被稀释，可能漏掉弱效应的共享位点。而 Sparse-Group 依靠其 $\lambda_g$ (组级惩罚)，会将所有异构体的信号**借用(Borrowing information)**，把原本被判定为噪音的微弱共享信号集体打捞上来。

### 场景 2: 重度环境共表达网络 (Complex Co-Expression)
*   **参数配置:** $p_s = 0.0$ (0% 共享), $p_c = 0.01$, $\sigma_h = 0.4$ (巨量环境噪音)
*   **生物学假设:** 该基因各个异构体受完全不同的 sQTL 控制（独立的剪接决定）。但由于强烈的微环境或转录后调控，异构体在细胞内的表达量出现了极高的非遗传性伪相关。
*   **SMIP 胜出机制:** **MRCE (多响应协方差估计)**。传统的模型会被巨大的 $\sigma_h$ 欺骗，误把环境噪音当成遗传信号。MRCE 通过精准估计 $\Omega$ (残差精度矩阵)，在优化目标中直接**逆转并滤除**了共表达网络，从而能在“脏水”中锁定纯粹的因果 sQTL。

### 场景 3: 稠密多基因无穷小网络 (Polygenic Infinitesimal)
*   **参数配置:** $p_c = 0.1$ (大量致病位点), $h_g^2 = 0.25$
*   **生物学假设:** 该区域没有“主效基因 (Major gene)”，而是由几十个效应极微弱的微效多基因 (Polygenic background) 共同调控转录本。
*   **SMIP 胜出机制:** **MSuSiE-Inf (附带无穷小脊回归的贝叶斯网络)**。Elastic Net 和标准 Sparse-Group 出于 L1 惩罚的本性，会极其粗暴地把这些微弱信号全部截断为 0 (导致遗传力丢失)。而 `SuSiE-Inf` 在提取 5 个明确信号的同时，会用其独有的 `alpha` 无穷小层 (Infinitesimal layer) 兜住所有漏网之鱼的微弱多基因信号。

### 场景 4: 独立极稀疏网络 (Independent Sparse - Sanity Check)
*   **参数配置:** $p_s = 0.0$ (0 共享), $p_c = 0.005$ (极少位点), $\sigma_h = 0.0$ (零环境混杂)
*   **生物学假设:** 每个异构体都只被1个完全独立的强效 sQTL 干净利落地调控，且异构体之间老死不相往来。
*   **SMIP 胜出机制:** **单变量基线 (Univariate Elastic Net) 不会输**。在这个完全理想且毫无复杂的生物学场景中，多变量惩罚非但毫无用武之地，甚至可能因为过度参数化而受到细微的惩罚。这个场景用于证明我们的基线没有被写崩，确立实验的底线真实性。
