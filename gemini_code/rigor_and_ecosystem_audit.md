# 🕵️ Agent 1 (Theorist) & Agent 2 (Auditor) Joint Report: Rigor & Ecosystem Gap Audit

> **Audit Context:** 评估纯 Python 架构 (SMIP) 在严谨性上是否偏离了统计遗传学的“黄金标准”。核心焦点在于：是否存在“重新造轮子”带来的数学近似风险，以及哪些核心模块必须通过 `rpy2` 桥接至成熟的 R 语言生态体系。

---

## 1. Mathematical Precision Audit (近似 vs. 精确分析)

我们对现有的核心 Python 算法进行了逐行推演与理论比对。以下模块的数学精度及潜在风险矩阵：

| 核心算法模块 | 状态 (Exact/Approx) | 风险级别 (Risk) | 详细评估与缺陷说明 |
| :--- | :--- | :--- | :--- |
| **Z-to-C Conversion** (`stats.py`) | **Approximate** | Low | $C = Z/\sqrt{N}$ 是标准的 GWAS 汇总统计量转换公式（假设了基因型和表型均已标准化）。这与 S-PrediXcan 和 TWAS/FUSION 等主流 R/Python 管线的理论推导完全等价。无风险。 |
| **Nearest PSD Repair** (`ld.py`) | **Exact (Frobenius Norm)** | Low-Medium | 基于特征值分解截断极小负值的投影方法。算法等价于 R 语言 `Matrix::nearPD` 的核心代数。但在极度病态 (Ill-conditioned) 的局部 LD 区块中，可能轻微扭曲原始遗传相关性结构。 |
| **Sparse-Group FISTA Solver** | **Exact Theory / Approx Numeric** | **Medium-High** | 我们自己手写的 FISTA 虽然数学求导无误（已由 Agent 4 验证），但 Python 循环在处理复杂病态梯度时，其底层数值稳定性（截断误差、容差判定）远不及基于 Fortran 优化的成熟算法库。若直接作为创新点提交，极易受审稿人质疑。 |
| **Covariance Estimation ($\Omega$)** | **Approximate (Ridge)** | **High** | 我们目前仅采用了 `shrink_covariance(S)` 进行对角线收缩（Ridge 近似）。它跳过了真正的图形套索 (Graphical Lasso) 或 MRCE 联合估计，这在处理高维复杂转录本异构体时可能丧失了大量的共表达网络信息。 |
| **Bayesian Fine-Mapping (若扩展)**| **N/A (Missing)** | **EXTREME** | 坚决禁止在纯 Python 中手写变分推断 (Variational Inference) 或 MCMC 来实现 SuSiE 算法。手搓复杂贝叶斯模型在同行评议中是绝对的红线 (Massive Red Flag)。 |

---

## 2. R Ecosystem Missing-Link Analysis (R 生态真空对标)

我们的 Python 管线必须与业内公认的 R 语言“黄金标准 (Gold-Standards)”对齐：

1. **Sparse-Group Lasso (SGL)**
   *   *R Gold Standard:* `SGL` 包 (Simon et al., 2013) 或 `glmnet`。
   *   *Python Gap:* Python 生态缺乏官方且高度维护的 Sparse-Group 专用库。我们的手写 FISTA 只是一个不得已的替代品。
2. **Multivariate Regression with Covariance Estimation (MRCE)**
   *   *R Gold Standard:* `MRCE` 包 (Rothman et al., 2010)。
   *   *Python Gap:* 同样，Python 中 `scikit-learn` 有 `GraphicalLasso`，但并没有整合了回归项的 `MRCE` 联合估计模块。
3. **Summary-based Fine-Mapping**
   *   *R Gold Standard:* `susieR` (Wang et al., 2020) 或 `PAINTOR`。
   *   *Python Gap:* 没有任何 Python 包能达到 `susieR` 在统计学界的名气和稳健性。

---

## 3. Mitigation Strategy & R-Bridge Mandate (补救策略与 R 桥接强制令)

**🚨 决议 (MANDATE): 不要被“纯 Python”的执念绑架。为了最高级别的科学严谨性和同行评议通过率，我们强制要求引入 `rpy2` 桥接方案。**

我们将项目重新划分为 **“Python 核心层”** 和 **“rpy2 代理层”**：

### ✅ 允许留在纯 Python 中的模块 (Safe in Python)
1. **数据切片与 I/O:** `check_ld_boundaries.py` 展现了 Python `pandas`/`numpy` 强大的块对角解析与缓存能力。这部分（LD 矩阵提取、缺失值填补）必须留在 Python 以保证 I/O 速度。
2. **汇总统计量矩阵代数:** $C$ 矩阵构建、Helmert 转换 ($C \times H$) 等线性代数运算。Python 的 `numpy` (BLAS/LAPACK) 是绝对精确的。
3. **单变量/基础弹性网络:** 直接调用 `scikit-learn` 的 ElasticNet。

### ⚠️ 必须委托给 R 语言的模块 (Mandatory R Delegation via `rpy2`)
一旦后续科学设计要求更高的统计推断精度，以下模块必须构建 `rpy2` 桥：

1. **`SGL` 桥接 (针对模型拟合):**
   *   我们应当编写一个 `smip_rpy2_bridge.py`，将计算好的 $R$ 矩阵、$C$ 矩阵无缝传递给 R 环境的 `SGL` 包或 `glmnet` 进行拟合。
   *   *理由:* 审稿人对于 `glmnet`/`SGL` 具有绝对的信任。如果我们使用它们生成最终的 $B$ 矩阵，可以直接堵住审稿人对于“自研数值优化器不稳定”的质疑。
2. **`susieR` 桥接 (若涉及多因果位点 Fine-Mapping):**
   *   如果在未来的更新中我们需要提供可信区间 (Credible Sets) 或进行 Multivariate SuSiE (MSuSiE) 的下游分析，**必须调用** `susieR::susie_rss`。
   *   *理由:* 试图用 Python 重新推导其变分下界并编码，是一个毫无意义的自杀式科研行为。
3. **`MRCE` 桥接 (若涉及真实的共表达图谱推断):**
   *   如果需要精准估算 $\Omega$ 而不仅是近似收缩，须将其传给 R 语言的 `MRCE` 包解决。

### 📝 结论与下一步行动
当前纯 Python 框架虽然在测试中跑通了数学等价性，但其优化器底层未经千锤百炼。我们建议立即在工程上保留一个 `rpy2` 接口抽象层。
例如：我们可以保留 Python 版的 `SMIPSparseGroup` 作为一个轻量级、无依赖的 `backend="python"` 选项，但同时开发一个 `backend="r_sgl"` 选项调用 R 语言的 SGL 库，在撰写论文和提供最终结果时，使用后者。
