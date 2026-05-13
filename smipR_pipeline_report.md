# smipR 工具完整 Pipeline 实现解析

## 1. 总体架构

smipR 是一个基于**摘要统计量 (Summary Statistics)** 的多响应变量（多 Isoform）预测权重估计框架。它的核心目标是：给定 LD 矩阵 $R$、交叉乘积矩阵 $C$、表型协方差 $S$ 和样本量 $n$，估计一个稀疏的效应矩阵 $B$ ($p \times K$)，用于下游 TWAS/isoTWAS 关联分析。

整个工具由 7 个 R 文件组成，各司其职：

```mermaid
graph TD
    A["simulation.R<br/>数据生成与场景工厂"] --> B["models.R<br/>8 种模型拟合器"]
    C["utils.R<br/>基础工具函数"] --> D["optim.R<br/>FISTA 求解器"]
    C --> E["scoring.R<br/>EBIC / R² / F1 评分"]
    D --> B
    E --> F["grid_search.R<br/>EBIC 超参数搜索"]
    B --> F
    F --> G["benchmark.R<br/>基准测试框架"]
    B --> G
    E --> G
```

---

## 2. 基础层：工具函数与求解器

### 2.1 utils.R — 共享基础工具

| 函数 | 作用 |
|------|------|
| `soft_threshold(z, α)` | 软阈值算子 $\text{sign}(z) \cdot \max(\|z\| - \alpha, 0)$，L1 近端算子的核心 |
| `symmetrise(M)` | 强制矩阵对称化 $\frac{1}{2}(M + M^T)$，防止浮点误差累积 |
| `safe_inverse_psd(Σ)` | 基于特征分解的安全伪逆，截断极小特征值防止数值爆炸 |
| `shrink_covariance(S)` | 协方差收缩估计，支持 OAS（Oracle Approximating Shrinkage）和对角收缩两种方法 |
| `max_eigenvalue(M)` | 计算最大特征值，用于 FISTA 的 Lipschitz 常数 |

### 2.2 optim.R — FISTA 求解器

FISTA (Fast Iterative Shrinkage-Thresholding Algorithm) 是整个 smipR 惩罚回归模型的底层引擎。

**优化目标函数**：
$$\min_B \; \frac{1}{2} \text{tr}\{(B^T R B - 2 B^T C) \Omega\} + \frac{\lambda_r}{2} \text{tr}(B^T B \Omega) + \lambda_g \sum_j \|B_{j,:}\|_2 + \lambda_s \sum_{j,k} |B_{j,k}|$$

四项惩罚分别控制：
- **$\Omega$ 加权的数据拟合**：通过精度矩阵 $\Omega$ 引入 Isoform 间的残差相关性
- **$\lambda_r$（Ridge）**：全局收缩，数值稳定性
- **$\lambda_g$（Group Lasso）**：按 SNP 行整体入选或淘汰，实现跨 Isoform 的联合特征选择
- **$\lambda_s$（L1 Lasso）**：Isoform 特异性的元素级稀疏

**近端算子 `prox_sparse_group_rows`**：
1. 元素级软阈值：$W = \text{sign}(Z) \cdot \max(|Z| - \lambda_s/L, 0)$
2. 行级组收缩：若 $\|W_{j,:}\|_2 > \lambda_g/L$，则 $B_{j,:} = (1 - \frac{\lambda_g/L}{\|W_{j,:}\|_2}) W_{j,:}$，否则整行归零

**FISTA 加速**：使用 Nesterov 动量 $t_{k+1} = \frac{1+\sqrt{1+4t_k^2}}{2}$，收敛速率从 $O(1/k)$ 提升至 $O(1/k^2)$。

### 2.3 scoring.R — 评分体系

| 函数 | 公式 / 作用 |
|------|------------|
| `residual_covariance(B,R,C,S)` | $\Sigma_E = S - C^T B - B^T C + B^T R B$，残差协方差矩阵 |
| `loss_fixed_omega(B,...)` | 平滑损失函数，用于 FISTA 梯度计算 |
| `grad_fixed_omega(B,...)` | 梯度 $\nabla_B = R B \Omega - C \Omega + \lambda_r B \Omega$ |
| `score_summary(B,R,C,S,n)` | 逐 Isoform 的摘要 $R^2$ 和 Adjusted $R^2$ |
| `compute_f1(B_true, B_est)` | 元素级支撑集恢复的 F1 Score |
| `compute_frobenius(B_true, B_est)` | 相对 Frobenius 误差 $\|B_{est} - B_{true}\|_F / \|B_{true}\|_F$ |
| `ebic_score(B,R,C,S,n,γ)` | $\text{EBIC} = n \cdot \log|\Sigma_E| + \log(n) \cdot df + 2\gamma \cdot \log(pK) \cdot df$ |

---

## 3. 核心层：8 种模型拟合器 (models.R)

所有模型遵循统一接口：`fit_<model>(R, C, S, n, ...) → list(B, diagnostics)`

### 3.1 Univariate Elastic Net (`fit_univariate_en`)
- **策略**：对每个 Isoform ($K$ 列) 独立运行坐标下降弹性网络
- **特点**：完全忽略 Isoform 间相关性，作为最简单的 Baseline
- **求解**：`fit_elastic_net_col` 实现了基于摘要统计量的坐标下降，利用残差增量更新避免重复矩阵乘法

### 3.2 SparseGroup (`fit_sparse_group`)
- **策略**：调用 FISTA 求解器，同时施加 Group Lasso + L1 + Ridge 三重惩罚
- **Omega 构建**：可选 `identity`（各 Isoform 独立）或 `shrink_invert`（从 $S$ 估计精度矩阵）
- **核心价值**：通过 Group Lasso 实现"一个 SNP 要么同时影响所有 Isoform、要么完全不影响"的联合筛选

### 3.3 SparseGroup Decoupled (`fit_sparse_group_decoupled`) ⭐
这是 smipR 的**核心创新方法**，两阶段解耦架构：

**Stage 1 — 特征选择（重惩罚）**：
```
调用 fit_sparse_group(lambda_g=大值, lambda_s=0)
提取 Active Set: which(rowSums(|B1| > 1e-8) > 0)
```
目的：利用强 Group Lasso 惩罚从几百/几千个 SNP 中筛出几十个候选因果 SNP。此阶段的系数值被**完全丢弃**（因为过度收缩导致严重偏差）。

**Stage 2 — 无偏重估（轻惩罚）**：
```
R_act ← R[active, active]
C_act ← C[active, ]
对每个 Isoform k: B2[,k] ← fit_elastic_net_col(R_act, C_act[,k], λ_refine*α, λ_refine*(1-α))
```
目的：在降维后的空间中，用极轻的弹性网络重新估计系数，消除 Stage 1 的收缩偏差。

### 3.4 Individual-level glmnet (`fit_indiv_glmnet`)
- **前提**：需要个体水平数据 $X$, $Y$（非摘要统计量）
- **策略**：调用 `glmnet::cv.glmnet(family="mgaussian")`，遍历 $\alpha \in \{0, 0.5, 1\}$
- **Per-column 选择**：每个 Isoform 独立选取使交叉验证 $R^2$ 最高的 $\alpha$
- **定位**：复现 isoTWAS 的 `multivariate_elasticnet.R` 逻辑，作为个体数据 Baseline

### 3.5 MVEnet (`fit_mvenet`)
- **策略**：$\lambda_s = 0$，$\Omega = I$，退化为纯 Group Lasso + Ridge
- **定位**：测试"去除元素级稀疏性后效果如何"的消融实验 Baseline

### 3.6 MRCE (`fit_mrce`)
- **策略**：交替优化 $B$（Sparse-Group FISTA）和 $\Omega$（Graphical Lasso），最多迭代 10 轮
- **与 SG 的区别**：SG 的 $\Omega$ 是一次性估计后固定不变；MRCE 的 $\Omega$ 在每轮迭代中基于当前残差协方差 $\Sigma_E(B)$ 动态更新
- **依赖**：`glasso` 包用于求解 $\Omega$ 的 L1 正则化逆协方差估计

### 3.7 SuSiE-RSS (`fit_susie`) 和 MVSuSiE-RSS (`fit_mvsusie`)
- **SuSiE**：逐 Isoform 独立调用 `susieR::susie_rss`，输出 PIP 和可信集
- **MVSuSiE**：调用 `mvsusieR::mvsusie_rss` 联合分析所有 Isoform，利用多元先验借用跨 Isoform 信息
- **Z-score 转换**：$Z = C \cdot \sqrt{n}$（MVSuSiE）或 $Z = r\sqrt{n-2}/\sqrt{1-r^2}$（SuSiE）
- **PIP 阈值化**：MVSuSiE 的后验均值对非因果 SNP 不会精确为 0，因此代码通过 `pip_threshold` 强制稀疏化

### 3.8 MVSuSiE → EN 两阶段 (`fit_mvsusie_en`)
- **Stage 1**：MVSuSiE 通过贝叶斯 PIP 进行特征选择（$\text{PIP} \ge 0.1$ 的 SNP 入选）
- **Stage 2**：对 Active Set 运行弹性网络重估权重
- **哲学**：与 SG Decoupled 异曲同工——Stage 1 用贝叶斯方法选变量，Stage 2 用频率学派方法算权重

### 3.9 SuSiE-Inf (`fit_susie_inf`)
- **策略**：通过 `reticulate` 调用 Python 的 `susieinf` 包
- **特点**：将效应分解为稀疏大效应（$L$ 个单一效应）+ 无穷小多基因背景（Infinitesimal polygenic background）
- **输出**：$B_{:,k} = \sum_l \text{PIP}_{l} \cdot \mu_{l} + \alpha_{\text{inf}}$

---

## 4. 调优层：EBIC 超参数搜索 (grid_search.R)

### 4.1 KKT 上界计算
搜索起点基于 KKT 条件推导的理论上界：
- $\lambda_g^{\max} = \max_j \|C_{j,:}\|_2$（Group Lasso 的临界值，超过则 $B=0$）
- $\lambda_s^{\max} = \max_{j,k} |C_{j,k}|$（L1 的临界值）
- $\lambda_\omega^{\max} = \max_{j \ne k} |S_{j,k}|$（Graphical Lasso 的临界值）

### 4.2 Per-column EBIC Assembly (`.per_col_assembly`)
这是 smipR 独创的**逐 Isoform 最优超参数组装**机制：
1. 对每个 $\alpha$ 值，跑完全部 $\lambda$ 网格，得到最优的 $B_\alpha$
2. 对每个 Isoform $k$，独立计算逐列 EBIC：$\text{EBIC}_k = n \cdot \log(\Sigma_E[k,k]) + (\log n + 2\gamma\log p) \cdot df_k$
3. 为每个 Isoform 独立选出使其 EBIC 最小的 $\alpha$
4. 将不同 $\alpha$ 下的最优列拼装成最终的 $B$

**设计哲学**：不同 Isoform 可能有不同的最优正则化强度（如 Isoform A 信号强适合稀疏、Isoform B 信号弱适合 Ridge），这种 Per-column 机制避免了"一刀切"。

### 4.3 搜索策略一览

| 函数 | 搜索空间 | 特点 |
|------|---------|------|
| `ebic_grid_search_mvenet` | $\alpha \times \lambda_{\text{total}}$ | Group+Ridge 的 1D 路径搜索 |
| `ebic_grid_search_sg` | $\alpha \times \lambda_{\text{total}} \times \text{frac}$ | 增加 Group/Element 混合比 |
| `ebic_grid_search_sg_explicit` | $\lambda_g \times \lambda_s \times \lambda_r$ | 显式 3D 网格 |
| `ebic_grid_search_sg_decoupled` | $(\lambda_g, \lambda_s) \times (\lambda_{\text{refine}}, \alpha)$ | **两阶段解耦 + Stage 1 缓存** |
| `ebic_grid_search_mrce` | $\alpha \times \lambda_{\text{total}} \times \text{frac}$ (+ $\lambda_\omega$) | 同 SG 但加 Graphical Lasso |
| `ebic_grid_search_univariate` | $\lambda_{\text{l1}}$ | 单变量弹性网络的 1D 路径 |

### 4.4 Decoupled 搜索的缓存优化
```r
s1_cache <- list()
for (i in seq_len(nrow(grid))) {
    s1_key <- paste0(grid$lambda_g[i], "_", grid$lambda_s[i])
    if (is.null(s1_cache[[s1_key]])) {
        # 仅在此处运行 FISTA（最耗时的步骤）
        res1 <- fit_sparse_group(...)
        s1_cache[[s1_key]] <- list(active = ...)
    }
    # Stage 2 的弹性网络极快，可大量遍历
}
```
**效果**：若 Stage 1 有 5 种 $(\lambda_g, \lambda_s)$ 组合，Stage 2 有 $4 \times 5 = 20$ 种 $(\lambda_{\text{refine}}, \alpha)$ 组合，FISTA 只需运行 5 次而非 100 次。

---

## 5. 评估层：模拟与基准测试

### 5.1 simulation.R — 数据生成管线 (DGP)

```
Step 1: ar1_block_genotypes(n, p, ρ)      → X (n×p) 分块 AR(1) 基因型矩阵
Step 2: simB_isotwas(p, K, p_c, p_s, h²)  → B_true (p×K) 稀疏效应矩阵
Step 3: sample_U_canonical(n, K, σ_h)      → U (n×K) 相关非遗传噪声
Step 4: Y_raw = X·B + U + E               → 原始表型
Step 5: Y = scale(Y_raw)                   → 标准化
Step 6: B_true_std = B / Y_std             → 匹配标准化尺度
Step 7: compute_sufficient_stats(X, Y)     → R, C, S
```

关键参数：
- `p_causal`：因果 SNP 比例（如 0.01 = 500 个 SNP 中 5 个因果）
- `p_shared`：因果 SNP 中跨 Isoform 共享的比例（0 = 全特异，1 = 全共享）
- `h2`：遗传率（信号强度）
- `sigma_h`：非遗传相关噪声的方差（模拟环境混杂）

### 5.2 benchmark.R — 基准测试框架
- `run_benchmark(models_list, bundle)`：对单个数据集运行所有模型，返回 R²、F1、Frobenius、运行时间
- `run_benchmark_reps(models_list, bundles)`：多次重复取平均
- `run_benchmark_configs(configs, models_list)`：遍历多个场景配置（如不同遗传率、不同共享比例）

---

## 6. 完整 Pipeline 流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                    smipR 完整工作流程                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  输入: 个体数据 (X, Y) 或 摘要统计量 (R, C, S, n)                │
│         ↓                                                       │
│  ┌──────────────────────┐                                       │
│  │ compute_sufficient_  │  如果有个体数据，先转为摘要统计量        │
│  │ stats(X, Y)          │  R = X'X/(n-1), C = X'Y/(n-1)        │
│  └──────┬───────────────┘  S = Y'Y/(n-1)                       │
│         ↓                                                       │
│  ┌──────────────────────────────────────────────┐               │
│  │           选择模型 & 超参数搜索                │               │
│  │                                              │               │
│  │  ebic_grid_search_sg_decoupled()  ← 推荐     │               │
│  │    ├─ Stage 1: fit_sparse_group() [FISTA]    │               │
│  │    │   → 选出 Active SNPs (缓存)              │               │
│  │    └─ Stage 2: fit_elastic_net_col()         │               │
│  │        → 在降维空间重估系数                    │               │
│  │        → EBIC 评估 → 选最优组合               │               │
│  └──────┬───────────────────────────────────────┘               │
│         ↓                                                       │
│  ┌──────────────────────┐                                       │
│  │  输出: B (p×K)       │  非零行 = 预测性 SNP                   │
│  │  + best_params       │  每列权重 = 对应 Isoform 的贡献        │
│  │  + EBIC / R²         │                                       │
│  └──────┬───────────────┘                                       │
│         ↓                                                       │
│  下游 TWAS: Z_twas = w' · Z_gwas (结合 GWAS 摘要统计量)          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 7. 设计亮点总结

1. **两阶段解耦消除收缩偏差**：Stage 1 重惩罚选变量、Stage 2 轻惩罚算权重，是 smipR 区别于传统 SGL 和 isoTWAS 的核心创新
2. **Per-column EBIC Assembly**：允许不同 Isoform 使用不同的最优正则化强度，避免"一刀切"
3. **Stage 1 缓存机制**：FISTA 只按 Stage 1 超参数组合数运行，Stage 2 的弹性网络可大量遍历而几乎不增加计算成本
4. **统一接口**：所有 8 种模型都遵循 `fit_*(R, C, S, n) → list(B, diagnostics)` 的标准接口，使得基准测试和模型切换极其方便
5. **多层次 Baseline 体系**：从最简单的 Univariate EN 到 MVSuSiE 再到 MRCE，构成了完整的消融实验谱系
