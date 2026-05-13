# 🕵️‍♂️ Agent 1: The Theorist (Bio-Statistical Modeler) - 数学对齐与理论验证报告

基于对 `prompt.txt` 及 `preview.html` 概念架构的深入阅读与分析，本报告旨在验证 SMIP (Summary-level Multivariate Isoform Prediction) 的理论模型，明确任务间的数据表示差异，并重点从数学角度验证通过 Helmert 基将表达丰度转换为使用比例（Usage）的有效性。

## 1. 理论模型与核心 Summary Likelihood 验证

SMIP 的核心底层思想是从个体级别的多元高斯回归似然函数中提取出仅依赖充分统计量（Sufficient Statistics）的 Summary Likelihood。

**个体级别模型 (Individual-level Model):**
$$ U_g = X_g B_g + E_g $$
其中 $X_g \in \mathbb{R}^{n \times p_g}$ 是基因座位的标准化基因型矩阵（隐藏未观测），$U_g \in \mathbb{R}^{n \times q_g}$ 是转化后的转录本丰度/使用比例响应矩阵，$B_g$ 是待求的效应权重，$E_g$ 的精度矩阵为 $\Omega_g$。

**充分统计量映射 (Sufficient Statistics):**
- $R_g = X_g^T X_g / n$ （从匹配的 LD 参考面板获取）
- $C_g = X_g^T U_g / n$ （从 eQTL/sQTL summary statistics 中推导近似）
- $S_g = U_g^T U_g / n$ （从表型协方差矩阵获取）

**固定 $\Omega$ 时的 Summary Likelihood 提取:**
个体级多响应高斯对数似然的 $B$ 依赖项为：
$$ f(B) = \frac{1}{2} \text{tr}\left\{ (B^T R B - 2 B^T C) \Omega \right\} $$
这一目标函数的数学推导极其严格，完全屏蔽了对个体级别 $X$ 和 $U$ 的需求，证明了 SMIP 仅依靠 Summary 数据($R, C, S$)即可无损重构多变量回归梯度的理论完备性。基于此目标函数引入 FISTA 优化（结合组稀疏 Proximal Operator）在理论上能保证以正确的 Lipschitz 常数 $L \le \lambda_{\max}(R)\lambda_{\max}(\Omega) + \lambda_r\lambda_{\max}(\Omega)$ 达到全局收敛。

---

## 2. 数据表示空间的区分 (Task 1, 2, 3)

针对项目中定义的三种数据类型，其目标空间 $U$ 和维度 $q$ 具有显著差异：

- **Task 1: Gene-level expression data (基因水平表达量)**
  - **表示:** 单一响应变量 ($q = 1$)。
  - **$U_g$:** 基因总表达量。退化为 Univariate summary elastic net，此时 $C_g$ 为单列，$S_g$ 为标量方差。
- **Task 2: Isoform abundance data (转录本丰度数据)**
  - **表示:** 多变量原始丰度 ($q = K$)。
  - **$U_g$:** $Y \in \mathbb{R}^{n \times K}$，代表 $K$ 个亚型的原始表达量矩阵。此时 $C_U = C_Y, S_U = S_Y$。模型倾向于同时捕获总表达量效应和各亚型特定的效应。
- **Task 3: Isoform usage/proportion data (转录本使用比例/对比数据)**
  - **表示:** 使用正交对比基（Contrast axes）构建的切换（Switching）效应空间 ($q = K - 1$)。
  - **$U_g$:** 舍弃了总表达量轴（Total axis），仅保留表示“相对使用偏好”的维度。

---

## 3. Helmert 基转换的数学有效性验证 (Section 2.2)

根据设定，我们需要验证能否将 Isoform Abundance summary 转换为 Isoform Usage contrast summary。

**设定:** 原始丰度为 $Y \in \mathbb{R}^{n \times K}$。构造 Helmert 正交基矩阵 $H = [h_0, A]$，其中 $h_0 = \mathbf{1}_K / \sqrt{K}$，且 $A^T \mathbf{1}_K = 0, A^T A = I_{K-1}$。
对于 Usage 空间，仅取对比部分 $A \in \mathbb{R}^{K \times (K-1)}$，则转化后的表型空间为 $U = Y A$。

**代数验证:**
由于 $C_Y = \frac{1}{n} X^T Y$，并且矩阵乘法满足结合律：
$$ C_U = \frac{1}{n} X^T U = \frac{1}{n} X^T (Y A) = \left( \frac{1}{n} X^T Y \right) A = C_Y A $$
同理，对于协方差矩阵 $S$：
$$ S_U = \frac{1}{n} U^T U = \frac{1}{n} (Y A)^T (Y A) = \frac{1}{n} A^T Y^T Y A = A^T \left( \frac{1}{n} Y^T Y \right) A = A^T S_Y A $$

**结论与理论限制:**
该转换在**线性代数层面上是完全严格且成立的**。通过右乘 Helmert 基矩阵 $A$，我们可以完美地将基于 Abundance 计算出的 summary 统计量 ($C_Y, S_Y$) 投影到 Usage 对比空间中，而无需重新回归。
**【极其重要的边界条件】**：这种“直接矩阵乘法转换”仅适用于**线性对比 (Linear Contrast)**。正如 `prompt.txt` Section 2.5 警告的那样，如果我们考虑严格的非线性成分数据变换（如基于对数比率的 CLR/ILR，$P_{ik} = Y_{ik} / \sum_l Y_{il}$），它们破坏了线性加和性，绝对**无法**通过对 $C_Y$ 右乘矩阵来获得。因此，基于 Helmert 的 usage 模型只能捕获“丰度的线性对比转换（Isoform shifting proxy）”，我们在后续工程中必须严格开启 `allow_linear_contrast` 模式并拦截一切非法转换。

---

### Agent 1 总结：
理论模型高度完备，似然重构逻辑正确。基础数学方程准备就绪，可以安全移交给工程架构组进行下一阶段评估。
