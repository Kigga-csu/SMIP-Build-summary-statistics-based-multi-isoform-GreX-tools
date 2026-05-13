# SMIP Pipeline 快速使用指南 (Quickstart API)

`SMIPPipeline` 是整个 SMIP 算法的极简顶层包装。它隐藏了底下所有复杂的 Z-to-C 矩阵变换、LD 对齐与缺失值处理，以及 FISTA 优化器的数学逻辑。

使用此 API，您只需要准备好两样最基础的东西：**GWAS 汇总统计表** 和 **局部 LD 相关性矩阵**。

---

## 1. 核心依赖导入
请确保在使用前导入 `SMIPPipeline` 以及相关库：
```python
import pandas as pd
import numpy as np
from smip.pipeline import SMIPPipeline
```

## 2. 准备输入数据 (Input Data Format)

### A. 汇总统计量 (Summary Statistics)
这是一个标准的 `pandas.DataFrame`，使用长格式 (Long format)。
必填列：
*   `snp_id`: SNP 的唯一标识符。
*   `feature_id`: 异构体 (Isoform) 的标识符。
*   `z`: eQTL/sQTL 的 Z-score。
*   `n`: 该统计量对应的样本量。

```python
# 示例数据结构
summary_data = pd.DataFrame({
    "snp_id": ["rs1", "rs1", "rs2", "rs2", "rs3", "rs3"],
    "feature_id": ["iso_A", "iso_B", "iso_A", "iso_B", "iso_A", "iso_B"],
    "z": [5.2, -1.1, 0.5, 4.3, 0.1, 0.2],
    "n": [500, 500, 500, 500, 500, 500]
})
```

### B. LD 相关性矩阵 (LD Matrix)
一个 $p \times p$ 的 `numpy.ndarray` 矩阵 (通过我们之前写的 `smip.ld.compute_gene_ld` 获得)，以及对应行列顺序的 SNP 列表。

```python
# 假设我们有 3 个 SNP
R_matrix = np.array([
    [1.0, 0.8, 0.1],
    [0.8, 1.0, 0.2],
    [0.1, 0.2, 1.0]
])
ld_snps = ["rs1", "rs2", "rs3"]
```

---

## 3. 运行模型并提取权重 (Fit & Predict)

初始化管线并拟合。你可以在这里调整 $\lambda_g$ (Group-lasso, 控制特征在多 Isoform 间的共享度) 和 $\lambda_s$ (L1, 控制特异性极小值的剔除)。

```python
# 初始化 Pipeline (默认参数适合常规分析，必要时可自行交叉验证调参)
pipeline = SMIPPipeline(lambda_g=0.05, lambda_s=0.01)

# 拟合该基因
# 注意：若 method="z_sqrt_n"，模型将自动用 Z/sqrt(N) 近似回归系数 C
weights_df = pipeline.fit_gene(
    summary_df=summary_data, 
    R_matrix=R_matrix, 
    ld_snps=ld_snps
)

print(weights_df)
```

**预期输出格式 (最终权重)：**
它会自动剔除所有为 `0` 的系数，直接返回极度稀疏的、可直接存入数据库的权重表。

| snp_id | feature_id | weight |
| :--- | :--- | :--- |
| rs1 | iso_A | 0.875 |
| rs2 | iso_B | 0.612 |

*(注意：rs1 的 iso_B 以及 rs3 因未能通过 FISTA 阈值惩罚，已被自动判定为 0 且不输出，极大节省了存储空间。)*

---

## 4. 获取运行诊断信息 (Diagnostics)
为了确认求解器是否健康收敛：
```python
diagnostics = pipeline.get_diagnostics()
print(diagnostics)
# 输出示例: {'iterations': 14, 'converged': True, 'final_objective': -3.12, 'L': 1.54}
```

## 💡 下游兼容性提示
产生的 `weights_df` 可被直接序列化为 CSV 格式。如果您在跑全基因组，您只需要写一个外层 `for gene in genes:` 的循环，将每个基因产生的 `weights_df` 通过 `pd.concat` 拼起来，即可无缝对接到诸如 FUSION 或 SPrediXcan 的下游预测和孟德尔随机化打分管线中。
