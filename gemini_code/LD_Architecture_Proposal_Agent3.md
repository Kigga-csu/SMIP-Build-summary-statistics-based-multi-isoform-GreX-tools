# 🏗️ Agent 3: The Pipeline Engineer - LD 计算模块架构设计提案 (LD Block Computation Architecture)

针对 `07_final_snp_matrixeqtl_data.txt` (庞大的个体级基因型矩阵) 和 `lddetect_1KG_EUR_hg38.bed` (LD 区块定义文件)，为了在计算 $R_g$ (cis-SNP 内部的 LD 相关性矩阵) 时彻底避免内存溢出 (OOM) 并加速计算，我设计了以下高效计算架构。

## 1. 核心理论假设 (The Block-Diagonal Assumption)
`lddetect` 的理论基础是：不同 LD block 之间的重组率极高，因此跨 block 的 SNP 之间的连锁不平衡 (LD) 理论上可以忽略不计。
对于特定基因 $g$ 及其 cis-window（例如前后 1MB）内的所有 SNPs：
- 如果它们同属于一个 LD block，则需要计算精确的皮尔逊相关系数。
- 如果它们跨越了两个或多个不同的 LD blocks，则跨 block 的协方差/相关性矩阵**硬性置为 0**。
这使得 $R_g$ 从一个庞大的密集矩阵变成了一个**块对角矩阵 (Block-diagonal matrix)**，极大降低了内存消耗和计算复杂度。

## 2. LD 模块处理管线架构 (Pipeline Architecture)

我们将新建或重构 `smip.ld.builder` 模块，包含以下三个阶段：

### Phase A: 预处理与索引构建 (Preprocessing & Indexing)
直接反复扫描 470MB+ 的 `.txt` 文件是非常低效的。
1. **SNP-Block 映射映射 (Intersection):**
   读取 `11_snp_positions_final_data.txt` 和 `lddetect_1KG_EUR_hg38.bed`，使用 `pandas` (或区间树) 对每个 SNP 打上具体的 `Block_ID` 标签。
2. **基因型数据存储优化 (Optional but Recommended):**
   推荐在首次运行时，将 `07_final_snp_matrixeqtl_data.txt` 转换为基于行的 `Parquet` 格式或 `Zarr/HDF5` 格式存储，或者在内存中建立一个**文件指针字典 (File offset dictionary)**，从而支持 O(1) 的按行随机读取。

### Phase B: Block-wise 矩阵计算 (Chunked Computation)
对于给定的基因 $g$ 传入的一组 `target_snps`：
1. **按 Block 分组:** 根据 Phase A 的映射，将 `target_snps` 划分为若干个子集 $[S_{b1}, S_{b2}, \dots, S_{bk}]$。
2. **局部提取与填充:** 对每个 Block 子集 $S_{bi}$，从基因型文件中提取局部子矩阵 $X_{bi} \in \mathbb{R}^{n \times p_i}$。
   - **缺失值处理:** 针对 MatrixEQTL 输出中可能存在的 `NA`，在标准化前使用该 SNP 的非缺失样本的平均值/中位数进行填充 (Imputation)。
   - **标准化:** 将列标准化为均值 0，方差 1。
3. **局部矩阵乘法:** 计算局部 LD 矩阵 $R_{bi} = \frac{1}{n-1} X_{bi}^T X_{bi}$。这里使用 `numpy.dot`，由于 $p_i$ 较小，绝不会发生 OOM。

### Phase C: 矩阵组装与正则化 (Assembly & Regularization)
1. **组装 $R_g$:** 使用 `scipy.linalg.block_diag` 将各个局部的 $R_{bi}$ 拼接成完整的 $R_g$ 矩阵。
2. **强制对称性与 PSD 修复:** 
   由于数值精度问题，$R_g$ 可能存在极小的负特征值。调用 `smip.ld.nearest_psd(R_g)` 或增加轻微的 Ridge 惩罚项（Shrinkage: $(1-\rho)R_g + \rho I$）来确保该矩阵是严格的正定矩阵 (PSD)，这是后续 FISTA 算法中 Lipschitz 常数计算和目标函数收敛的硬性要求。

---

## 3. 性能预期
- **内存复杂度:** 从 $O(p_g^2)$ 下降到 $O(\max(p_{bi})^2)$。
- **时间复杂度:** 避免了无意义的零矩阵乘法，整体速度将提升 3~10 倍。

### Agent 3 总结
上述架构确保了我们**只利用**个体级数据来计算 LD 矩阵，且将其控制在内存安全、统计合规（基于 lddetect block）的范围内。一旦 LD 矩阵预先计算好并保存，后续所有的 SMIP 模型拟合（FISTA / Sparse-Group）将完全抛弃个体级数据，仅依赖 Summary Statistics。

请 User 审核此架构设计。如果获得批准，我将开始进行 Step 4：正式的代码重构、LD 模块编写与流水线装配。
