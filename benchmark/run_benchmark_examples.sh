#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/wangshixian/Documents/project/smip_codex"
BENCH_DIR="$ROOT/benchmark"
MAYO_PATH="/Users/wangshixian/Documents/project/SMIP/data/mayo/07_final_snp_matrixeqtl_data.txt"

cat <<'EOF'
Benchmark 运行示例与参数说明
================================

一、四个正式 benchmark 入口

1. benchmark_smip_performance.R
   主性能 benchmark。比较 IndivEN / UniEN / MVSuSiE / MVSuSiE_EN / SG_explicit / SG_decoupled

2. benchmark_sg_omega.R
   比较 sparse-group 方法里不同 omega 处理方式

3. benchmark_mvsusie_covar.R
   比较 MVSuSiE 是否使用 S/varY

4. benchmark_on_isotwas_simulation_vs_smip.R
   train/test benchmark。可直接比较 isoTWAS 与 SMIP

二、统一后的常用参数

所有脚本尽量共用下面这些参数名：

  --sim-source
    可选：
      ar
      isotwas
    含义：
      ar       = 使用 AR 型 LD 模拟数据
      isotwas  = 使用 isoTWAS 风格模拟数据生成流程

  --mayo-path
    Mayo SNP seed 文件路径。
    只有在 --sim-source isotwas 时会用到。

  --n-snps
    SNP 个数，默认 500

  --n-tx
    isoform 个数，默认 5

  --p-causal
    causal SNP 比例，例如 0.01

  --eqtl-h2
    遗传部分解释的方差比例

  --eqtl-nongenetic-corr
    非遗传相关成分强度
    对 AR 模拟和 isoTWAS 风格模拟都作为统一参数使用

  --rho
    AR 型 LD 的相关参数
    仅在 --sim-source ar 时真正影响 genotype 生成

  --block-size
    AR 模拟的 block 大小

  --out
    输出文件路径

三、重复实验类 benchmark 的通用参数

下面三个脚本会重复跑多个 bundle：

  benchmark_smip_performance.R
  benchmark_sg_omega.R
  benchmark_mvsusie_covar.R

它们还支持：

  --n-rep
    每个场景重复次数

  --cores
    并行核数

  --n-samples
    每个 bundle 的总样本数

  --p-share-vals
    共享因果比例列表，逗号分隔
    例如：
      --p-share-vals 0,0.5,1

  --sigma-h-vals
    仅 benchmark_mvsusie_covar.R 使用
    非遗传相关强度列表，逗号分隔
    例如：
      --sigma-h-vals 0.1,0.2

四、train/test benchmark 的额外参数

benchmark_on_isotwas_simulation_vs_smip.R 还支持：

  --n-train
    训练样本数

  --n-test
    测试样本数

  --prop-shared
    当前单次实验中的共享 causal SNP 比例

  --seed
    随机种子

五、直接可运行的示例命令
EOF

cat <<EOF

1. 主性能 benchmark，使用 AR 型 LD 模拟
Rscript "$BENCH_DIR/benchmark_smip_performance.R" \\
  --sim-source ar \\
  --n-rep 3 \\
  --cores 2 \\
  --n-samples 500 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --eqtl-h2 0.05 \\
  --eqtl-nongenetic-corr 0.0 \\
  --rho 0.6 \\
  --block-size 5 \\
  --p-share-vals 0,0.5,1 \\
  --out benchmark_results_ar.html

2. 主性能 benchmark，使用 isoTWAS 风格模拟
Rscript "$BENCH_DIR/benchmark_smip_performance.R" \\
  --sim-source isotwas \\
  --mayo-path "$MAYO_PATH" \\
  --n-rep 3 \\
  --cores 2 \\
  --n-samples 500 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --eqtl-h2 0.05 \\
  --eqtl-nongenetic-corr 0.0 \\
  --p-share-vals 0,0.5,1 \\
  --out benchmark_results_isotwas.html

3. SG omega benchmark
Rscript "$BENCH_DIR/benchmark_sg_omega.R" \\
  --sim-source ar \\
  --n-rep 3 \\
  --cores 2 \\
  --n-samples 500 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --eqtl-h2 0.05 \\
  --eqtl-nongenetic-corr 0.0 \\
  --p-share-vals 0,0.5,1 \\
  --out benchmark_sg_omega.csv

4. MVSuSiE covariance benchmark
Rscript "$BENCH_DIR/benchmark_mvsusie_covar.R" \\
  --sim-source isotwas \\
  --mayo-path "$MAYO_PATH" \\
  --n-rep 3 \\
  --cores 2 \\
  --n-samples 500 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --eqtl-h2 0.05 \\
  --p-share-vals 0,0.5,1 \\
  --sigma-h-vals 0.1,0.2 \\
  --out benchmark_mvsusie_covar.csv

5. isoTWAS simulation vs SMIP，单场景 train/test
Rscript "$BENCH_DIR/benchmark_on_isotwas_simulation_vs_smip.R" \\
  --sim-source isotwas \\
  --mayo-path "$MAYO_PATH" \\
  --n-train 400 \\
  --n-test 100 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --prop-shared 0.5 \\
  --eqtl-h2 0.05 \\
  --eqtl-nongenetic-corr 0.10 \\
  --seed 1 \\
  --out benchmark_on_isotwas_simulation_vs_smip.csv

6. 同一个 train/test benchmark，但切换成 AR 模拟
Rscript "$BENCH_DIR/benchmark_on_isotwas_simulation_vs_smip.R" \\
  --sim-source ar \\
  --n-train 400 \\
  --n-test 100 \\
  --n-snps 500 \\
  --n-tx 5 \\
  --p-causal 0.01 \\
  --prop-shared 0.5 \\
  --eqtl-h2 0.05 \\
  --eqtl-nongenetic-corr 0.10 \\
  --rho 0.6 \\
  --block-size 5 \\
  --seed 1 \\
  --out benchmark_on_ar_simulation_vs_smip.csv

六、备注

- 如果只是快速 smoke test，可以把：
    --n-rep 1
    --n-train 12
    --n-test 8
    --n-snps 25
    --n-tx 2
  设得很小。

- 如果 sim-source=isotwas，建议显式传入 --mayo-path，避免以后换机器时路径不一致。

- 这个脚本默认只打印说明，不会自动执行所有 benchmark。
  你可以把上面的某一条命令直接复制出来运行。
EOF
