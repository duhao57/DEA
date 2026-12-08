# DEA — 基于差分进化的特征选择

面向高维数据的特征选择算法实现。以 **ReliefF** 做初步降维，再用**时变差分进化（TVDE, Time-Varying Differential Evolution）** 搜索特征子集，以 **KNN + 5 折交叉验证**的分类准确率作为评价准则。

## 环境依赖

```bash
pip install numpy scikit-learn xlrd xlwt xlutils
```

Python 3.7+。脚本使用 `xlrd` / `xlwt` / `xlutils` 读写 `.xls` 结果文件。

## 数据准备

原始 CSV 数据集合计约 **293 MB**，其中 `RELATHE(1427,4322,2).csv` 单文件 147 MB，超过 GitHub 单文件 100 MB 上限，因此**未直接纳入版本库**，改为以压缩包分发：

```bash
# Linux / macOS
unzip datasets.zip

# Windows PowerShell
Expand-Archive datasets.zip -DestinationPath .
```

解压后目录结构为 `datasets/*.csv`，与脚本中 `datasetRootPath` 的预期一致，无需修改任何路径。

## 运行

```bash
python DEA-DE.py
```

切换数据集只需修改脚本 `__main__` 中的 `target_dataset` 变量，例如：

```python
target_dataset = "Arcene(200,10000,2).csv"
```

结果写入 `results/Results(TVDE)/<数据集名>_(TVDE).xls`，逐代追加，包含每代准确率、运行时间、最终选中特征数与最佳适应度。

## 算法要点

- **预筛选**：当特征数 ≥ 7000 时，先用 ReliefF 打分并保留前 5%，抑制维数灾难。
- **时变变异**：`mutation_TVDE` 通过余弦型时变函数同时调制缩放因子 `F_g` 与基向量权重，在探索与开发之间平滑过渡。
- **双精英档案**：`elite_pool` 收集进化成功的个体，`failed_elite_pool` 收集「优于父代但未胜出」的个体；配合轻度/重度停滞阈值 `T1` / `T2` 触发分层重启。
- **适应度**：`0.8 × 分类错误率 + 0.2 × 选中特征占比`，兼顾精度与稀疏性。

脚本中另保留了 `rand/1`、`rand/2`、`rand/3`、`current-to-rand/1`、`current-to-best/1`、`NSDE` 等变异算子的实现，供对比实验使用。

## 数据集

14 个公开基准数据集，文件名格式为 `名称(样本数,特征数,类别数).csv`，每行末列为类别标签。

| 数据集 | 样本 | 特征 | 类别 |
|---|---:|---:|---:|
| Arcene | 200 | 10000 | 2 |
| Brain_Tumor_2 | 50 | 10367 | 4 |
| BreastCancer1 | 96 | 24482 | 2 |
| CANE | 1080 | 857 | 9 |
| CLLSUB | 110 | 11340 | 3 |
| CrohnDisease | 127 | 22283 | 3 |
| Eleven_Tumor | 174 | 12533 | 11 |
| GLI | 85 | 22283 | 2 |
| LSVT_voice | 126 | 309 | 2 |
| LungCancer | 180 | 12533 | 2 |
| Nci9 | 60 | 9712 | 9 |
| Prostate | 102 | 12600 | 2 |
| RELATHE | 1427 | 4322 | 2 |
| SMKCAN | 186 | 19993 | 2 |

以上均为公开学术基准数据集（Arcene 出自 NIPS 2003 特征选择挑战赛；其余为基因表达与医学诊断数据集），版权归原始发布方所有，此处仅用于算法研究与复现。

## 引用

若使用本代码，请引用相应论文。
