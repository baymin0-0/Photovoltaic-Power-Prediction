# IMF 特征矩阵构建说明（step5）

本文档说明如何根据 `data/step4` 中的 IMF 分解结果与原始特征文件，自动为每个 IMF 子序列搭配关键特征，并生成可用于后续建模的结构化特征矩阵。

---

## 1. 整体流程概述

1. **前置步骤（已完成）**
   - step2：相关性分析与特征筛选，生成 `SOLETE_*_15min_Filtered.csv`；
   - step3：相似日选择，生成 `{dataset_name}_similar_days_YYYY-MM-DD.csv`；
   - step4：对相似日数据做 IMF 分解，并输出：
     - IMF 分解结果：`{method}_IMFs_{date_str}.csv`
     - 特征明细：`features_{date_str}.csv`（仅特征列，不含目标功率，15分钟分辨率）。

2. **当前步骤（step5）**
   - 脚本：`step5/build_imf_feature_matrix.py`；
   - 对每个数据集（风电 / 光伏）、每个分解方法、每个目标日期：
     1. 读取 IMF 分解结果（包含所有 IMF 分量和 RES 残差项）；
    2. 读取对应的原始特征（15 分钟级）；
    3. 计算每个 IMF 分量和 RES 残差项与各个特征之间的相关性；
    4. 为每个 IMF 分量和 RES 残差项自动选择相关系数绝对值大于等于阈值的"关键特征"；
    5. 构建"IMF/RES + 关键特征 + 时间戳"的结构化特征矩阵；
    6. 保存到 `data/step5/{dataset_name}/{method}/{date_str}` 目录中。

---

## 2. 目录与文件结构

### 2.1 输入目录（step4）

以光伏发电为例（`dataset_name = SolarPower`）：

- `data/step4/SolarPower/`
  - `features/`
    - `2019-08-25/`
      - `features_2019-08-25.csv`
    - `2019-08-26/`
      - `features_2019-08-26.csv`
    - ...
  - `emd/`
    - `2019-08-25/`
      - `emd_IMFs_2019-08-25.csv`
      - 若干可视化图片（components、reconstruction、summary）
    - `2019-08-26/`
      - `emd_IMFs_2019-08-26.csv`
      - ...
  - `eemd/`
    - `2019-08-25/`
      - `eemd_IMFs_2019-08-25.csv`
      - ...
  - `ceemdan/`
    - `2019-08-25/`
      - `ceemdan_IMFs_2019-08-25.csv`
      - ...
  - `vmd/`
    - `2019-08-25/`
      - `vmd_IMFs_2019-08-25.csv`
      - ...

风电（`dataset_name = WindPower`）结构类似：

- `data/step4/WindPower/`
  - `features/{date_str}/features_{date_str}.csv`
  - `{method}/{date_str}/{method}_IMFs_{date_str}.csv`

> 说明：
> - `features_{date_str}.csv` 中仅包含 **时间戳 + 特征列**，不包含功率目标列（已在 step4 中剔除）；
> - `{method}_IMFs_{date_str}.csv` 包含多列 IMF 分量和一列 `RES`（残差）。

### 2.2 输出目录（step5）

脚本会将结果输出到：

- `data/step5/{dataset_name}/{method}/{date_str}/`
  - `IMF1_features_{date_str}.csv`
  - `IMF2_features_{date_str}.csv`
  - ...
  - `RES_features_{date_str}.csv`

每个 `IMF{i}_features_{date_str}.csv` 或 `RES_features_{date_str}.csv` 为**单个分量**配套的特征矩阵：

- 第一列：`timestamp`（时间戳）
- 第二列：`IMF{i}` 或 `RES`（该分量的子序列）
- 后续若干列：为该分量自动筛选出的"关键特征"列（数量由相关性阈值决定）。

> **说明**：RES（残差项）包含长期趋势和极低频分量，对长期预测有重要价值。为完整重构功率并支持所有分量的预测建模，RES 也会被处理并生成对应的特征矩阵。

---

## 3. 相关性与特征选择方法

### 3.1 相关性计算

代码位置：`build_imf_feature_matrix.py` 中的 `compute_correlations` 函数。

对于每一个 IMF 分量（例如 `IMF1`）或 RES 残差项，与每一个候选特征列（如 `POA Irr[kW1m2]`, `GHI[kW1m2]`, `MeanPrevH` 等）：

1. 取出 IMF 序列 `imf_series` 和特征序列 `x`；
2. 对齐长度，要求 `len(imf_series) == len(x)`；
3. 过滤掉 `NaN` / `inf` 等非常数值；
4. 使用相关性函数计算相关系数 `corr`：
   - 默认使用 **Spearman 相关系数**（`corr_method="spearman"`）：
     - 更适合捕获 **单调非线性关系**；
     - 对异常值和非正态分布更稳健；
   - 如需改为 Pearson，可将参数改为 `corr_method="pearson"`。

得到一个字典：

- `{特征名: 相关系数}`，如：
  - `{"GHI[kW1m2]": 0.92, "POA Irr[kW1m2]": 0.89, "MeanPrevH": 0.75, ...}`

> 注意：
> - 会忽略 `timestamp` 列；
> - 会忽略长度不一致或有效样本数量太少（小于 3）的列；
> - 对退化情况（常数列、全缺失等）会自动跳过。

### 3.2 关键特征选择规则

代码位置：`select_features_by_threshold` 函数。

1. 对所有特征的相关系数按 **绝对值** 排序（`abs(corr)` 从大到小）：
   - 既考虑正相关，也考虑负相关（例如强负相关的特征同样重要）；
2. 选取绝对相关系数大于等于阈值的所有特征（默认 `correlation_threshold = 0.15`）；
3. 如果没有特征满足阈值条件，则使用所有可用特征（保证每个分量都有特征可用）；
4. 输出结果为 `(特征名, 相关系数)` 的有序列表。

例如：

- 对 `IMF1`：
  - 排序后结果：`[("GHI[kW1m2]", 0.92), ("POA Irr[kW1m2]", 0.89), ("MeanPrevH", 0.75), ...]`
  - `correlation_threshold=0.8` 时，选取相关系数绝对值 ≥ 0.8 的特征：
    - `GHI[kW1m2]` (0.92)
    - `POA Irr[kW1m2]` (0.89)
  - `correlation_threshold=0.5` 时，选取相关系数绝对值 ≥ 0.5 的特征：
    - `GHI[kW1m2]` (0.92)
    - `POA Irr[kW1m2]` (0.89)
    - `MeanPrevH` (0.75)

### 3.3 特征矩阵构造

代码位置：`build_feature_matrix_for_imf` 函数。

对于单个 IMF（如 `IMF1`）或 RES 残差项：

1. 调用相关性计算和特征选择函数，得到其对应的关键特征列表；
2. 构造一个新的 DataFrame，包含：
   - `timestamp`（如果特征文件中有该列）；
   - 当前分量列（如 `IMF1` 或 `RES`）；
   - 所有选中的关键特征列（如 `GHI[kW1m2]`, `POA Irr[kW1m2]`, `MeanPrevH` 等）；
3. 将该 DataFrame 写出为：
   - `IMF1_features_{date_str}.csv`

> 由于实现了回退机制（当没有满足阈值的特征时使用所有特征），每个IMF分量都会有至少一个特征可用。

---

## 4. 脚本使用方法

### 4.1 脚本入口

脚本文件：`step5/build_imf_feature_matrix.py`

主入口函数：`main()`，默认行为：

- 对两个数据集均进行处理：
  - `WindPower`
  - `SolarPower`
- 对指定的分解方法进行处理：
  - 默认：`ceemdan`
- 相关性方法：`Spearman`
- 相关性阈值：`correlation_threshold = 0.15`
- 每个 IMF 分量和 RES 残差项分别选择相关系数绝对值 ≥ 0.15 的关键特征

### 4.2 命令行运行示例

在项目根目录（`D:\ArticleCodes`）下：

```bash
python -m step5.build_imf_feature_matrix
```

运行后会在 `data/step5` 下生成以下结构（示意）：

- `data/step5/`
  - `SolarPower/`
    - `logs/SolarPower_imf_feature_matrix.log`  # 日志文件
    - `optimize_vmd_ceemdan/2019-08-25/IMF1_features_2019-08-25.csv`
    - `optimize_vmd_ceemdan/2019-08-25/IMF2_features_2019-08-25.csv`
    - ...
    - `optimize_vmd_ceemdan/2019-08-25/RES_features_2019-08-25.csv`
  - `WindPower/`
    - `logs/WindPower_imf_feature_matrix.log`  # 日志文件
    - `optimize_vmd_ceemdan/2019-08-25/IMF1_features_2019-08-25.csv`
    - ...

### 日志文件

脚本会自动在输出目录下创建日志文件，记录详细的处理过程：

- `data/step5/{dataset_name}/logs/{dataset_name}_imf_feature_matrix.log`
  - 详细的执行日志，包含每个步骤的处理信息
  - 特征选择结果和相关系数统计
  - 错误信息和警告信息
  - 处理统计和性能指标

### 4.3 在 Python 中自定义调用

如只处理光伏 + CEEMDAN，且相关性阈值设为 0.3：

```python
from step5.build_imf_feature_matrix import process_dataset

process_dataset(
    input_dir="../data/step4",  # step4输出目录
    output_dir="../data/step5",  # step5输出目录
    dataset_name="SolarPower",
    methods=["ceemdan"],
    corr_method="spearman",  # 或 "pearson"
    correlation_threshold=0.3,  # 选择相关系数绝对值 >= 0.3 的特征
    log_file=None,  # 日志文件路径，None时自动创建
)
```

如只处理风电 + 单个方法 + 单个日期，可以结合 `process_single_date` 使用（需要指定 `dataset_name`, `method`, `date_str`）。

---

## 5. 设计说明与后续拓展

### 5.1 设计原则

- **解耦**：step4 负责"时间序列 → IMF 分量 + 特征切片"；step5 负责"IMF 分量 → 结构化特征矩阵"；
- **自动化**：自动遍历 `data/step4/{dataset_name}/{method}/{date_str}` 中已有的日期和方法，不需要手工指定每个文件；
- **可观测性**：完整的日志系统，支持控制台输出和文件记录，便于监控处理过程和调试问题；
- **鲁棒性**：
  - 处理缺失值、长度不一致、常数列等情况；
  - 只在有效样本足够的前提下计算相关性；
  - 智能回退机制：当阈值过高时自动使用所有特征。

### 5.2 可拓展点

- **更多相关性度量**：
  - 如 Kendall tau、互信息（Mutual Information）等；
  - 可在 `compute_correlations` 中增加分支或新增指标。
- **IMF 分组策略**：
  - 当前是"每个 IMF 一个特征矩阵文件"；
  - 也可以设计"高频 IMF 组 / 低频 IMF 组"等聚合策略；
  - 或将所有 IMF + 关键特征合并到同一个大矩阵中。
- **特征工程**：
  - 可在读入特征后增加衍生特征（滑动窗口、差分、滚动统计量等）；
  - 也可以对 IMF 本身做统计特征（均值、标准差、能量等）再参与建模。
- **日志和监控**：
  - 日志系统支持文件输出，便于跟踪处理过程和调试问题；
  - 可扩展添加进度条、性能监控等功能。

---

## 6. 总结

- 本步骤的目标是：**把“时序 IMF 分量 + 多维气象/环境特征”转化为可直接用于机器学习/深度学习模型输入的结构化特征矩阵**；
- 自动化为每个 IMF 选择相关系数足够高的关键特征，既保留物理含义，又能根据数据特征动态调整特征数量；
- 输出结果统一存放在 `data/step5/{dataset_name}/{method}/{date_str}` 目录下，便于后续 step6 模型训练与评估使用。

如果后续你有更具体的建模思路（例如对哪一种 IMF / 哪一档频率更关注），可以在此基础上进一步定制特征组合策略。


