# IMF 分量功率信号重构说明（step5）

本文档说明如何根据 `data/step5` 中的 IMF 特征矩阵文件，合并所有 IMF 分量和残差项，重构原始功率信号，并生成相应的可视化图表。

---

## 1. 整体流程概述

1. **前置步骤（已完成）**
   - step4：对相似日数据做 IMF 分解，生成分解结果文件
   - step5（build_imf_feature_matrix.py）：根据 IMF 分解结果与原始特征，构建结构化的特征矩阵

2. **当前步骤（step5 - 重构）**
   - 脚本：`step5/reconstruct_power_from_imfs.py`
   - 对每个数据集（风电 / 光伏）、每个分解方法、每个目标日期：
     1. 读取所有 IMF 分量和残差的特征矩阵文件
     2. 提取每个文件中的 IMF/RES 分量值
     3. 将所有分量相加重构原始功率信号
     4. 生成分量、残差和重构功率的时序可视化图表
     5. 保存重构结果到指定目录

---

## 2. 目录与文件结构

### 2.1 输入目录（step5 特征矩阵）

脚本从以下位置读取 IMF 特征矩阵：

- `data/step5/{dataset_name}/{method}/{date_str}/`
  - `IMF1_features_{date_str}.csv`
  - `IMF2_features_{date_str}.csv`
  - ...
  - `IMFn_features_{date_str}.csv`
  - `RES_features_{date_str}.csv`

每个特征矩阵文件包含：
- `timestamp`：时间戳列
- `IMF{i}` 或 `RES`：对应的 IMF 分量或残差值
- 其他特征列（由相关性选择确定）

### 2.2 输出目录

脚本将结果输出到相同的基础目录：

- `data/step5/{dataset_name}/{method}/{date_str}/`
  - `{dataset_name}_{method}_{date_str}_imf_reconstruction.png`：IMF 分量可视化图
  - `{dataset_name}_{method}_{date_str}_reconstructed_power.csv`：重构的功率数据

---

## 3. 重构算法详解

### 3.1 分量读取

代码位置：`IMFPowerReconstructor.load_component_data()` 函数

1. 扫描指定目录下的所有 `*features*.csv` 文件
2. 识别文件名中的分量类型：
   - `IMF1_features_*.csv` → IMF1 分量
   - `IMF2_features_*.csv` → IMF2 分量
   - `RES_features_*.csv` → RES 残差
3. 从每个文件中提取对应的分量列和时间戳
4. 验证所有分量的数据长度一致性

### 3.2 功率信号重构

代码位置：`IMFPowerReconstructor.reconstruct_power_signal()` 函数

重构公式：
```
reconstructed_power = IMF1 + IMF2 + ... + IMFn + RES
```

其中：
- IMF1, IMF2, ..., IMFn：所有 IMF 分量
- RES：残差项
- 所有分量按时间戳对齐，确保长度一致

### 3.3 可视化生成

代码位置：`IMFPowerReconstructor.create_visualization()` 函数

生成包含多个子图的大图：
1. **IMF 分量图**：每个 IMF 分量单独的时序图
2. **残差图**：RES 残差的时序图
3. **重构功率图**：最终重构的功率信号时序图

每个子图包含：
- 时间序列曲线
- 统计信息（均值、标准差）
- 统一的格式和样式

---

## 4. 脚本使用方法

### 4.1 脚本入口

脚本文件：`step5/reconstruct_power_from_imfs.py`

主入口函数：`main()`，支持批量处理多个数据集、方法和日期。

### 4.2 命令行运行示例

在项目根目录下：

```bash
# 处理默认的所有数据集、方法和日期
python -m step5.reconstruct_power_from_imfs

# 或直接运行
python step5/reconstruct_power_from_imfs.py
```

运行后会在 `data/step5` 对应目录下生成重构结果文件。

### 4.3 参数说明

- `--base_path`：基础数据路径（默认：`../data/step5`）
- `--dataset_names`：数据集名称列表（默认：`['SolarPower', 'WindPower']`）
- `--methods`：分解方法列表（默认：`['ceemdan']`）
- `--dates`：日期列表（默认包含2019-08-25到2019-08-31的所有日期）

### 4.4 自定义运行示例

处理特定数据集和方法：

```bash
python step5/reconstruct_power_from_imfs.py --dataset_names SolarPower --methods ceemdan vmd --dates 2019-08-25
```

---

## 5. 输出结果说明

### 5.1 重构数据文件

格式：`{dataset_name}_{method}_{date_str}_reconstructed_power.csv`

包含列：
- `timestamp`：时间戳
- `reconstructed_power`：重构的功率值

### 5.2 可视化图表

格式：`{dataset_name}_{method}_{date_str}_imf_reconstruction.png`

包含多个子图：
1. IMF1, IMF2, ..., IMFn 的时序图（每个占一行）
2. RES 残差的时序图
3. 重构功率信号的总览图

图表特点：
- 高分辨率输出（300 DPI）
- 中文支持
- 统一的配色方案
- 包含统计信息标注

---

## 6. 设计说明与注意事项

### 6.1 设计原则

- **完整性**：确保所有 IMF 分量和残差都被包含在重构中
- **一致性**：验证所有分量的时间戳和长度一致性
- **可观测性**：详细的处理日志和可视化输出
- **鲁棒性**：处理数据长度不一致、缺失文件等异常情况

### 6.2 重要注意事项

1. **数据对齐**：所有 IMF 分量必须有相同的时间戳和长度
2. **残差包含**：RES 残差对重构完整性至关重要
3. **时间顺序**：确保 IMF 分量按序号正确排序
4. **内存管理**：大图生成后及时释放内存

### 6.3 质量验证

脚本会输出以下统计信息：
- 每个分量的均值和方差
- 重构信号的整体统计
- 数据长度验证结果

---

## 7. 总结

- 本脚本的目标是：**从 IMF 特征矩阵重构出原始功率信号**
- 通过合并所有 IMF 分量和残差，恢复原始时间序列
- 生成详细的可视化结果，便于验证重构质量
- 为后续的功率预测和分析提供基础数据

输出结果可用于：
- 验证 IMF 分解的质量
- 作为功率预测的基准
- 时序分析和模式识别
- 能源管理系统优化
