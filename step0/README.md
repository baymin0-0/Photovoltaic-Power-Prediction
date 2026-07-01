# data/generator 目录说明

## 目录概述

`data/generator` 目录包含用于扩展和处理 SOLETE 数据集的核心模块。该目录提供了完整的数据扩展流程，包括光伏性能模型计算、数据清洗、特征工程等功能。

## 文件结构

```
data/step0/
├── SOLETE_Pombo_5min.h5                    # 原始数据文件
├── SOLETE_Pombo_5min_Expanded.h5          # 扩展后的HDF5数据
├── SOLETE_Pombo_5min_Expanded.csv         # 扩展后的CSV数据
├── SOLETE_Pombo_5min_Expanded_15min.csv   # 重采样后的15分钟数据
└── SOLETE_Pombo_5min_Expanded_15min_signals_plot_*.png  # 信号可视化图表

step0/
├── main.py              # 主程序入口，数据处理总流程
├── config.py            # 配置模块（日志、常量定义）
├── errors.py            # 错误处理模块
├── solete_data_importer.py     # 数据导入模块（PV/WT配置信息）
├── solete_data_expander.py     # 数据扩展模块（核心功能实现）
├── solete_data_filter.py       # 数据过滤模块（重采样和时段过滤）
└── convert_h5_csv_format.py    # 格式转换文件
```

## 模块功能说明

### 1. main.py

**功能**: 主程序入口，提供完整的数据扩展流程示例

**主要功能**:
- 导入 PV 和 WT 配置信息
- 加载原始 SOLETE 数据
- 配置控制变量（特征选择、窗口大小等）
- 执行数据扩展
- 保存扩展后的数据（HDF5 和 CSV 格式）
- HDF5 文件结构查看工具
- HDF5 到 CSV 格式转换工具
- **数据重采样过滤**：将5分钟分辨率数据重采样为15分钟
- **信号可视化**：自动生成重采样后数据集各列信号的时序图

**使用方法**:
```python
from main import main

# 扩展数据并保存
main(
    solete_path="SOLETE_Pombo_5min.h5",
    output_dir="../",
    output_file_name="SOLETE_Pombo_5min_Expanded"
)
```

### 2. config.py

**功能**: 全局配置和常量定义

**包含内容**:
- 日志配置（使用 logging 模块）
- 中文字体设置（matplotlib）
- 警告过滤设置
- 常量定义：
  - `VALID_RESOLUTIONS`: 支持的数据分辨率（'1sec', '1min', '5min', '60min'）
  - `SOLETE_FILE_TEMPLATE`: 原始数据文件命名模板
  - `EXPANDED_FILE_TEMPLATE`: 扩展数据文件命名模板
  - `MODEL_FILE_TEMPLATE`: 模型文件命名模板
  - `RESULTS_FILE_TEMPLATE`: 结果文件命名模板

### 3. data_importer.py

**功能**: 数据导入模块，提供 PV 和 WT 系统配置信息

**主要函数**:

#### `import_PV_WT_data()`
- **功能**: 导入光伏(PV)和风力涡轮机(WT)的配置信息
- **返回**: `(pv_info, wt_info)` 元组
- **PV 配置包含**:
  - 组件类型、方位角、标准测试条件参数
  - 功率参数、温度系数
  - 串联/并联配置
  - 温度模型参数
  - 逆变器效率曲线
  - 阵列物理参数（长度、宽度、厚度、导热系数）

#### `import_SOLETE_data(control_var, pv_info, wt_info)`
- **功能**: 导入或构建 SOLETE 数据集
- **参数**:
  - `control_var`: 控制变量字典，包含分辨率、操作类型等
  - `pv_info`: PV 配置信息
  - `wt_info`: WT 配置信息
- **操作模式**:
  - `'Build'`: 从原始数据构建扩展数据集
  - `'Import'`: 直接导入已扩展的数据集

### 4. data_expander.py

**功能**: 核心数据扩展模块，实现各种物理模型和特征工程

**主要函数**:

#### `expand_solete_dataset(data, pv_info, wt_info, control_var)`
- **功能**: 扩展 SOLETE 数据集的主函数
- **处理步骤**:
  1. 应用 King 光伏性能模型（计算 Pac, Pdc, TempModule, TempCell）
  2. 数据清洗（异常值修正、零值平滑）
  3. 可选：应用 Rincon-Pombo 热力学模型（TempModule_RP）
  4. 可选：添加时间特征（HoursOfDay）
  5. 可选：添加统计特征（MeanPrevH, StdPrevH, MeanWindSpeedPrevH, StdWindSpeedPrevH）

#### `calculate_pv_performance(data, pv_info, ...)`
- **功能**: 基于 King 模型计算 PV 性能参数
- **返回**: `(Pac, Pdc, TempModule, TempCell)` 元组
- **计算内容**:
  - 模块温度和电池温度
  - 面板最大功率
  - 阵列功率
  - 逆变器效率（插值）
  - 交流功率和直流功率

#### `calculate_rincon_pombo_temperature(data, pv_info, verbose=0)`
- **功能**: 基于 Rincon-Pombo 热力学模型计算 PV 模块温度
- **特点**: 
  - 考虑湿度、压力、风速等环境因素
  - 使用 CoolProp 库计算热力学参数
  - 计算较慢（逐行处理），但精度更高
- **返回**: PV 模块温度序列（℃）

### 5. errors.py

**功能**: 统一错误处理模块

**主要函数**:

#### `error_msg(key)`
- **功能**: 根据错误键值打印错误信息并终止程序
- **支持的错误类型**:
  - `missing_SOLETE_datafile`: 原始数据文件未找到
  - `resolution`: 不支持的分辨率
  - `missing_expanded_SOLETE`: 扩展数据文件未找到
  - `missing_feature_expanded_SOLETE`: 扩展数据缺少所需特征

## 使用流程

### 基本使用

1. **准备原始数据**: 将 `SOLETE_Pombo_5min.h5` 文件放在 `data/generator/` 目录下

2. **运行主程序**:
   ```python
   python main.py
   ```

3. **输出结果**:
   - `SOLETE_Pombo_5min_Expanded.h5`: 扩展后的 HDF5 格式数据
   - `SOLETE_Pombo_5min_Expanded.csv`: 扩展后的 CSV 格式数据
   - `SOLETE_Pombo_5min_Expanded_15min.csv`: 重采样后的15分钟数据
   - `SOLETE_Pombo_5min_Expanded_15min_signals_plot_*.png`: 重采样数据的信号可视化图表

### 高级使用

#### 数据重采样和可视化

```python
# 7. 数据重采样（可选）
from solete_data_filter import preprocess_timeseries

# 将5分钟数据重采样为15分钟
resampled_data = preprocess_timeseries(
    input_path="SOLETE_Pombo_5min_Expanded.csv",
    output_path="SOLETE_Pombo_5min_Expanded_15min.csv",
    timestamp_col='timestamp',
    interval='15min',      # 重采样间隔
    merge_rule='mean',     # 聚合方式
    fill_missing=False     # 是否填充缺失值
)

# 8. 数据可视化
from main import plot_resampled_signals

# 生成重采样数据的信号图
plot_resampled_signals(
    data=resampled_data,
    output_dir="./",
    file_name_prefix="SOLETE_15min",
    max_cols_per_plot=6  # 每个图表最多显示6列
)
```

#### 自定义控制变量

```python
from data_expander import expand_solete_dataset
from data_importer import import_PV_WT_data
import pandas as pd

# 1. 导入配置
pv_info, wt_info = import_PV_WT_data()

# 2. 加载数据
data = pd.read_hdf("SOLETE_Pombo_5min.h5")

# 3. 配置控制变量
control_var = {
    'IntrinsicFeature': 'P_Solar[kW]',  # 目标特征
    'PossibleFeatures': [
        # 原始特征
        'TEMPERATURE[degC]', 'HUMIDITY[%]', 'WIND_SPEED[m1s]',
        'GHI[kW1m2]', 'POA Irr[kW1m2]', 'P_Solar[kW]',
        # 扩展特征（自动添加）
        'Pac', 'Pdc', 'TempModule', 'TempCell',
        # 可选特征
        'TempModule_RP',  # 高级热力学模型
        'HoursOfDay',     # 时间特征
        'MeanPrevH', 'StdPrevH',  # 统计特征
    ],
    'H': 12,  # 滚动窗口大小（5分钟数据，12步=1小时）
    'OriginalFeatures': list(data.columns),
}

# 4. 执行扩展
expand_solete_dataset(data, pv_info, wt_info, control_var)

# 5. 保存结果
data.to_hdf("output.h5", key='data', mode='w')
```

## 依赖项

### Python 包

- `pandas`: 数据处理
- `numpy`: 数值计算
- `h5py`: HDF5 文件读写
- `CoolProp`: 热力学参数计算（用于 Rincon-Pombo 模型）
- `matplotlib`: 绘图（用于数据可视化和信号显示）

### 安装依赖

```bash
pip install pandas numpy h5py CoolProp matplotlib
```

**注意**: matplotlib 用于步骤8的数据可视化功能，如果不需要可视化功能可以不安装。

## 输出特征说明

### 自动添加的特征

扩展过程会自动添加以下特征（如果包含在 `PossibleFeatures` 中）：

1. **Pac**: 光伏系统交流功率输出（kW）
2. **Pdc**: 光伏系统直流功率输出（kW）
3. **TempModule**: 光伏组件温度（℃）
4. **TempCell**: 光伏电池温度（℃）

### 可选特征

1. **TempModule_RP**: 使用 Rincon-Pombo 模型计算的组件温度（计算较慢）
2. **HoursOfDay**: 一天中的小时数（0-23）
3. **MeanPrevH**: 前一小时的平均值（基于目标特征）
4. **StdPrevH**: 前一小时的标准差（基于目标特征）
5. **MeanWindSpeedPrevH**: 前一小时的平均风速
6. **StdWindSpeedPrevH**: 前一小时风速的标准差

## 注意事项

1. **数据文件路径**: 确保原始数据文件路径正确，默认在当前目录下查找

2. **计算性能**: 
   - King 模型计算较快（向量化实现）
   - Rincon-Pombo 模型计算较慢（需要逐行调用 CoolProp）

3. **内存使用**: 扩展过程会在原 DataFrame 上直接修改，注意内存占用

4. **NaN 值处理**: 统计特征的前 H-1 行会是 NaN，程序会自动使用后向填充处理

5. **重采样注意事项**:
   - 重采样会改变数据的时间分辨率（5min -> 15min）
   - 使用平均值作为默认聚合方式，可根据需要调整
   - 重采样后数据量减少（约1/3），但保留了主要趋势

6. **可视化功能**:
   - 自动为数值列生成时序图
   - 每个图表最多显示6列信号，便于查看
   - 图表保存为高分辨率PNG格式
   - 显示每列的均值参考线

5. **数据清洗**: 
   - 自动修正异常值（如果 Pac 显著大于内部特征值）
   - 平滑零值（接近零的值设为精确零）

## 扩展说明

该模块基于以下论文实现：

1. **King 模型**: 用于计算光伏性能参数的标准模型
2. **Rincon-Pombo 模型**: 改进的热力学模型，考虑湿度等因素

详细的数据字段说明请参考 `step1/数据集字段含义分析.md`

## 故障排除

### 常见错误

1. **文件未找到**: 检查数据文件路径和文件名是否正确
2. **CoolProp 错误**: 确保 CoolProp 库正确安装，某些边界条件可能导致计算失败（程序会自动使用默认值）
3. **内存不足**: 对于大型数据集，考虑分批处理或增加系统内存

### 调试建议

- 启用详细日志：修改 `config.py` 中的日志级别为 `logging.DEBUG`
- 检查中间结果：在扩展过程中打印 DataFrame 的列名和形状
- 验证数据质量：检查扩展后的数据是否有异常值或缺失值

