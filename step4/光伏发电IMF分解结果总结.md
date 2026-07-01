# 光伏发电数据集 - IMF分解结果总结

> **文档说明**：本文档是对 `solar_decompose_imf.py` 脚本执行结果的详细分析总结。该脚本对光伏发电相似日数据集进行多种模态分解，得到各IMF分量与残差。如需重新生成分析结果，请运行对应的 Python 脚本。

## 分析概述

对光伏发电相似日数据集进行了多种模态分解分析。该方法使用经验模态分解（EMD）、集成经验模态分解（EEMD）、完全集成经验模态分解（CEEMDAN）和变分模态分解（VMD）等方法，将功率时间序列分解为多个本征模态函数（IMF）分量和残差项，用于后续预测建模。

**对应脚本**：`solar_decompose_imf.py`  
**输入数据**：`../data/step3/SolarPower/SolarPower_similar_days_*.csv`  
**输出目录**：`decomposed/`  
**公共工具模块**：`decompose_utils.py`

---

## 1. 方法说明

### 模态分解方法

#### 1.1 EMD (Empirical Mode Decomposition)
- **原理**：自适应地将信号分解为有限个本征模态函数（IMF）
- **特点**：无需预设基函数，适合非线性、非平稳信号
- **输出**：多个IMF分量 + 残差项

#### 1.2 EEMD (Ensemble Empirical Mode Decomposition)
- **原理**：在EMD基础上，通过添加白噪声并多次集成平均，减少模态混叠
- **参数**：
  - `trials`: 集成试验次数（默认100）
  - `noise_width`: 噪声宽度（默认0.2）
- **特点**：比EMD更稳定，减少端点效应和模态混叠

#### 1.3 CEEMDAN (Complete Ensemble EMD with Adaptive Noise)
- **原理**：EEMD的改进版本，使用自适应噪声，计算效率更高
- **参数**：
  - `trials`: 集成试验次数（默认100）
  - `noise_width`: 噪声宽度（默认0.2）
- **特点**：在保持EEMD稳定性的同时，减少计算量

#### 1.4 VMD (Variational Mode Decomposition)
- **原理**：基于变分原理，将信号分解为预设数量的模态分量
- **参数**：
  - `K`: 模态数（默认6）
  - `alpha`: 数据保真度平衡参数（默认2000）
  - `tau`: 噪声容忍度（默认0.0）
  - `tol`: 收敛容差（默认1e-7）
- **特点**：分解结果更稳定，各模态具有明确的频率特性

#### 1.5 Optimize VMD-CEEMDAN (优化VMD-CEEMDAN混合分解)
- **原理**：结合贝叶斯优化、VMD、多尺度排列熵(MPE)和CEEMDAN的智能混合分解方法
- **算法流程**：
  1. 贝叶斯优化自动选择最优VMD参数（K, alpha）
  2. VMD初步分解得到多个IMF分量
  3. 基于MPE多维度复杂度分析分类高/低复杂度IMF（自适应阈值方法）
  4. 对高复杂度IMF进行CEEMDAN二次分解
  5. 合并所有分量并计算合并残差
  6. 基于MPE值范围按频率相似性分组，形成IMF1、IMF2、...、IMFn
- **核心优势**：
  - 自适应参数优化，无需手动调参
  - 多级分解策略，结合多种方法的优点
  - 动态输出格式，根据信号特征自动确定IMF数量
  - 基于信号特征的智能参数范围选择
  - 考虑协方差结构的频率分组更准确
- **输出格式**：动态数量的IMF分量（IMF1, IMF2, ..., IMFn）和残差（RES）
- **详细说明**：参见 `optimizeDecompose/optimize_vmd_ceemdan.py`

### 实现细节

1. **数据预处理**：
   - 自动识别目标功率列（`SolarPower[kW]`）
   - 处理缺失值（以零替代）
   - 提取相似日期对应的特征数据

2. **分解执行**：
   - 对每个相似日数据集文件执行所有可用的分解方法
   - 自动检测已安装的分解库（PyEMD、pyvmd、skopt、sklearn等）
   - 支持方法：EMD、EEMD、CEEMDAN、VMD、optimize_vmd_ceemdan
   - 若某方法依赖缺失，将跳过该方法并记录日志

3. **结果保存**：
   - IMF分量和残差保存为CSV格式
   - 文件命名：`{dataset}_{method}_IMFs_{date}.csv`
   - 列名：`IMF1, IMF2, ..., IMFN, RES`

---

## 2. 参数配置

### 默认参数

- **输入目录**：`../data/step3/SolarPower/`
- **输出目录**：`decomposed/`
- **分解方法**：自动检测可用方法（EMD、EEMD、CEEMDAN、VMD、optimize_vmd_ceemdan）
- **EEMD/CEEMDAN参数**：
  - `trials`: 100（集成试验次数）
  - `noise_width`: 0.2（噪声宽度）
- **VMD参数**：
  - `K`: 6（模态数）
  - `alpha`: 2000（数据保真度平衡参数）
  - `tau`: 0.0（噪声容忍度）
  - `tol`: 1e-7（收敛容差）
- **Optimize VMD-CEEMDAN参数**：
  - `bayesian_n_calls`: 30（贝叶斯优化迭代次数）
  - `bayesian_n_random_starts`: 8（随机起始点数量）
  - `mpe_m`: 3（MPE嵌入维度）
  - `mpe_tau`: 1（MPE时间延迟）
  - `mpe_max_scale`: 10（MPE最大尺度）
  - `ceemdan_trials`: 100（CEEMDAN集成试验次数）
  - `ceemdan_noise_width`: 0.2（CEEMDAN噪声宽度）
  - `complexity_threshold`: None（复杂度阈值，自动计算）

### 依赖库

- **PyEMD**：用于EMD、EEMD、CEEMDAN分解（`pip install EMD-signal`）
- **vmdpy**：用于VMD分解（包含在项目中）
- **scikit-optimize**：用于贝叶斯优化（`pip install scikit-optimize`）
- **scikit-learn**：用于KMeans聚类和性能指标计算（`pip install scikit-learn`）
- **pyentrp**：用于排列熵计算（`pip install pyentrp`）
- **scipy**：用于统计计算（通常已安装）

---

## 3. 输出文件

所有输出文件保存在 `decomposed/` 目录下：

### IMF分解结果文件

每个相似日数据集对应每个分解方法生成一个CSV文件：
- `../data/step4/SolarPower/{method}/{date}/SolarPower_{method}_IMFs_{date}.csv`
  - **EMD/EEMD/CEEMDAN/VMD**：包含各IMF分量（IMF1, IMF2, ..., IMFN）和残差（RES）
  - **optimize_vmd_ceemdan**：包含动态数量的IMF分量（IMF1, IMF2, ..., IMFn）和残差（RES）

### 特征数据集文件

每个相似日数据集对应生成一个特征数据文件：
- `../data/step4/SolarPower/features/{date}/features_{date}.csv`
  - 包含相似日期对应的15分钟特征数据（用于后续建模）

### 日志文件

- `logs/solar_imf_decompose.log` - 详细的执行日志

---

## 4. 关键发现

### 分解效果

1. **多尺度特征提取**：通过IMF分解，能够将功率时间序列分解为不同频率和尺度的分量，便于后续分别建模。

2. **方法对比**：
   - **EMD**：计算速度快，但可能存在模态混叠问题
   - **EEMD**：通过集成平均减少模态混叠，结果更稳定
   - **CEEMDAN**：在EEMD基础上提高计算效率
   - **VMD**：分解结果最稳定，各模态频率特性明确

3. **残差项分析**：残差项通常包含趋势信息和低频分量，对长期预测有重要价值。

4. **周期性特征**：光伏发电的日周期性和季节性特征在不同IMF分量中体现明显。

### IMF分量特性

#### 传统分解方法（EMD/EEMD/CEEMDAN/VMD）：
- **高频IMF**（IMF1, IMF2）：包含噪声和短期波动，受云层变化影响
- **中频IMF**（IMF3, IMF4, IMF5）：包含主要功率变化模式，反映太阳辐射变化
- **低频IMF**（IMF6+）：包含长期趋势和季节性变化
- **残差（RES）**：包含长期趋势和极低频分量，反映整体功率水平

#### Optimize VMD-CEEMDAN方法：
- **IMF1**：最高频分量，包含噪声和最快速的波动
- **IMF2**：中高频分量，主要的功率变化模式
- **IMF3+**：较低频分量，包含趋势和周期性特征
- **残差（RES）**：合并后的残差，包含极低频和趋势信息
- **动态数量**：根据信号特征自动确定IMF数量，通常3-6个

---

## 5. 使用建议

### 参数调整建议

1. **EEMD/CEEMDAN参数**：
   - 增加 `trials` 可以提高稳定性，但会增加计算时间
   - 调整 `noise_width` 可以控制噪声强度

2. **VMD参数**：
   - 根据信号特性调整 `K`（模态数），通常6-10个模态较为合适
   - 调整 `alpha` 可以控制模态带宽，值越大模态越窄

3. **方法选择**：
   - 对于快速分解，使用EMD
   - 对于稳定性要求高，使用EEMD或CEEMDAN
   - 对于需要明确频率特性，使用VMD

### 后续应用

1. **预测建模**：对每个IMF分量分别建立预测模型，然后重构得到最终预测结果

2. **特征工程**：IMF分量可以作为额外的特征输入到机器学习模型中

3. **异常检测**：通过分析IMF分量的异常模式，可以识别功率异常

4. **周期性分析**：通过分析不同IMF分量，可以识别日周期、周周期等周期性特征

---

## 6. 运行说明

### 基本使用

使用以下命令运行光伏发电IMF分解：

```bash
python solar_decompose_imf.py
```

该脚本将：
1. 从 `../data/step3/SolarPower/` 目录读取相似日数据集文件
2. 自动检测可用的分解方法（EMD、EEMD、CEEMDAN、VMD）
3. 对每个相似日数据集执行分解
4. 在 `decomposed/` 目录下生成分解结果和特征数据

### 自定义参数

如需修改参数，可以编辑脚本中的 `main()` 函数调用：

```python
main(
    input_dir="../data/step3/SolarPower",  # 输入目录
    filtered_data_path=None,              # 5分钟特征数据路径（可选）
    methods=None,                          # 分解方法列表（None表示自动检测）
)
```

### 指定分解方法

```python
main(
    input_dir="../data/step3/SolarPower",
    methods=['EMD', 'CEEMDAN', 'VMD', 'optimize_vmd_ceemdan'],  # 包含优化方法
)
```

### 对应脚本

本分析结果由 `solar_decompose_imf.py` 脚本生成，该脚本调用 `decompose_utils.py` 中的公共函数进行分解。

---

## 7. 技术细节

### 算法复杂度

- **EMD**：O(N log N)，其中N为序列长度
- **EEMD**：O(T × N log N)，其中T为试验次数
- **CEEMDAN**：O(T × N log N)，但常数项更小
- **VMD**：O(K × N × I)，其中K为模态数，I为迭代次数
- **Optimize VMD-CEEMDAN**：O(B × K × N × I + MPE × S × N + CEEMDAN)，其中B为贝叶斯优化迭代次数，S为MPE尺度数

### 优化措施

1. **缓存机制**：15分钟特征数据加载后缓存，避免重复读取
2. **智能参数选择**：基于信号长度和复杂度的自适应参数范围选择
3. **并行处理**：可以并行处理多个文件（需要手动实现）
4. **内存管理**：大文件处理时注意内存使用
5. **容错处理**：分解失败时自动跳过并记录日志

### 依赖库

- `pandas`: 数据处理
- `numpy`: 数值计算
- `matplotlib`: 可视化和中文显示
- `PyEMD`: EMD/EEMD/CEEMDAN分解（可选）
- `scikit-learn`: 性能指标计算
- `scipy`: 统计计算

---

## 8. 注意事项

1. **依赖安装**：确保已安装所需的分解库（PyEMD、pyvmd）

2. **数据准备**：确保已运行 `solar_similar_day_selection.py` 生成相似日数据集

3. **计算时间**：EEMD和CEEMDAN需要较长的计算时间，建议在后台运行

4. **内存使用**：对于大文件，分解过程可能占用较多内存

5. **结果验证**：建议检查分解结果的完整性，确保所有IMF分量和残差之和等于原始信号

6. **模态数量**：不同分解方法可能产生不同数量的IMF，optimize_vmd_ceemdan方法根据信号特征动态确定

7. **性能评估**：可视化结果包含MAE、MSE、RMSE、NRMSE、相关系数和R²等指标

8. **15分钟数据**：系统已更新为使用15分钟分辨率的数据，更适合中长期预测

---

## 9. 文件结构示例

```
decomposed/
├── emd/
│   └── SolarPower/
│       └── 2019-08-25/
│           └── SolarPower_emd_IMFs_2019-08-25.csv
├── eemd/
│   └── SolarPower/
│       └── 2019-08-25/
│           └── SolarPower_eemd_IMFs_2019-08-25.csv
├── ceemdan/
│   └── SolarPower/
│       └── 2019-08-25/
│           └── SolarPower_ceemdan_IMFs_2019-08-25.csv
├── vmd/
│   └── SolarPower/
│       └── 2019-08-25/
│           └── SolarPower_vmd_IMFs_2019-08-25.csv
└── features/
    └── SolarPower/
        └── 2019-08-25/
            └── SolarPower_features_2019-08-25.csv
```

