# -*- coding: utf-8 -*-
"""
SOLETE数据集扩展模块
独立的数据扩展实现，用于扩展SOLETE_Pombo_5min.h5数据集

功能：
1. 应用King光伏性能模型计算Pac, Pdc, TempModule, TempCell
2. 数据清洗（异常值修正、零值平滑）
3. 可选的高级热力学模型（Rincon-Pombo模型）
4. 时间特征提取（HoursOfDay）
5. 统计特征计算（MeanPrevH, StdPrevH, MeanWindSpeedPrevH, StdWindSpeedPrevH）

使用方法：
    from solete_data_expander import expand_solete_dataset
    
    expand_solete_dataset(data, pv_info, wt_info, control_var)
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from CoolProp.HumidAirProp import HAPropsSI

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def expand_solete_dataset(
    data: pd.DataFrame,
    pv_info: Dict[str, Any],
    wt_info: Dict[str, Any],
    control_var: Dict[str, Any]
) -> None:
    """
    扩展SOLETE数据集（添加衍生特征）
    
    参数:
    -----
    data : pd.DataFrame
        包含原始数据的DataFrame，将在原地修改
    pv_info : Dict[str, Any]
        PV系统配置信息字典
    wt_info : Dict[str, Any]
        风力发电系统配置信息字典（当前未使用，保留用于未来扩展）
    control_var : Dict[str, Any]
        控制变量字典，必须包含以下键：
        - 'IntrinsicFeature': str, 内部特征名称（如'P_Solar[kW]'）
        - 'PossibleFeatures': List[str], 可能添加的特征列表
        - 'H': int, 滚动窗口大小（用于统计特征）
        - 'OriginalFeatures': List[str], 原始特征列表（可选，用于日志）
    
    返回:
    -----
    None
        数据在原DataFrame上直接修改
    
    示例:
    -----
    >>> control_var = {
    ...     'IntrinsicFeature': 'P_Solar[kW]',
    ...     'PossibleFeatures': ['Pac', 'Pdc', 'TempModule', 'TempCell', 'MeanPrevH', 'StdPrevH'],
    ...     'H': 12,
    ...     'OriginalFeatures': ['TEMPERATURE[degC]', 'P_Solar[kW]', ...]
    ... }
    >>> expand_solete_dataset(data, pv_info, wt_info, control_var)
    """

    logger.info("=" * 60)
    logger.info("开始扩展SOLETE数据集...")
    logger.info("=" * 60)

    # 1. 添加PV性能模型特征（King模型）
    logger.info("\n[步骤 1/5] 应用King光伏性能模型")
    pac, pdc, temp_module, temp_cell = calculate_pv_performance(data, pv_info)
    data['Pac'] = pac  # 交流电功率 (kW)
    data['Pdc'] = pdc  # 直流电功率 (kW)
    data['TempModule'] = temp_module  # 光伏组件温度 (℃)
    data['TempCell'] = temp_cell  # 光伏电池温度 (℃)
    logger.info("  ✓ 已添加: Pac, Pdc, TempModule, TempCell")

    # 2. 清洗功率数据
    logger.info("\n[步骤 2/5] 清洗功率数据")
    intrinsic_feat = control_var['IntrinsicFeature']
    
    # 修正异常值：如果Pac显著大于内部特征值，则使用Pac替代
    data[intrinsic_feat] = np.where(
        data['Pac'] >= 1.5 * data[intrinsic_feat],
        data['Pac'],
        data[intrinsic_feat]
    )
    
    # 平滑零值：将接近零的值设置为精确零
    data[intrinsic_feat] = np.where(data[intrinsic_feat] <= 0.001, 0, data[intrinsic_feat])
    data['Pac'] = np.where(data['Pac'] <= 0.001, 0, data['Pac'])
    logger.info(f"  ✓ 已清洗: {intrinsic_feat}, Pac")

    # 3. 添加高级热力学模型特征（可选）
    if 'TempModule_RP' in control_var['PossibleFeatures']:
        logger.info("\n[步骤 3/5] 应用Rincon-Pombo热力学模型")
        data['TempModule_RP'] = calculate_rincon_pombo_temperature(data, pv_info)
        logger.info("  ✓ 已添加: TempModule_RP")
    else:
        logger.info("\n[步骤 3/5] 跳过Rincon-Pombo热力学模型（未在PossibleFeatures中）")

    # 4. 添加时间特征（可选）
    new_features = []
    if 'HoursOfDay' in control_var['PossibleFeatures']:
        logger.info("\n[步骤 4/5] 添加时间特征")
        data['HoursOfDay'] = data.index.hour
        new_features.append('HoursOfDay')
        logger.info("  ✓ 已添加: HoursOfDay")

    # 5. 添加统计特征（可选）
    h = control_var.get('H', 12)  # 默认窗口大小为12（5分钟数据，12步=1小时）
    
    if any(col in control_var['PossibleFeatures'] for col in 
           ['MeanPrevH', 'StdPrevH', 'MeanWindSpeedPrevH', 'StdWindSpeedPrevH']):
        logger.info("\n[步骤 5/5] 添加统计特征")
        
        if 'MeanPrevH' in control_var['PossibleFeatures']:
            data['MeanPrevH'] = data[intrinsic_feat].rolling(window=h).mean()
            new_features.append('MeanPrevH')
            logger.info(f"  ✓ 已添加: MeanPrevH (窗口大小={h})")
        
        if 'StdPrevH' in control_var['PossibleFeatures']:
            data['StdPrevH'] = data[intrinsic_feat].rolling(window=h).std()
            new_features.append('StdPrevH')
            logger.info(f"  ✓ 已添加: StdPrevH (窗口大小={h})")
        
        if 'MeanWindSpeedPrevH' in control_var['PossibleFeatures']:
            data['MeanWindSpeedPrevH'] = data['WIND_SPEED[m1s]'].rolling(window=h).mean()
            new_features.append('MeanWindSpeedPrevH')
            logger.info(f"  ✓ 已添加: MeanWindSpeedPrevH (窗口大小={h})")
        
        if 'StdWindSpeedPrevH' in control_var['PossibleFeatures']:
            data['StdWindSpeedPrevH'] = data['WIND_SPEED[m1s]'].rolling(window=h).std()
            new_features.append('StdWindSpeedPrevH')
            logger.info(f"  ✓ 已添加: StdWindSpeedPrevH (窗口大小={h})")
        
        # 处理NaN值：滚动计算的前h-1行是NaN，使用后向填充
        data.fillna(method='bfill', inplace=True)
        logger.info("  ✓ 已处理NaN值（后向填充）")
    else:
        logger.info("\n[步骤 5/5] 跳过统计特征（未在PossibleFeatures中）")

    # 总结
    original_count = len(control_var.get('OriginalFeatures', []))
    final_count = len(data.columns)
    logger.info("\n" + "=" * 60)
    logger.info(f"扩展完成！")
    logger.info(f"  原始特征数: {original_count}")
    logger.info(f"  扩展后特征数: {final_count}")
    logger.info(f"  新增特征数: {final_count - original_count}")
    if new_features:
        logger.info(f"  新增特征列表: {', '.join(new_features)}")
    logger.info("=" * 60 + "\n")


def calculate_pv_performance(
    data: pd.DataFrame,
    pv_info: Dict[str, Any],
    col_irra: str = 'POA Irr[kW1m2]',
    col_temp: str = 'TEMPERATURE[degC]',
    col_wind: str = 'WIND_SPEED[m1s]'
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    基于King模型计算PV性能参数
    
    参数:
    -----
    data : pd.DataFrame
        包含气象数据的DataFrame
    pv_info : Dict[str, Any]
        PV系统配置信息，必须包含：
        - 'pmp_stc': 标准测试条件下的最大功率
        - 'ganma_mp': 最大功率温度系数
        - 'ns': 串联模块数
        - 'np': 并联模块数
        - 'a', 'b': 温度模型参数
        - 'd_t': 电池与组件温差系数
        - 'eff_p', 'eff_%': 逆变器效率曲线
        - 'index': PV组索引（如['A', 'B']）
        - 'estc': 标准测试条件辐照度
        - 'tstc': 标准测试条件温度
    col_irra : str
        辐照度列名，默认'POA Irr[kW1m2]'
    col_temp : str
        温度列名，默认'TEMPERATURE[degC]'
    col_wind : str
        风速列名，默认'WIND_SPEED[m1s]'
    
    返回:
    -----
    Tuple[pd.Series, pd.Series, pd.Series, pd.Series]
        (Pac, Pdc, TempModule, TempCell)
        - Pac: 交流电功率 (kW)
        - Pdc: 直流电功率 (kW)
        - TempModule: 组件温度 (℃)
        - TempCell: 电池温度 (℃)
    """
    # 构建PV参数DataFrame
    pv_params = pd.DataFrame({
        'pmp_stc': pv_info["pmp_stc"],
        'ganma_mp': pv_info['ganma_mp'],
        'ns': pv_info['ns'],
        'np': pv_info['np'],
        'a': pv_info['a'],
        'b': pv_info['b'],
        'd_t': pv_info['d_t'],
        'eff_p': pv_info['eff_p'],
        'eff_%': pv_info['eff_%'],
    }, index=pv_info["index"])

    # 计算最大效率
    pv_params['eff_max_%'] = [max(eff) for eff in pv_params['eff_%']]
    pv_params['eff_max_p'] = [max(p) for p in pv_params['eff_p']]

    # 初始化结果存储
    results = pd.DataFrame(index=data.index)

    # 逐组计算（A和B）
    for pv in pv_params.index:
        # 模块温度
        results[f'Tm_{pv}'] = data[col_temp] + data[col_irra] * 1000 * np.exp(
            pv_params.loc[pv, 'a'] + pv_params.loc[pv, 'b'] * data[col_wind]
        )
        # 电池温度
        results[f'Tc_{pv}'] = results[f'Tm_{pv}'] + data[col_irra] * 1000 / pv_info["estc"] * pv_params.loc[pv, 'd_t']

        # 面板最大功率
        results[f'Pmp_panel_{pv}'] = (
            data[col_irra] * 1000 / pv_info["estc"]
            * pv_params.loc[pv, 'pmp_stc']
            * (1 + pv_params.loc[pv, 'ganma_mp'] * (results[f'Tc_{pv}'] - pv_info["tstc"]))
        )

        # 阵列功率
        results[f'Pmp_array_{pv}'] = (
            pv_params.loc[pv, 'ns'] * pv_params.loc[pv, 'np'] * results[f'Pmp_panel_{pv}']
        )

        # 逆变器效率（插值）
        results[f'eff_inv_{pv}'] = np.interp(
            results[f'Pmp_array_{pv}'],
            pv_params.loc[pv, 'eff_p'],
            pv_params.loc[pv, 'eff_%']
        ) / 100

        # 交流功率（限幅）
        results[f'Pac_{pv}'] = pv_params.loc[pv, 'eff_max_%'] / 100 * results[f'Pmp_array_{pv}']
        results[f'Pac_{pv}'] = results[f'Pac_{pv}'].clip(upper=pv_params.loc[pv, 'eff_max_p'], lower=0)

    # 汇总结果（A和B组求和/平均）
    pac = results[['Pac_A', 'Pac_B']].sum(axis=1) / 1000  # 转换为kW
    pdc = results[['Pmp_array_A', 'Pmp_array_B']].sum(axis=1) / 1000
    temp_module = results[['Tm_A', 'Tm_B']].mean(axis=1)
    temp_cell = results[['Tc_A', 'Tc_B']].mean(axis=1)

    return pac, pdc, temp_module, temp_cell


def calculate_rincon_pombo_temperature(
    data: pd.DataFrame,
    pv_info: Dict[str, Any],
    verbose: int = 0
) -> pd.Series:
    """
    基于Rincon-Pombo热力学模型计算PV模块温度
    
    参数:
    -----
    data : pd.DataFrame
        包含气象数据的DataFrame
    pv_info : Dict[str, Any]
        PV系统配置信息，必须包含：
        - 'l': 长度 (m)
        - 'w': 宽度 (m)
        - 'd': 厚度 (m)
        - 'k_r': 导热系数
    verbose : int
        是否显示进度，默认0（不显示）
    
    返回:
    -----
    pd.Series
        PV模块温度 (℃)
    
    注意:
    -----
    此函数计算较慢，因为需要逐行调用CoolProp库计算热力学参数
    """
    if verbose:
        logger.info("应用Rincon-Pombo热力学模型（可能需要几分钟）")

    # 常量定义
    g = 9.81  # 重力加速度(m/s²)
    psi = 0.1  # 梯度限制因子
    grad_limiter = 5  # 最大温度梯度
    epsilon = 0.3  # 辐射发射率
    sb = 5.670374419e-8  # 斯特藩-玻尔兹曼常数
    reflectivity = 0.6  # 反射率
    transmittance = 0.1  # 透射率
    absorption = 1 - reflectivity - transmittance  # 吸收率
    ir_ratio = 0.53  # 红外光加热因子
    r_a = 285.9  # 干空气气体常数
    r_w = 461.5  # 水蒸气气体常数

    # 提取输入数据
    e_poa = data['POA Irr[kW1m2]'] * 1000  # 辐照度(W/m²)
    t_amb = 273.15 + data['TEMPERATURE[degC]']  # 环境温度(K)
    p = data['Pressure[mbar]'] * 100  # 压力(Pa)
    wind_speed = data['WIND_SPEED[m1s]']
    humidity = data['HUMIDITY[%]'].clip(upper=1.0)  # 湿度（确保≤1）

    # PV参数
    l = pv_info["l"]  # 长度(m)
    w = pv_info["w"]  # 宽度(m)
    a = l * w  # 面积(m²)
    d = pv_info["d"]  # 厚度(m)
    k_r = pv_info["k_r"]  # 导热系数

    # 初始化温度数组
    t_pv = np.full(len(data), t_amb.iloc[0])  # 初始温度
    grad_t = np.zeros(len(data))  # 温度梯度

    # 逐行计算（无法完全向量化，因为需要调用CoolProp）
    for i in range(len(data)):
        # 辐射项
        q_absorbed = e_poa.iloc[i] * a * ir_ratio * absorption
        q_epsilon = -epsilon * sb * a * (t_pv[i] ** 4 - t_amb.iloc[i] ** 4) if t_pv[i] >= t_amb.iloc[i] else 0

        # 空气热力学参数
        rho_a = p.iloc[i] / (r_a * t_amb.iloc[i])  # 干空气密度
        rho = rho_a * (1 + humidity.iloc[i]) / (1 + r_w / r_a * humidity.iloc[i])  # 混合密度

        # 调用CoolProp获取参数（无法完全向量化，保留循环）
        try:
            mu = HAPropsSI('mu', 'P', p.iloc[i], 'T', t_amb.iloc[i], 'R', humidity.iloc[i])
            cp = HAPropsSI('cp_ha', 'P', p.iloc[i], 'T', t_amb.iloc[i], 'R', humidity.iloc[i])
            k = HAPropsSI('k', 'P', p.iloc[i], 'T', t_amb.iloc[i], 'R', humidity.iloc[i])
        except Exception as e:
            logger.warning(f"第{i}行CoolProp计算失败，使用默认值: {e}")
            mu = 1.8e-5  # 默认动力粘度
            cp = 1005  # 默认比热容
            k = 0.025  # 默认热导率

        nu = mu / rho
        beta = 1 / t_amb.iloc[i]  # 热膨胀系数

        # 对流项（努塞尔数计算）
        re = rho * np.abs(wind_speed.iloc[i]) * l / mu if mu != 0 else 0
        pr = cp * mu / k if k != 0 else 0
        l_char = (2 * w + 2 * l) / 2  # 特征长度
        gr = g * beta * np.abs(t_pv[i] - t_amb.iloc[i]) * (l_char) ** 3 / (nu ** 2) if nu != 0 else 0
        ra = gr * pr

        # 努塞尔数（对流换热系数）
        if re < 1e3 and 1e4 < ra < 1e11:
            # 自然对流
            nu = 0.54 * ra ** 0.25 if ra < 1e7 else 0.15 * ra ** (1 / 3)
            h = nu * k / l
        else:
            # 强制对流（层流/湍流）
            x = np.linspace(0.01, l, 100)  # 离散点（避免x=0）
            rex = rho * np.abs(wind_speed.iloc[i]) * x / mu if mu != 0 else 0
            nux = np.where(
                rex <= 1e5,
                0.453 * rex ** 0.5 * pr ** (1 / 3),  # 层流
                0.0308 * rex ** 0.8 * pr ** (1 / 3)  # 湍流
            )
            hx = nux * k / x
            h = np.mean(hx)

        # 热阻计算
        h = max(h, 1e-16)  # 避免除零
        r = 1 / (h * a) + d / (k_r * a * 2)

        # 热平衡
        q_convection = h * a * (t_amb.iloc[i] - t_pv[i])
        q_total = q_absorbed + q_convection + q_epsilon
        t_pv[i] += q_total * r

        # 温度梯度限制
        if i > 0:
            grad_t[i] = t_pv[i] - t_pv[i - 1]
            if np.abs(grad_t[i]) > grad_limiter:
                t_pv[i] = t_pv[i - 1] + psi * grad_t[i]

        # 进度显示
        if verbose and i % 500 == 0:
            logger.info(f"  进度: {int(i / len(data) * 100)}%")

    # 转换为℃并返回
    return pd.Series(t_pv - 273.15, index=data.index)