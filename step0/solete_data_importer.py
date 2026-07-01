# -*- coding: utf-8 -*-
# @Time    : 2025/7/30 17:30
# @Author  : Jenkins
# @File    : data_importer.py
# @Software: PyCharm
# -*- coding: utf-8 -*-
import pandas as pd
import sys
from typing import Dict, Any, Tuple
from config import logger, VALID_RESOLUTIONS, SOLETE_FILE_TEMPLATE, EXPANDED_FILE_TEMPLATE
from errors import error_msg
# 使用新的独立数据扩展模块
from solete_data_expander import expand_solete_dataset as ExpandSOLETE


def import_PV_WT_data() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    导入光伏(PV)和风力涡轮机(WT)的配置信息
    """
    # PV配置
    pv_info = {
        "type": "Poly-cristaline",
        "az": 60,  # 方位角(度)
        "estc": 1000,  # 标准测试条件辐照度(W/m²)
        "tstc": 25,  # 标准测试条件温度(℃)
        "pmp_stc": [165, 125],  # 标准测试条件最大功率(W)
        "ganma_mp": [-0.478 / 100, -0.45 / 100],  # 功率温度系数(1/K)
        "ns": [18, 6],  # 串联电池数
        "np": [2, 2],  # 并联组串数
        "a": [-3.56, -3.56],  # 温度模型参数
        "b": [-0.0750, -0.0750],  # 温度模型参数
        "d_t": [3, 3],  # 模块-电池温度差
        "eff_p": [
            [0, 250, 400, 450, 500, 600, 650, 750, 825, 1000, 1200, 1600, 2000, 3000, 4000, 6000, 8000, 10000],
            [0, 250, 400, 450, 500, 600, 650, 750, 825, 1000, 1200, 1600, 2000, 3000, 4000, 6000, 8000, 10000]
        ],
        "eff_%": [
            [0, 85.5, 90.2, 90.9, 91.8, 92, 92.3, 94, 94.4, 94.8, 95.6, 96, 97.3, 97.7, 98, 98.1, 98.05, 98],
            [0, 85.5, 90.2, 90.9, 91.8, 92, 92.3, 94, 94.4, 94.8, 95.6, 96, 97.3, 97.7, 98, 98.1, 98.05, 98]
        ],
        "index": ['A', 'B'],
        "l": 10,  # 阵列特征长度(m)
        "w": 1.5,  # 阵列宽度(m)
        "d": 0.1,  # 阵列厚度(m)
        "k_r": 350,  # 导热系数(W/(m*K))
    }

    # WT配置
    wt_info = {
        "type": "Asynchronous",
        "mode": "Passive, downwind vaning",
        "pn": 11,  # 额定功率(kW)
        "vn": 400,  # 额定电压(V)
        "cws": [3.5, 6, 8, 10, 10.5, 11, 12, 13, 13.4, 14, 16, 18, 20, 22, 24, 25],  # 风速(m/s)
        "cp": [0, 5, 8.5, 10.9, 11.2, 11.3, 11.2, 10.5, 10.5, 10, 8.8, 8.7, 8, 7.3, 6.6, 6.3],  # 功率(kW)
        "cin": 3.5,  # 切入风速(m/s)
        "cout": 25,  # 切出风速(m/s)
        "hh": 18,  # 轮毂高度(m)
        "d": 13,  # 直径(m)
        "sa": 137.7,  # 扫风面积(m²)
        "b": 2,  # 叶片数
    }

    return pv_info, wt_info


def import_SOLETE_data(control_var: Dict[str, Any], pv_info: Dict[str, Any], wt_info: Dict[str, Any]) -> pd.DataFrame:
    """
    导入或构建SOLETE数据集（根据配置）
    """
    logger.info("=== SOLETE数据集处理 ===")

    # 验证分辨率
    resolution = control_var['resolution']
    if resolution not in VALID_RESOLUTIONS:
        error_msg("resolution")

    # 定义文件名
    raw_filename = SOLETE_FILE_TEMPLATE.format(resolution=resolution)
    expanded_filename = EXPANDED_FILE_TEMPLATE.format(resolution=resolution)

    # 构建或导入数据集
    if control_var["SOLETE_builvsimport"] == 'Build':
        # 导入原始数据
        try:
            df = pd.read_hdf(raw_filename)
        except FileNotFoundError:
            error_msg("missing_SOLETE_datafile")

        logger.info(f"已导入原始SOLETE数据:")
        logger.info(f"  - 分辨率: {resolution}")
        control_var['OriginalFeatures'] = list(df.columns)

        # 扩展数据集
        ExpandSOLETE(df, pv_info, wt_info, control_var)

        # 保存扩展数据
        if control_var["SOLETE_save"]:
            df.to_hdf(expanded_filename, key='data', mode='w')
            logger.info(f"已保存扩展数据集至: {expanded_filename}")

    elif control_var["SOLETE_builvsimport"] == 'Import':
        # 导入扩展数据
        try:
            df = pd.read_hdf(expanded_filename)
        except FileNotFoundError:
            error_msg("missing_expanded_SOLETE")

        # 检查特征完整性
        required_features = control_var['PossibleFeatures']
        missing = [f for f in required_features if f not in df.columns]
        if missing:
            logger.error(f"缺失特征: {missing}")
            error_msg("missing_feature_expanded_SOLETE")

        # 删除不需要的特征
        drop_cols = [c for c in df.columns if c not in required_features]
        if drop_cols:
            df = df.drop(columns=drop_cols)
            logger.info(f"已删除无关特征: {drop_cols[:5]}...")  # 只显示前5个避免过长

        logger.info(f"已导入扩展SOLETE数据: {expanded_filename}")

    else:
        logger.error(f"无效的操作类型: {control_var['SOLETE_builvsimport']}")
        sys.exit(1)

    return df
