# -*- coding: utf-8 -*-
# @Time    : 2025/7/30 17:28
# @Author  : Jenkins
# @File    : errors.py
# @Software: PyCharm
# -*- coding: utf-8 -*-
import sys
from config import logger


def error_msg(key: str) -> None:
    VALID_RESOLUTIONS = ['1sec', '1min', '5min', '60min']
    """
    统一错误处理函数，打印错误信息并终止程序
    """
    error_messages = {
        "missing_SOLETE_datafile": (
            "ERROR: SOLETE数据集未找到\n"
            "修复方法：\n"
            "1. 从 https://doi.org/10.11583/DTU.17040767.v3 下载数据集\n"
            "2. 解压到与脚本相同目录\n"
            "3. 确保文件名正确（支持分辨率：1sec, 1min, 5min, 60min）"
        ),
        "resolution": (
            "ERROR: 选择的分辨率不支持\n"
            "修复方法：\n"
            "1. 在Control_Var中设置resolution为以下值之一：\n"
            f"   {VALID_RESOLUTIONS}"
        ),
        "missing_expanded_SOLETE": (
            "ERROR: 扩展后的SOLETE数据集未找到\n"
            "修复方法：\n"
            "1. 将Control_Var['SOLETE_builvsimport']设为'Build'\n"
            "2. 将Control_Var['SOLETE_save']设为True\n"
            "3. 运行一次生成扩展数据集后再切换为'Import'"
        ),
        "missing_feature_expanded_SOLETE": (
            "ERROR: 扩展数据集缺少所需特征\n"
            "修复方法：\n"
            "1. 按'missing_expanded_SOLETE'的步骤重新生成扩展数据集\n"
            "2. 确保生成时包含所需特征"
        )
    }

    if key in error_messages:
        logger.error(error_messages[key])
    else:
        logger.error(f"ERROR: 未知错误 ({key})")

    sys.exit(1)
