# -*- coding: utf-8 -*-
# @Time    : 2025/7/30 17:28
# @Author  : Jenkins
# @File    : config.py
# @Software: PyCharm
# -*- coding: utf-8 -*-
import sys
import warnings
import logging
import matplotlib.pyplot as plt
import pandas as pd

# 忽略警告信息
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)  # 提前声明pd相关警告

# 中文字体及显示设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# 日志配置（替代print，便于调试和控制输出）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)],
    encoding='utf-8'  # 明确指定UTF-8编码
)
logger = logging.getLogger(__name__)

# 常量定义（避免硬编码）
VALID_RESOLUTIONS = ['1sec', '1min', '5min', '60min']
SOLETE_FILE_TEMPLATE = 'SOLETE_Pombo_{resolution}.h5'
EXPANDED_FILE_TEMPLATE = 'SOLETE_Pombo_{resolution}_Expanded.h5'
MODEL_FILE_TEMPLATE = 'Trained_{ml_type}.{ext}'
RESULTS_FILE_TEMPLATE = 'Results_{ml_type}.h5'