# -*- coding: utf-8 -*-
"""
风力发电数据集IMF分解模块

对风力发电相似日数据集进行多种模态分解（EMD、EEMD、CEEMDAN、VMD、optimize_vmd_ceemdan），
得到各IMF分量与残差，用于后续预测建模。

支持的方法：
- EMD: 经验模态分解
- EEMD: 集成经验模态分解
- CEEMDAN: 完全集成经验模态分解与自适应噪声
- VMD: 变分模态分解
- optimize_vmd_ceemdan: 优化VMD+CEEMDAN混合分解（输出4个分量：高频、中频、低频、残差）
"""
import os
import glob
import pandas as pd
from decompose_utils import (
    setup_logger,
    ensure_dir,
    process_file
)


def main(
        input_dir: str = "../data/step3/WindPower",
        output_dir: str = "../data/step4/WindPower",
        filtered_data_path: str = None,
        methods: list = None,
        log_file: str = None
) -> None:
    """
    主函数：风力发电数据集IMF分解流程
    
    参数:
    - input_dir: 相似日数据集目录（包含 WindPower_similar_days_*.csv 文件）
    - output_dir: 输出目录（默认：'decomposed'）
    - filtered_data_path: 15分钟特征数据文件路径（可选，用于提取特征数据）
    - methods: 要执行的分解方法列表，如 ['EMD', 'EEMD', 'CEEMDAN', 'VMD', 'optimize_vmd_ceemdan']。
              如果为None，默认使用 ['EMD', 'EEMD', 'CEEMDAN', 'VMD']。
              注意：'optimize_vmd_ceemdan' 方法需要较长时间（包含贝叶斯优化），建议单独运行。
    - log_file: 日志文件路径（可选）
    
    示例:
        # 使用默认方法
        main()
        
        # 只使用优化VMD+CEEMDAN方法
        main(methods=['optimize_vmd_ceemdan'])
        
        # 使用多个方法
        main(methods=['VMD', 'optimize_vmd_ceemdan'])
    """
    print("=" * 60)
    print("Wind Power Dataset - IMF Decomposition")
    print("=" * 60)

    # 设置日志
    if log_file is None:
        log_path = os.path.join(output_dir, 'logs')
        ensure_dir(log_path)
        log_file = os.path.join(log_path, 'wind_imf_decompose.log')
    logger = setup_logger(level='INFO', log_file=log_file)
    logger.info(f"日志已保存到: {log_file}")

    # 扫描相似日数据集文件
    pattern = os.path.join(input_dir, 'WindPower_similar_days_*.csv')
    files = glob.glob(pattern)

    if not files:
        logger.warning(f'未找到风力发电相似日数据集文件（请先运行 wind_similar_day_selection.py 生成）')
        logger.warning(f'搜索路径: {pattern}')
        return

    # 配置默认执行的方法
    if methods is None:
        methods = ['EMD', 'EEMD', 'CEEMDAN', 'VMD', 'OPTIMIZE_VMD_CEEMDAN']

    logger.info(f"待处理文件数: {len(files)} | 方法: {methods}")

    # 处理每个文件
    for i, f in enumerate(sorted(files)):
        logger.info(f"[{i + 1}/{len(files)}] {f}")
        process_file(f, 'WindPower', methods, logger, output_dir, filtered_data_path)

    logger.info('风力发电 IMF 分解完成')
    print("\n[SUCCESS] Wind power IMF decomposition completed!")


if __name__ == '__main__':
    try:
        main(
            input_dir="../data/step3/WindPower",
            output_dir="../data/step4/WindPower",  # 输出目录
            filtered_data_path=None,  # 将自动从默认路径加载
            methods=['VMD', 'CEEMDAN', 'OPTIMIZE_VMD_CEEMDAN'],  # 值为 None 时自动检测可用方法
        )
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback

        traceback.print_exc()
