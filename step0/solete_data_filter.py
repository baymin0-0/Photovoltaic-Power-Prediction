# -*- coding: utf-8 -*-
"""
通用时间序列重采样与时段过滤工具（适用于光伏/风电等任意时间序列CSV）

核心能力：
- 读取CSV并标准化时间戳列；
- 可选：批量将非数值列尝试转换为数值并按策略处理；
- 可选：按给定频率进行重采样与聚合（merge_rule 可自定义各列聚合函数）；
- 可选：按多个日内时间窗口过滤有效时段（例如日间 05:00:00~20:00:00）；
- 可选：按星期/日期范围过滤；
- 可选：缺失值填充（线性/时间/前向/后向/常数/均值/中位/众数/多项式/样条等）；
- 可选：导出为单表或按“日”拆分为多文件；
- 可选：批处理多个输入文件；
- 提供命令行参数（argparse）便于直接从终端调用。

示例：
python timeseries_resample_filter.py \
  --input SOLETE_SolarPower_5min_Filtered.csv \
  --output SOLETE_SolarPower_5min_Filtered_daytime.csv \
  --timestamp_col timestamp \
  --interval 5min \
  --time_windows 05:00:00-20:00:00 \
  --merge_rule mean \
  --split_by_day false \
  --fill_missing true --fill_method linear

备注：
- 若希望对所有数值列统一聚合，可使用 --merge_rule mean 或 sum 等快捷值；
- 若希望对不同列使用不同聚合函数，可提供JSON字符串，如：
  --merge_rule_json '{"SolarPower[kW]":"sum","GHI[kW1m2]":"mean"}'
- 缺失值填充方法支持：
  none/linear/time/ffill/bfill/constant/mean/median/mode/polynomial/spline/cubic/cubic_spline/lagrange/newton/b_spline
  其中 lagrange/newton/b_spline 将近似映射到 polynomial/spline；可通过 --poly_order 指定阶数（默认3）。
"""
import json
import logging
import argparse
import numpy as np
import pandas as pd
from typing import Dict, Iterable, List, Optional, Tuple


def _setup_logger(level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """初始化日志器，支持控制台与可选文件输出。"""
    logger = logging.getLogger('ts_resample_filter')
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def _parse_time_windows(windows: Iterable[str]) -> List[Tuple[str, str]]:
    """将类似 ["05:00:00-20:00:00", "08:00:00-12:00:00"] 的字符串解析为区间元组列表。"""
    parsed: List[Tuple[str, str]] = []
    for w in windows or []:
        if not w:
            continue
        if "-" not in w:
            raise ValueError(f"非法时间窗口: {w}，应为 HH:MM:SS-HH:MM:SS")
        start, end = w.split("-", 1)
        parsed.append((start.strip(), end.strip()))
    return parsed


def _build_merge_rule(df: pd.DataFrame, merge_rule: Optional[str], merge_rule_json: Optional[str]) -> Optional[
    Dict[str, str]]:
    """
    根据参数生成聚合规则：
    - 若 merge_rule_json 提供，优先解析为字典；
    - 若 merge_rule 提供（如 'mean'/'sum'），则对数值列统一使用该函数；
    - 否则返回 None（不进行重采样）。
    """
    if merge_rule_json:
        try:
            rule = json.loads(merge_rule_json)
            if not isinstance(rule, dict):
                raise ValueError("merge_rule_json 必须是JSON对象字符串")
            return rule
        except json.JSONDecodeError as e:
            raise ValueError(f"merge_rule_json 解析失败: {e}")
    if merge_rule:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return None
        return {c: merge_rule for c in num_cols}
    return None


def _ensure_numeric(df: pd.DataFrame, timestamp_col: str, convert_to_numeric: bool, drop_non_numeric: bool,
                    verbose: bool = True,
                    logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    """将非数值列尽量转换为数值；若缺失率超过50%可按策略删除该列。排除时间戳列。"""
    candidate_cols = [c for c in df.columns if c != timestamp_col and not pd.api.types.is_numeric_dtype(df[c])]
    cols_to_drop: List[str] = []
    for col in candidate_cols:
        if not convert_to_numeric:
            if drop_non_numeric:
                if verbose and logger:
                    logger.info(f"列 '{col}' 不是数值类型，将被删除")
                cols_to_drop.append(col)
            continue
        # 尝试转换
        prev_dtype = str(df[col].dtype)
        df[col] = pd.to_numeric(df[col], errors='coerce')
        missing_ratio = float(df[col].isna().sum()) / float(len(df)) if len(df) else 0.0
        if verbose and logger:
            logger.info(f"列 '{col}' 从类型 {prev_dtype} 转为数值，缺失率 {missing_ratio:.2%}")
        if missing_ratio > 0.5 and drop_non_numeric:
            if verbose and logger:
                logger.warning(f"列 '{col}' 缺失率过高，删除")
            cols_to_drop.append(col)
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    return df


def _filter_by_time_windows(df: pd.DataFrame, timestamp_col: str, windows: List[Tuple[str, str]]) -> pd.DataFrame:
    """按多个日内时间窗口过滤数据（窗口之间求并集）。"""
    if not windows:
        return df
    series_time = df[timestamp_col].dt.strftime('%H:%M:%S')
    mask = False
    for start, end in windows:
        mask = mask | series_time.between(start, end)
    return df[mask].copy()


def _filter_by_weekday(df: pd.DataFrame, timestamp_col: str, weekdays: Optional[List[int]]) -> pd.DataFrame:
    """按星期几过滤（0=Monday ... 6=Sunday）。"""
    if not weekdays:
        return df
    return df[df[timestamp_col].dt.weekday.isin(weekdays)].copy()


def _filter_by_date_range(df: pd.DataFrame, timestamp_col: str, start_date: Optional[str],
                          end_date: Optional[str]) -> pd.DataFrame:
    """按日期范围过滤（闭区间）。"""
    if start_date:
        df = df[df[timestamp_col] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df[timestamp_col] <= pd.to_datetime(end_date)]
    return df


def _fill_missing_values(
        df: pd.DataFrame,
        timestamp_col: str,
        method: str,
        fill_value: Optional[float] = None,
        poly_order: int = 3,
        axis: int = 0,
        verbose: bool = True,
        logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    缺失值填充：支持 pandas.interpolate 及常见统计填充。
    支持的方法：
    - none: 不填充
    - linear: 线性插值
    - time: 时间插值（需时间索引）
    - ffill/bfill: 前向/后向填充
    - constant: 指定常数填充（需 fill_value）
    - mean/median/mode: 均值/中位/众数填充
    - polynomial: 多项式插值（使用 pandas interpolate polynomial，需 poly_order）
    - spline: 样条插值（使用 pandas interpolate spline，需 poly_order）
    - cubic/cubic_spline: 三次多项式/三次样条（polynomial/spline 的 order=3 便捷别名）
    - lagrange/newton/b_spline: 近似映射到 polynomial/spline，并使用 poly_order 指定阶数
    """
    method = (method or 'none').lower()
    if method in ('none', 'false'):
        if verbose and logger:
            logger.info("缺失值填充未启用 (fill_missing=false 或 method=none)")
        return df

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        if verbose and logger:
            logger.info("不存在数值列，跳过缺失值填充")
        return df

    reset_index_after = False
    if method in ('time', 'polynomial', 'spline', 'cubic', 'cubic_spline', 'lagrange', 'newton', 'b_spline'):
        if not isinstance(df.index, pd.DatetimeIndex):
            if verbose and logger:
                logger.info("设置 DatetimeIndex 以便进行按时间/样条插值")
            df = df.set_index(pd.to_datetime(df[timestamp_col]))
            reset_index_after = True

    if method == 'cubic':
        method = 'polynomial'
        poly_order = 3
    elif method == 'cubic_spline':
        method = 'spline'
        poly_order = 3
    elif method == 'lagrange':
        method = 'polynomial'
    elif method == 'newton':
        method = 'polynomial'
    elif method == 'b_spline':
        method = 'spline'

    if verbose and logger:
        logger.info(f"执行缺失值填充: method={method}, poly_order={poly_order}, fill_value={fill_value}")

    if method in ('linear', 'time'):
        df[num_cols] = df[num_cols].interpolate(method=method, axis=axis, limit_direction='both')
    elif method in ('ffill', 'bfill'):
        df[num_cols] = df[num_cols].fillna(method=method)
    elif method == 'constant':
        if fill_value is None:
            raise ValueError('constant 填充需要提供 --fill_value')
        df[num_cols] = df[num_cols].fillna(fill_value)
    elif method == 'mean':
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    elif method == 'median':
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    elif method == 'mode':
        mode_vals = df[num_cols].mode().iloc[0]
        df[num_cols] = df[num_cols].fillna(mode_vals)
    elif method in ('polynomial', 'spline'):
        df[num_cols] = df[num_cols].interpolate(method=method, order=poly_order, axis=axis, limit_direction='both')
    else:
        raise ValueError(f"不支持的填充方法: {method}")

    if reset_index_after:
        df = df.reset_index(drop=True)
    if verbose and logger:
        total_missing = int(df[num_cols].isna().sum().sum())
        logger.info(f"缺失值填充完成，当前数值列缺失总数: {total_missing}")
    return df


def preprocess_timeseries(
        input_path: str,
        output_path: Optional[str] = None,
        timestamp_col: str = 'timestamp',
        interval: Optional[str] = None,
        merge_rule: Optional[str] = None,
        merge_rule_json: Optional[str] = None,
        time_windows: Optional[List[str]] = None,
        weekdays: Optional[List[int]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        convert_to_numeric: bool = True,
        drop_non_numeric: bool = True,
        split_by_day: bool = False,
        min_samples_per_day: int = 0,
        fill_missing: bool = False,
        fill_method: str = 'none',
        fill_value: Optional[float] = None,
        poly_order: int = 3,
        logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    对单个CSV执行重采样/过滤/清洗，并保存结果。

    Parameters
    ----------
    input_path : str
        输入CSV路径。
    output_path : Optional[str]
        输出CSV路径；若为None则覆盖原文件。
    timestamp_col : str
        时间戳列名。
    interval : Optional[str]
        重采样频率（如 '5min'/'15min'），None表示不重采样。
    merge_rule : Optional[str]
        对数值列统一使用的聚合函数名（如 'mean','sum','max','min'）。
    merge_rule_json : Optional[str]
        指定列到聚合函数的JSON映射，优先于 merge_rule。
    time_windows : Optional[List[str]]
        多个时间窗口，形如 ["05:00:00-20:00:00", "08:00:00-12:00:00"]。
    weekdays : Optional[List[int]]
        需要保留的星期（0=Mon ... 6=Sun）。
    start_date : Optional[str]
        过滤起始日期（含）。
    end_date : Optional[str]
        过滤结束日期（含）。
    convert_to_numeric : bool
        是否将非数值列尝试转换为数值。
    drop_non_numeric : bool
        转换为数值后缺失率>50%时是否删除该列。
    split_by_day : bool
        是否按“日期”拆分为多个CSV（以 output_path 为前缀目录）。
    min_samples_per_day : int
        拆分导出时，每日最少样本数限制（不足则跳过该日）。
    fill_missing : bool
        是否开启缺失值填充。
    fill_method : str
        缺失值填充方法（详见文件头部支持列表）。
    fill_value : Optional[float]
        当 fill_method=constant 时使用的常数值。
    poly_order : int
        多项式/样条插值的阶数，默认3。
    """
    logger = logger or _setup_logger()
    logger.info(f"读取输入: {input_path}")
    df = pd.read_csv(input_path)
    logger.info(f"读取完成，形状: {df.shape}")

    # 标准化时间戳
    df[timestamp_col] = pd.to_datetime(df[timestamp_col])
    logger.info(f"时间戳列 '{timestamp_col}' 已标准化为 datetime")

    # 数值转换（排除时间戳列）
    df = _ensure_numeric(df, timestamp_col=timestamp_col, convert_to_numeric=convert_to_numeric,
                         drop_non_numeric=drop_non_numeric, logger=logger)

    # 日期范围/星期过滤
    before = len(df)
    df = _filter_by_date_range(df, timestamp_col, start_date, end_date)
    if start_date or end_date:
        logger.info(f"按日期范围过滤: {start_date} ~ {end_date}，行数 {before} -> {len(df)}")
    before = len(df)
    df = _filter_by_weekday(df, timestamp_col, weekdays)
    if weekdays:
        logger.info(f"按星期过滤: {weekdays}，行数 {before} -> {len(df)}")

    # 重采样
    rule_dict = _build_merge_rule(df, merge_rule=merge_rule, merge_rule_json=merge_rule_json)
    if interval and rule_dict:
        before = len(df)
        df = df.set_index(timestamp_col).resample(interval).agg(rule_dict).reset_index()
        logger.info(f"重采样: interval={interval}, 聚合列={len(rule_dict)}，行数 {before} -> {len(df)}")
    else:
        logger.info("未启用重采样（缺少 interval 或 merge_rule）")

    # 日内窗口过滤
    windows = _parse_time_windows(time_windows or [])
    if windows:
        before = len(df)
        df = _filter_by_time_windows(df, timestamp_col, windows)
        logger.info(f"按时间窗口过滤: {windows}，行数 {before} -> {len(df)}")
    else:
        logger.info("未配置日内时间窗口过滤")

    # 缺失值填充（可选）
    if fill_missing:
        df = _fill_missing_values(
            df=df,
            timestamp_col=timestamp_col,
            method=fill_method,
            fill_value=fill_value,
            poly_order=poly_order,
            axis=0,
            verbose=True,
            logger=logger,
        )
    else:
        logger.info("未启用缺失值填充")

    # 输出
    if not split_by_day:
        if output_path is None:
            output_path = input_path
        df.to_csv(output_path, index=False)
        logger.info(f"已写出文件: {output_path}，形状: {df.shape}")
        return df

    # 按日拆分导出
    df['date'] = df[timestamp_col].dt.date
    out_dir = output_path if output_path else (input_path + "_by_day")
    import os
    os.makedirs(out_dir, exist_ok=True)
    files = 0
    for d, g in df.groupby('date'):
        if len(g) < min_samples_per_day:
            continue
        out_file = f"{out_dir}/{d}.csv"
        g.drop(columns=['date']).to_csv(out_file, index=False)
        files += 1
    logger.info(f"按日拆分已完成，输出目录: {out_dir}，文件数: {files}")
    return df


def preprocess_batch(
        inputs: List[str],
        output_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs,
) -> List[pd.DataFrame]:
    """批处理多个输入文件。"""
    logger = logger or _setup_logger()
    results = []
    for path in inputs:
        out_path = None
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, path.rsplit('/', 1)[-1].rsplit('\\', 1)[-1])
        logger.info(f"开始处理文件: {path}")
        df = preprocess_timeseries(path, output_path=out_path, logger=logger, **kwargs)
        results.append(df)
    logger.info("批处理完成")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='通用时间序列重采样与时段过滤工具')
    p.add_argument('--input', nargs='+', required=True, help='输入CSV路径（可多个）')
    p.add_argument('--output', required=True, help='输出CSV路径（单文件时生效）；或拆分导出时的目录')
    p.add_argument('--interval', required=True, help="重采样频率，如 '5min'/'15min'；为空表示不重采样")
    p.add_argument('--time_windows', required=True, nargs='*',
                   help="多个时间窗口，如 05:00:00-20:00:00 08:00:00-12:00:00")
    p.add_argument('--timestamp_col', default='timestamp', help='时间戳列名，默认 timestamp')
    p.add_argument('--merge_rule', default='mean', help="统一数值列聚合函数，如 'mean'/'sum' 等")
    p.add_argument('--merge_rule_json', default=None, help='列->聚合函数 的JSON字符串映射')
    p.add_argument('--weekdays', nargs='*', type=int, default=None, help='需要保留的星期（0=Mon ... 6=Sun）')
    p.add_argument('--start_date', default=None, help='起始日期（含），格式YYYY-MM-DD')
    p.add_argument('--end_date', default=None, help='结束日期（含），格式YYYY-MM-DD')
    p.add_argument('--convert_to_numeric', type=lambda x: str(x).lower() == 'true', default=True,
                   help='是否将非数值列转为数值')
    p.add_argument('--drop_non_numeric', type=lambda x: str(x).lower() == 'true', default=True,
                   help='非数值/高缺失列是否删除')
    p.add_argument('--split_by_day', type=lambda x: str(x).lower() == 'true', default=False, help='是否按日拆分导出')
    p.add_argument('--min_samples_per_day', type=int, default=0, help='按日导出时的最小样本数限制')
    # 缺失值填充相关参数
    p.add_argument('--fill_missing', type=lambda x: str(x).lower() == 'true', default=False, help='是否开启缺失值填充')
    p.add_argument('--fill_method', default='none',
                   help='缺失值填充方法：none/linear/time/ffill/bfill/constant/mean/median/mode/polynomial/spline/cubic/cubic_spline/lagrange/newton/b_spline')
    p.add_argument('--fill_value', type=float, default=None, help='当 fill_method=constant 时用于填充的常数值')
    p.add_argument('--poly_order', type=int, default=3, help='多项式/样条插值的阶数（默认3）')
    # 日志相关
    p.add_argument('--log_level', default='INFO', help='日志级别：DEBUG/INFO/WARNING/ERROR')
    p.add_argument('--log_file', default=None, help='日志文件路径（可选）')
    p.add_argument('--batch_output_dir', default=None, help='批处理时的统一输出目录')
    return p


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    logger = _setup_logger(level=args.log_level, log_file=args.log_file)
    if len(args.input) == 1:
        preprocess_timeseries(
            input_path=args.input[0],
            output_path=args.output,
            timestamp_col=args.timestamp_col,
            interval=args.interval,
            merge_rule=args.merge_rule,
            merge_rule_json=args.merge_rule_json,
            time_windows=args.time_windows,
            weekdays=args.weekdays,
            start_date=args.start_date,
            end_date=args.end_date,
            convert_to_numeric=args.convert_to_numeric,
            drop_non_numeric=args.drop_non_numeric,
            split_by_day=args.split_by_day,
            min_samples_per_day=args.min_samples_per_day,
            fill_missing=args.fill_missing,
            fill_method=args.fill_method,
            fill_value=args.fill_value,
            poly_order=args.poly_order,
            logger=logger,
        )
    else:
        preprocess_batch(
            inputs=args.input,
            output_dir=args.batch_output_dir,
            timestamp_col=args.timestamp_col,
            interval=args.interval,
            merge_rule=args.merge_rule,
            merge_rule_json=args.merge_rule_json,
            time_windows=args.time_windows,
            weekdays=args.weekdays,
            start_date=args.start_date,
            end_date=args.end_date,
            convert_to_numeric=args.convert_to_numeric,
            drop_non_numeric=args.drop_non_numeric,
            split_by_day=args.split_by_day,
            min_samples_per_day=args.min_samples_per_day,
            fill_missing=args.fill_missing,
            fill_method=args.fill_method,
            fill_value=args.fill_value,
            poly_order=args.poly_order,
            logger=logger,
        )


if __name__ == '__main__':
    main()
