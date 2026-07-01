import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_monthly_power_signals(year, month):
    """
    按天绘制data/step1目录下CSV文件中指定年月的光伏和风力功率信号图
    每一天生成一个子图文件，从00:15到24:00

    参数:
    year (int): 年份，例如 2019
    month (int): 月份，例如 8
    """
    # 文件路径
    data_dir = '../data/step1'
    solar_file = os.path.join(data_dir, 'SOLETE_SolarPower_15min.csv')
    wind_file = os.path.join(data_dir, 'SOLETE_WindPower_15min.csv')

    # 检查文件是否存在
    if not os.path.exists(solar_file):
        print(f"错误：找不到太阳能数据文件 {solar_file}")
        return
    if not os.path.exists(wind_file):
        print(f"错误：找不到风能数据文件 {wind_file}")
        return

    # 验证输入参数
    if not isinstance(year, int) or not isinstance(month, int):
        print("错误：年份和月份必须是整数")
        return
    if month < 1 or month > 12:
        print("错误：月份必须在1-12之间")
        return
    if year < 2000 or year > 2100:
        print("错误：年份范围无效")
        return

    try:
        # 读取太阳能数据
        print("正在读取太阳能数据...")
        solar_df = pd.read_csv(solar_file)
        solar_df['timestamp'] = pd.to_datetime(solar_df['timestamp'])

        # 读取风能数据
        print("正在读取风能数据...")
        wind_df = pd.read_csv(wind_file)
        wind_df['timestamp'] = pd.to_datetime(wind_df['timestamp'])

        # 计算指定月份的日期范围
        import calendar
        start_date = pd.Timestamp(f'{year}-{month:02d}-01')
        _, last_day = calendar.monthrange(year, month)
        end_date = pd.Timestamp(f'{year}-{month:02d}-{last_day}') + pd.Timedelta(days=1)

        print(f"数据时间范围：{solar_df['timestamp'].min()} 到 {solar_df['timestamp'].max()}")
        print(f"绘制 {year}年{month}月 数据：{start_date.date()} 到 {(end_date - pd.Timedelta(days=1)).date()}")

        # 筛选指定月份的数据
        solar_month = solar_df[(solar_df['timestamp'] >= start_date) &
                              (solar_df['timestamp'] < end_date)].copy()
        wind_month = wind_df[(wind_df['timestamp'] >= start_date) &
                            (wind_df['timestamp'] < end_date)].copy()

        print(f"太阳能数据点数：{len(solar_month)}")
        print(f"风能数据点数：{len(wind_month)}")

        if len(solar_month) == 0 and len(wind_month) == 0:
            print(f"警告：{year}年{month}月没有数据")
            return

        # 创建日期范围：该月的每一天
        date_range = pd.date_range(start=start_date.date(), end=(end_date - pd.Timedelta(days=1)).date(), freq='D')
        print(f"共需绘制 {len(date_range)} 天的图表")

        # 创建输出目录
        output_dir = f'../data/step1/plots_{year}_{month:02d}'
        os.makedirs(output_dir, exist_ok=True)

        # 为每一天生成图表（每天从00:15到24:00）
        for i, current_date in enumerate(date_range):
            print(f"正在处理第 {i + 1}/{len(date_range)} 天：{current_date.date()}")

            # 定义当天的时间范围：从00:15到24:00
            day_start = pd.Timestamp(f'{current_date.date()} 00:15:00')
            next_day_start = current_date + pd.Timedelta(days=1)
            day_end = pd.Timestamp(f'{next_day_start.date()} 00:00:00')

            # 筛选当天数据（从00:15到24:00）
            solar_day = solar_month[(solar_month['timestamp'] >= day_start) &
                                   (solar_month['timestamp'] < day_end)]
            wind_day = wind_month[(wind_month['timestamp'] >= day_start) &
                                 (wind_month['timestamp'] < day_end)]

            if len(solar_day) == 0 and len(wind_day) == 0:
                print(f"  跳过日期 {current_date.date()}：无数据")
                continue

            # 创建图形 - 调整为更大的尺寸以便看清细节
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

            # 绘制太阳能功率
            if len(solar_day) > 0:
                ax1.plot(solar_day['timestamp'], solar_day['SolarPower[kW]'],
                         color='orange', linewidth=2, label='太阳能功率')
                ax1.fill_between(solar_day['timestamp'], 0, solar_day['SolarPower[kW]'],
                                 color='orange', alpha=0.3)
            ax1.set_title(f'{current_date.date()} 太阳能功率信号 (00:15-24:00)', fontsize=16, fontweight='bold')
            ax1.set_ylabel('功率 (kW)', fontsize=14)
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=12)

            # 格式化x轴时间
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax1.xaxis.set_major_locator(mdates.HourLocator(interval=2))

            # 绘制风能功率
            if len(wind_day) > 0:
                ax2.plot(wind_day['timestamp'], wind_day['WindPower[kW]'],
                         color='blue', linewidth=2, label='风能功率')
                ax2.fill_between(wind_day['timestamp'], 0, wind_day['WindPower[kW]'],
                                 color='blue', alpha=0.3)
            ax2.set_title(f'{current_date.date()} 风能功率信号 (00:15-24:00)', fontsize=16, fontweight='bold')
            ax2.set_xlabel('时间 (小时)', fontsize=14)
            ax2.set_ylabel('功率 (kW)', fontsize=14)
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=12)

            # 格式化x轴时间
            ax2.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
            ax2.xaxis.set_major_locator(mdates.HourLocator(interval=2))

            # 设置x轴范围：从00:15到24:00
            ax1.set_xlim(day_start, day_end)
            ax2.set_xlim(day_start, day_end)

            # 调整布局
            plt.tight_layout()

            # 保存图像到data/step1目录
            output_file = os.path.join(output_dir, f'power_signals_{current_date.date()}.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"  图像已保存：{output_file}")

            # 关闭当前图形以释放内存
            plt.close(fig)

        print(f"\n所有图表生成完成！共生成 {len(date_range)} 个文件，保存在 {output_dir} 目录下")

    except Exception as e:
        print(f"处理数据时出错：{e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 用户可以修改这里的年份和月份参数
    # 例如：year = 2019, month = 8 表示处理2019年8月的数据
    year = 2019  # 年份
    month = 8    # 月份

    print(f"开始处理 {year}年{month}月 的功率信号图表...")
    print("每一天将生成一个功率信号图，时间范围为00:15-24:00")
    plot_monthly_power_signals(year, month)
