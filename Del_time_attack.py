import xarray as xr
import random
import os
import numpy as np


def extract_random_time_percentage_from_nc(
        input_file,
        output_file,
        percentage=0.7,
        seed=None,
        drop_dimless_coords=True
):
    """
    从NetCDF文件中随机提取指定百分比的时间数据，并保存为新的NetCDF文件。
    兼容 (time, lat, lon) 和 (time, depth, lat, lon) 等结构。

    参数:
        input_file (str): 输入.nc文件路径
        output_file (str): 输出.nc文件路径
        percentage (float): 要保留的时间比例 (0 < percentage <= 1)，如 0.7 表示 70%
        seed (int, optional): 随机种子，用于可重现结果
        drop_dimless_coords (bool): 是否删除无维度的坐标变量（如冗余的经纬度标量）

    返回:
        str: 输出文件路径
    """
    # 设置随机种子以确保可重复性
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    # 打开数据集
    try:
        ds = xr.open_dataset(input_file, decode_times=True)  # 尽量解析时间
    except Exception as e:
        raise IOError(f"无法读取NetCDF文件: {e}")

    # 检查是否有时间维度
    if 'time' not in ds.dims:
        raise ValueError(f"NetCDF文件中缺少 'time' 维度。当前维度为: {list(ds.dims)}")

    total_time_steps = ds.dims['time']

    if total_time_steps == 0:
        raise ValueError("时间维度长度为0，无数据可提取。")

    # 验证 percentage 参数
    if not (0 < percentage <= 1):
        raise ValueError("参数 'percentage' 必须在 (0, 1] 范围内")

    # 计算要抽取的时间点数量
    n_selected = max(1, int(round(total_time_steps * percentage)))  # 至少保留1个时间点

    # 随机选择不重复的时间索引
    selected_indices = sorted(random.sample(range(total_time_steps), n_selected))

    # 通过isel按索引选取时间（最安全的方式，不依赖坐标标签）
    ds_selected = ds.isel(time=selected_indices)

    # 可选：清理无维度的坐标变量（常见于某些工具生成的NC文件）
    if drop_dimless_coords:
        coords_to_drop = [
            k for k, v in ds_selected.coords.items()
            if not v.dims and k not in ['time']  # 保留标量time（如果有）
        ]
        ds_selected = ds_selected.drop_vars(coords_to_drop, errors='ignore')

    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 保存为新的NetCDF文件
    try:
        ds_selected.to_netcdf(output_file)
        print(f"成功提取 {n_selected}/{total_time_steps} 个时间步 ({percentage * 100:.1f}%)")
        print(f"数据已保存至: {output_file}")
    except Exception as e:
        raise IOError(f"无法写入输出文件: {e}")

    # 关闭数据集
    ds.close()
    ds_selected.close()

    return output_file


# ======================
# 批量处理不同删除比例（保留 90%, 70%, 50%, 30%, 20%, 10%）
# ======================
if __name__ == '__main__':
    # 输入文件路径
    input_file = r'D:\python_practice\QIM_NC1\result\output_sea_surface_temperature_2023_southchina_sea_yearly.nc'

    # 输出根目录（所有结果保存在此目录下的子文件夹或不同文件名中）
    output_base_dir = r'D:\python_practice\QIM_NC1\Attack_Result\SO\time_del_result'

    # 创建输出目录
    os.makedirs(output_base_dir, exist_ok=True)

    # 设置随机种子（保证每次运行结果一致）
    seed = 42

    # 要测试的“保留比例”（对应删除 10%, 30%, 50%, 70%, 80%, 90%）
    retain_percentages = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    delete_labels = ['删除10%', '删除20%', '删除30%', '删除40%', '删除50%', '删除60%', '删除70%', '删除80%', '删除90%']

    # 基础文件名（不含路径和扩展名）
    base_filename = os.path.splitext(os.path.basename(input_file))[0]

    # 循环处理每个比例
    for percentage, label in zip(retain_percentages, delete_labels):
        # 构造输出文件名：如 co2output_20250521_20250527_保留90%.nc
        suffix = f"{int(percentage * 100)}"
        output_filename = f"{base_filename}_{suffix}%.nc"
        output_file = os.path.join(output_base_dir, output_filename)

        print(f"\n[处理] {label}（保留 {percentage * 100:.0f}%）...")
        extract_random_time_percentage_from_nc(
            input_file=input_file,
            output_file=output_file,
            percentage=percentage,
            seed=seed  # 使用相同种子保证可复现性（每次运行选择相同时间点）
        )

    print(f"\n所有样本已生成并保存至: {output_base_dir}")