import numpy as np
import xarray as xr
import os
from datetime import datetime
import warnings

def spatiotemporal_dropout_attack(
    ds,
    dropouts,
    n_repeat=5,
    var_name=None,
    output_dir="spatiotemporal_dropped",
    seed_base=42
):
    """
    对地理空间数据施加时空联合随机删除攻击：在时间和空间维度上随机剔除数据点
    模拟云遮挡 + 传输中断等真实缺失场景

    参数:
        ds: xarray.Dataset 或 str (文件路径)
        dropouts: list of float, 删除比例列表，如 [0.1, 0.3, ..., 0.9]（即 10%, 30%, ..., 90%）
        n_repeat: int, 每个删除比例重复实验次数
        var_name: str, 变量名（若为 None，则自动选择第一个含 time 的变量）
        output_dir: str, 输出目录
        seed_base: int, 随机种子基础值，确保可复现
    """
    # 加载数据集
    if isinstance(ds, str):
        if not os.path.exists(ds):
            raise FileNotFoundError(f"NetCDF 文件未找到: {ds}")
        ds = xr.open_dataset(ds)
        close_ds = True
    else:
        close_ds = False

    print(f"✅ 已加载数据集:\n{ds}")

    # 自动选择变量
    if var_name is None:
        for v in ds.data_vars:
            if 'time' in ds[v].dims:
                var_name = v
                break
        if var_name is None:
            raise ValueError("数据集中没有包含 'time' 维度的变量")
    print(f"📌 使用变量: {var_name}")

    data_var = ds[var_name]
    dims = data_var.dims
    coords = data_var.coords

    # 判断是否为 4D 或 3D
    has_depth_dim = any(d in ('depth', 'lev', 'level', 'z') for d in dims)
    is_4d = len(dims) == 4 and has_depth_dim
    is_3d = len(dims) == 3

    if not (is_3d or is_4d):
        raise ValueError(f"不支持的数据维度: {dims}")

    # 提取坐标名称
    lon_name = 'lon' if 'lon' in coords else 'longitude'
    lat_name = 'lat' if 'lat' in coords else 'latitude'
    if is_4d:
        depth_name = [d for d in ['depth', 'lev', 'level', 'z'] if d in coords][0]
    else:
        depth_name = None

    time_coord = coords['time']
    T = len(time_coord)

    # 获取原始数据
    values = data_var.values  # (T, [D], H, W) 或 (T, H, W)
    original_shape = values.shape
    total_points = values.size

    print(f"原始数据形状: {original_shape}, 总点数: {total_points}")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 设置随机种子基础
    np.random.seed(seed_base)

    # 遍历每种删除比例
    for ratio in dropouts:
        if not (0 <= ratio < 1):
            raise ValueError("删除比例必须在 [0, 1) 范围内")

        print(f"\n🔄 正在执行时空联合删除攻击: 删除比例 = {ratio:.0%}")

        for rep in range(n_repeat):
            seed = seed_base + int(ratio * 1000) + rep
            np.random.seed(seed)

            # ========================
            # 1. 生成随机掩码（True 表示保留，False 表示删除）
            # ========================
            mask = np.random.random(total_points) >= ratio  # 保留 (1-ratio) 比例
            mask = mask.reshape(original_shape)  # 恢复原始形状

            # ========================
            # 2. 应用掩码：保留位置不变，删除位置设为 NaN
            # ========================
            dropped_data = values.copy().astype(np.float64)  # 确保支持 NaN
            dropped_data[~mask] = np.nan  # 被删除的位置设为 NaN

            # ========================
            # 3. 构造新的 Dataset
            # ========================
            new_coords = {k: v.values.copy() for k, v in coords.items()}
            new_dims = list(dims)

            new_dataarray = xr.DataArray(
                data=dropped_data,
                coords=new_coords,
                dims=new_dims,
                attrs=data_var.attrs.copy()
            )

            new_ds = ds.copy()
            if var_name in new_ds:
                new_ds = new_ds.drop_vars([var_name], errors='ignore')
            new_ds[var_name] = new_dataarray

            # 更新全局属性（注意：NetCDF 不支持 bool，用 int 代替）
            new_ds.attrs.update({
                'attack_type': 'spatiotemporal_dropout',
                'dropout_ratio': float(ratio),
                'repetition': int(rep),
                'total_points': int(total_points),
                'remaining_points': int(mask.sum()),
                'remaining_ratio': float(mask.sum() / total_points),
                'original_shape': str(original_shape),
                'coordinate_axes_unchanged': 1,  # True -> 1
                'creation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'source_attack_script': 'spatiotemporal_dropout_attack.py',
                'random_seed': int(seed)
            })

            # ========================
            # 4. 保存文件
            # ========================
            source_name = os.path.splitext(os.path.basename(ds.encoding.get('source', 'unknown')))[0]
            ratio_str = f"{int(ratio * 100):03d}"  # 0.1 -> 100, 0.9 -> 900
            filename = f"{source_name}_spatiotemporal_dropout_{ratio_str}pct_rep{rep:02d}.nc"
            output_path = os.path.join(output_dir, filename)

            new_ds.to_netcdf(output_path)
            print(f"✅ 删除攻击完成 (第{rep+1}/{n_repeat})，已保存至: {output_path}")

    if close_ds:
        ds.close()

    print(f"\n🎉 所有时空联合删除攻击已完成！结果保存在: {output_dir}")


if __name__ == "__main__":
    # ================================
    # 🔧 用户配置区
    # ================================
    input_nc = r"D:\python_practice\QIM_NC1\result\output_sea_surface_temperature_2023_southchina_sea_yearly.nc"  # 替换为你的 .nc 文件路径
    output_dir = r"D:\python_practice\QIM_NC1\Attack_Result\result"

    # 删除比例：
    dropouts = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

    n_repeat = 1  # 每个重复次数
    var_name = None  # 自动选择变量

    # ================================
    # 🚀 执行攻击
    # ================================
    spatiotemporal_dropout_attack(
        ds=input_nc,
        dropouts=dropouts,
        n_repeat=n_repeat,
        var_name=var_name,
        output_dir=output_dir,
        seed_base=42
    )