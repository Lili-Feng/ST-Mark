from datetime import datetime
import numpy as np
import xarray as xr
import os


def spatiotemporal_noise_attack(ds, noise_levels, n_repeat=5, var_name=None, output_dir="spatiotemporal_noised", seed_base=42):
    """
    对地理空间数据施加时空联合随机噪声攻击：在时间和空间维度上直接添加指定标准差的高斯噪声

    参数:
        ds: xarray.Dataset 或 str (文件路径)
        noise_levels: list of float, 噪声标准差的绝对值列表，如 [0.1, 0.3, 0.5]（单位与数据一致）
        n_repeat: int, 每个噪声强度重复实验次数
        var_name: str, 变量名（若为 None，则自动选择第一个含 time 的变量）
        output_dir: str, 输出目录
        seed_base: int, 随机种子基础值，确保可复现
    """
    # 加载数据集
    if isinstance(ds, str):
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

    # 判断是否为 4D 或 3D 数据
    has_depth_dim = any(d in ('depth', 'lev', 'level', 'z') for d in dims)
    is_4d = len(dims) == 4 and has_depth_dim
    is_3d = len(dims) == 3

    if not (is_3d or is_4d):
        raise ValueError(f"不支持的数据维度: {dims}")

    # 获取原始数据
    values = data_var.values
    original_shape = values.shape
    total_points = values.size

    print(f"原始数据形状: {original_shape}, 总点数: {total_points}")
    print(f"数据范围: [{values.min():.6f}, {values.max():.6f}]")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 设置随机种子基础
    np.random.seed(seed_base)

    # 遍历每种噪声强度（直接作为标准差）
    for noise_std in noise_levels:
        if noise_std < 0:
            raise ValueError("噪声标准差必须 >= 0")

        print(f"\n🔄 正在执行时空联合噪声攻击: 噪声标准差 = {noise_std:.6f}")

        for rep in range(n_repeat):
            seed = seed_base + int(noise_std * 1e6) + rep  # 精确编码噪声值
            np.random.seed(seed)

            # ========================
            # 1. 生成噪声：均值为0，标准差为 noise_std
            # ========================
            noise = np.random.normal(loc=0.0, scale=noise_std, size=original_shape)

            # ========================
            # 2. 应用噪声
            # ========================
            noised_data = values + noise

            # ========================
            # 3. 构造新的 Dataset
            # ========================
            new_coords = {k: v.values.copy() for k, v in coords.items()}
            new_dims = list(dims)

            new_dataarray = xr.DataArray(
                data=noised_data,
                coords=new_coords,
                dims=new_dims,
                attrs=data_var.attrs.copy()
            )

            new_ds = ds.copy()
            if var_name in new_ds:
                new_ds = new_ds.drop_vars([var_name], errors='ignore')
            new_ds[var_name] = new_dataarray

            # ========================
            # 4. 更新全局属性（注意：NetCDF 不支持 bool，用 int 代替）
            # ========================
            new_ds.attrs.update({
                'attack_type': 'spatiotemporal_noise_absolute',
                'noise_std': float(noise_std),  # 保存实际使用的噪声标准差
                'repetition': int(rep),
                'original_shape': str(original_shape),
                'total_points': int(total_points),
                'creation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'source_attack_script': 'spatiotemporal_noise_attack.py',
                'random_seed': int(seed)
            })

            # ========================
            # 5. 保存文件
            # ========================
            source_name = os.path.splitext(os.path.basename(ds.encoding.get('source', 'unknown')))[0]
            # 将噪声值格式化为固定宽度，如 0.0001 -> 000100
            std_str = f"{int(noise_std * 1e6):06d}"  # 保留6位小数精度
            filename = f"{source_name}_spatiotemporal_noise_abs_{std_str}std_rep{rep:02d}.nc"
            output_path = os.path.join(output_dir, filename)

            new_ds.to_netcdf(output_path)
            print(f"✅ 噪声攻击完成 (第{rep+1}/{n_repeat})，已保存至: {output_path}")

    if close_ds:
        ds.close()

    print(f"\n🎉 所有时空联合噪声攻击已完成！结果保存在: {output_dir}")
if __name__ == "__main__":
    input_nc = r"D:\python_practice\QIM_NC1\result\output_sea_surface_temperature_2023_southchina_sea_yearly.nc"
    output_dir = r"D:\python_practice\QIM_NC1\Attack_Result\results"

    # 直接指定噪声标准差（单位：ppm）
    noise_levels = [0.0001, 0.0005, 0.001, 0.0015, 0.002, 0.0025]  # ppm

    spatiotemporal_noise_attack(
        ds=input_nc,
        noise_levels=noise_levels,  # 注意参数名改为 noise_levels
        n_repeat=1,
        var_name=None,
        output_dir=output_dir,
        seed_base=42
    )