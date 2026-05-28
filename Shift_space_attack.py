import numpy as np
import xarray as xr
import os
from scipy.interpolate import RegularGridInterpolator


def spatial_shift_attack_mc(input_nc, output_file, base_shift, var_name=None, seed=42):
    """
    执行带随机微调的空间平移攻击
    base_shift: (dlon, dlat) 基础平移量
    """
    np.random.seed(seed)
    ds = xr.open_dataset(input_nc)

    # 自动识别变量
    if var_name is None:
        var_name = [v for v in ds.data_vars if 'time' in ds[v].dims][0]

    data_var = ds[var_name]
    lons = ds['longitude'].values if 'longitude' in ds.coords else ds['lon'].values
    lats = ds['latitude'].values if 'latitude' in ds.coords else ds['lat'].values

    # ✅ 关键修改：在基础平移上增加 +/- 0.0001 的随机抖动
    dlon = base_shift[0] + np.random.uniform(-0.0001, 0.0001)
    dlat = base_shift[1] + np.random.uniform(-0.0001, 0.0001)

    # 构建新网格
    new_lons = lons + dlon
    new_lats = lats + dlat

    # 获取原始数据并插值
    values = data_var.values
    reconstructed = np.full_like(values, np.nan)

    # 对每个时间步（及深度）进行插值
    # 注意：此部分计算量大，建议确保内存充足
    for t in range(values.shape[0]):
        # 处理 4D (T, D, H, W) 或 3D (T, H, W)
        if values.ndim == 4:
            for d in range(values.shape[1]):
                interp = RegularGridInterpolator((lats, lons), values[t, d],
                                                 bounds_error=False, fill_value=np.nan)
                # 重新映射回原始网格坐标标签，但使用偏移后的位置查询数据
                points = np.array(np.meshgrid(new_lats, new_lons)).T.reshape(-1, 2)
                reconstructed[t, d] = interp(points).reshape(len(lats), len(lons))
        else:
            interp = RegularGridInterpolator((lats, lons), values[t],
                                             bounds_error=False, fill_value=np.nan)
            points = np.array(np.meshgrid(new_lats, new_lons)).T.reshape(-1, 2)
            reconstructed[t] = interp(points).reshape(len(lats), len(lons))

    # 打包写回
    new_ds = ds.copy(deep=True)
    new_ds[var_name].values = reconstructed
    new_ds.to_netcdf(output_file)

    ds.close()
    new_ds.close()
    del ds, new_ds