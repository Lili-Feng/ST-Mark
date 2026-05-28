import numpy as np
import xarray as xr
import os
from datetime import datetime


def time_shift_attack_mc(input_file, output_file, r, seed=42):
    """
    对 NetCDF 文件进行带随机微调的时间偏移攻击
    r: 基础偏移比例
    seed: 随机种子，用于 50 次实验的随机化
    """
    np.random.seed(seed)
    ds = xr.open_dataset(input_file)

    # 假设处理第一个数据变量
    var_name = list(ds.data_vars.keys())[0]
    da = ds[var_name]
    T = da.sizes['time']

    # ✅ 关键修改：在基础偏移比例上增加 +/- 0.001 的随机抖动
    # 这样可以模拟在不同精度的同步误差，并使得 50 次迭代结果具有统计学意义
    r_actual = r + np.random.uniform(-0.001, 0.001)
    r_actual = max(0, min(r_actual, 0.99))  # 限制范围

    shift_steps = int(np.floor(r_actual * T))

    # 创建偏移数据
    shifted_data = np.full_like(da.values, np.nan, dtype=np.float32)
    if shift_steps > 0:
        shifted_data[shift_steps:] = da.values[:-shift_steps]
    else:
        shifted_data = da.values.copy()

    # 构造新的 Dataset
    attacked_da = xr.DataArray(
        data=shifted_data,
        coords=da.coords,
        dims=da.dims,
        attrs=da.attrs,
        name=da.name
    )
    attacked_ds = xr.Dataset({var_name: attacked_da}, attrs=ds.attrs)

    # 更新属性
    attacked_ds.attrs['attack_type'] = 'time_shift_mc'
    attacked_ds.attrs['base_ratio'] = r
    attacked_ds.attrs['actual_ratio'] = r_actual

    attacked_ds.to_netcdf(output_file)
    ds.close()
    attacked_ds.close()