import os
import numpy as np
import xarray as xr
from datetime import datetime


def roundoff_attack(src_nc_file, output_file, decimals, seed=42):
    """
    对物理变量进行带随机扰动的舍入攻击。
    参数:
        src_nc_file: 源文件路径
        output_file: 结果保存路径
        decimals: 保留小数位数 (int)
        seed: 随机种子，用于 50 次迭代的差异化
    """
    np.random.seed(seed)

    # 使用 xarray 加载并强制加载数据到内存以方便操作变量
    ds = xr.open_dataset(src_nc_file)

    # 创建副本
    new_ds = ds.copy(deep=True)

    for var_name, da in ds.data_vars.items():
        # 仅处理浮点型物理变量
        if np.issubdtype(da.dtype, np.floating):
            var_dims = set(da.dims)
            if any(d in var_dims for d in ['time', 'lat', 'latitude', 'lon', 'longitude']):
                # ✅ 关键修改：注入极微小扰动 (1e-8)
                # 这能让处于舍入边界的数据点在 50 次实验中呈现随机跳变
                jitter = np.random.normal(0, 1e-8, da.values.shape)
                new_ds[var_name].values = np.round(da.values + jitter, decimals)

    # 设置 NetCDF 写入编码（压缩）
    encoding = {var: {'zlib': True, 'complevel': 5} for var in new_ds.data_vars}

    # 保存并关闭
    new_ds.to_netcdf(output_file, encoding=encoding)
    new_ds.close()
    ds.close()

    # 强制释放内存
    del ds, new_ds