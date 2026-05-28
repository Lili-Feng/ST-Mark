import numpy as np
from netCDF4 import Dataset
import os


def _find_variable(ds, possible_names):
    for name in possible_names:
        if name in ds.variables: return name
    return None


def compute_random_spatial_region(y_len, x_len, ratio, seed=None):
    """
    计算随机起始位置的空间裁剪区域
    """
    if seed is not None:
        np.random.seed(seed)

    total_area = y_len * x_len
    target_area = int(total_area * ratio)
    aspect_ratio = x_len / y_len

    target_h = int(np.sqrt(target_area / aspect_ratio))
    target_w = int(target_h * aspect_ratio)

    target_h = max(1, min(target_h, y_len))
    target_w = max(1, min(target_w, x_len))

    # 随机选择起始坐标
    start_y = np.random.randint(0, y_len - target_h + 1)
    start_x = np.random.randint(0, x_len - target_w + 1)

    return start_y, start_y + target_h, start_x, start_x + target_w


def crop_netcdf_spatial_random(input_file, output_file, spatial_ratio, seed=42):
    """
    随机位置裁剪主函数 - 修复了 FillValue 导致的 AttributeError
    """
    with Dataset(input_file, 'r') as src:
        # 1. 识别主变量
        data_var_name = None
        for var_name, var in src.variables.items():
            if 'time' in var.dimensions and np.issubdtype(var.dtype, np.number):
                if len(var.dimensions) >= 3:
                    data_var_name = var_name
                    break

        if data_var_name is None:
            raise ValueError("未在文件中找到合适的数据变量（需包含 time 维度且 >= 3D）")

        so_var = src.variables[data_var_name]
        y_len, x_len = so_var.shape[-2], so_var.shape[-1]

        # 2. 计算随机区域
        sy, ey, sx, ex = compute_random_spatial_region(y_len, x_len, spatial_ratio, seed)

        with Dataset(output_file, 'w', format='NETCDF4') as dst:
            # 3. 复制维度
            for name, dimension in src.dimensions.items():
                if name in ['lat', 'latitude', 'y']:
                    dst.createDimension(name, ey - sy)
                elif name in ['lon', 'longitude', 'x']:
                    dst.createDimension(name, ex - sx)
                else:
                    dst.createDimension(name, len(dimension) if not dimension.isunlimited() else None)

            # 4. 复制并裁剪变量
            for name, variable in src.variables.items():
                v_dims = variable.dimensions

                # --- [关键修复开始] ---
                # 提取所有属性并单独处理 _FillValue
                attrs = {a: variable.getncattr(a) for a in variable.ncattrs()}
                fill_val = attrs.pop('_FillValue', None)  # 弹出 _FillValue，防止重复定义

                # 在创建变量时就指定 fill_value
                dst_var = dst.createVariable(name, variable.datatype, v_dims, fill_value=fill_val)

                # 写入剩余的其他属性
                dst_var.setncatts(attrs)
                # --- [关键修复结束] ---

                # 5. 构建切片索引并写入数据
                slices = []
                for d in v_dims:
                    if d in ['lat', 'latitude', 'y']:
                        slices.append(slice(sy, ey))
                    elif d in ['lon', 'longitude', 'x']:
                        slices.append(slice(sx, ex))
                    else:
                        slices.append(slice(None))

                dst_var[:] = variable[tuple(slices)]

            # 6. 复制全局属性
            global_attrs = {a: src.getncattr(a) for a in src.ncattrs()}
            dst.setncatts(global_attrs)