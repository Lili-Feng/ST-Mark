import numpy as np
import xarray as xr
import os
from scipy.interpolate import interp1d
from datetime import datetime


def jitter_interpolation_attack(ds_input, jitter_strength=0.2, output_path=None, method='linear', var_name='so',
                                output_dir="jitter_attacked"):
    """
    时间抖动插值攻击改进版
    """
    close_on_exit = False
    if isinstance(ds_input, str):
        ds = xr.open_dataset(ds_input)
        close_on_exit = True
    else:
        ds = ds_input

    try:
        if var_name not in ds.variables:
            raise ValueError(f"变量 '{var_name}' 不在文件中。可用变量: {list(ds.data_vars)}")

        # 1. 提取数据并处理掩码 (解决 fitpack 报错的关键)
        data_var = ds[var_name]
        original_shape = data_var.shape
        # 强制转为 float32 节省内存，并将掩码(Mask)转换为 NaN
        raw_values = data_var.astype(np.float32).values
        if hasattr(raw_values, 'filled'):
            raw_values = raw_values.filled(np.nan)

        T = len(ds.time)
        # 重塑为 (Time, Flattened_Spatial_Nodes)
        flat_data = raw_values.reshape(T, -1)

        # 2. 构建归一化时间轴
        time_indices = np.arange(T).astype(np.float32)

        # 3. 生成抖动时间轴
        noise = (np.random.rand(T).astype(np.float32) - 0.5) * jitter_strength
        jittered_indices = time_indices + noise
        jittered_indices[0], jittered_indices[-1] = 0, T - 1  # 锚定边界
        jittered_indices = np.sort(jittered_indices)

        # 4. 执行线性插值 (对 NaN 友好)
        interpolator = interp1d(
            time_indices,
            flat_data,
            kind=method,
            axis=0,
            bounds_error=False,
            fill_value="extrapolate"
        )
        attacked_flat_data = interpolator(jittered_indices)

        # 5. 数据还原
        attacked_data = attacked_flat_data.reshape(original_shape)
        new_ds = ds.copy(deep=True)
        new_ds[var_name].values = attacked_data

        # 6. 确定保存路径 (核心修复：优先使用 output_path)
        if output_path is None:
            os.makedirs(output_dir, exist_ok=True)
            source_name = os.path.basename(ds.encoding.get('source', 'data')).replace('.nc', '')
            output_path = os.path.join(output_dir, f"{source_name}_jitter_{jitter_strength}.nc")

        # 确保输出目录存在
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        # 保存并强制写入
        new_ds.to_netcdf(output_path)
        # 显式关闭以释放内存
        new_ds.close()

        return output_path

    except Exception as e:
        print(f"❌ Jitter 内部异常: {e}")
        return None
    finally:
        if close_on_exit:
            ds.close()


if __name__ == "__main__":
    # 本地测试代码
    test_file = r"D:\python_practice\QIM_NC1\Attack_Result\output_salinity_2023_southchina_sea_yearly.nc"
    jitter_interpolation_attack(test_file, jitter_strength=0.1, var_name="so")