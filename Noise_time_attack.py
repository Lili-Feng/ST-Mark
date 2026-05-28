import xarray as xr
import numpy as np
import os
from datetime import datetime
import warnings
from typing import Optional, Dict, Any

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==========================================
# 1. 核心噪声生成逻辑 (支持 Dask 分块)
# ==========================================
def add_gaussian_noise_to_da(da, sigma_noise, seed=42):
    """
    高性能高斯噪声添加（支持 Dask 分块并行）
    """
    rng = np.random.default_rng(seed)

    def _noise_block(block_data, *args, **kwargs):
        if np.isnan(block_data).all():
            return block_data

        mask = np.isnan(block_data)
        block_id = kwargs.get('block_id', None)
        local_seed = seed
        if block_id is not None:
            # 根据块 ID 生成不同种子，避免每个块的噪声模式完全一致
            local_seed = (seed + sum(idx for idx in block_id if idx is not None)) % 2 ** 32

        local_rng = np.random.default_rng(local_seed)
        noise = local_rng.normal(0.0, sigma_noise, size=block_data.shape)

        result = block_data.copy()
        result[~mask] += noise[~mask]
        return result

    if hasattr(da.data, 'chunks'):
        # Dask 模式
        noisy_data = da.data.map_blocks(_noise_block, dtype=da.dtype)
        attacked_da = da.copy()
        attacked_da.data = noisy_data
    else:
        # NumPy 模式
        data = da.values
        if np.isnan(data).all():
            attacked_da = da.copy()
        else:
            mask = np.isnan(data)
            noise = rng.normal(0.0, sigma_noise, data.shape)
            data = data.copy()
            data[~mask] += noise[~mask]
            attacked_da = da.copy()
            attacked_da.values = data

    attacked_da.attrs['noise_sigma_applied'] = float(sigma_noise)
    return attacked_da


# ==========================================
# 2. 攻击主函数 (适配 Master_Exp_Runner)
# ==========================================
def apply_scientific_noise_attack(
        input_path: str,  # 对应 Master_Exp_Runner 中的 SOURCE_FILE
        output_path: str,  # 对应 Master_Exp_Runner 中的 tmp_nc
        noise_levels=0.001,  # 对应 Master_Exp_Runner 中的 lvl
        variable_name: Optional[str] = None,
        seed: int = 42,
        chunked_processing: bool = True,
        encoding_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs  # 接收并忽略调度器可能传来的多余参数
):
    """
    科学噪声攻击函数
    """
    # --- 1. 参数预处理 ---
    # 确保噪声水平是列表格式
    if isinstance(noise_levels, (float, int)):
        sigmas = [float(noise_levels)]
    elif isinstance(noise_levels, (list, tuple, np.ndarray)):
        sigmas = noise_levels
    else:
        raise TypeError(f"噪声强度必须是数字，但收到了: {type(noise_levels)} -> {noise_levels}")

    print(f"🔬 科学噪声攻击 | 输入: {os.path.basename(input_path)} | 强度: {sigmas}")

    # --- 2. 加载数据 ---
    chunks = {'time': -1, 'lat': 180, 'lon': 360}
    try:
        if chunked_processing:
            ds = xr.open_dataset(input_path, chunks=chunks)
        else:
            ds = xr.open_dataset(input_path)
    except Exception as e:
        print(f"⚠️ Dask 加载失败，尝试全内存加载: {e}")
        ds = xr.open_dataset(input_path)

    # --- 3. 确定攻击变量 ---
    all_vars = [v for v in ds.data_vars if ds[v].ndim > 0]
    if variable_name:
        if variable_name not in all_vars:
            ds.close()
            raise ValueError(f"变量 {variable_name} 不在文件中。可用变量: {all_vars}")
        target_vars = [variable_name]
    else:
        target_vars = all_vars

    # --- 4. 配置编码参数 ---
    if encoding_kwargs is None:
        encoding_kwargs = {
            'zlib': True,
            'complevel': 5,
            'dtype': 'float32',
            'shuffle': True
        }

    # --- 5. 循环处理并保存 ---
    # 注意：在 Master_Exp_Runner 调度下，sigmas 通常只有一个值
    try:
        for sigma in sigmas:
            # 复制数据集结构
            output_ds = ds.copy()

            for var_name in target_vars:
                # 实施攻击
                attacked_da = add_gaussian_noise_to_da(ds[var_name], sigma_noise=sigma, seed=seed)
                output_ds[var_name] = attacked_da

            # 更新全局属性
            output_ds.attrs.update({
                'history': f"{ds.attrs.get('history', '')}; Applied Gaussian Noise σ={sigma}",
                'attack_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'noise_level': sigma
            })

            # 写入文件
            # 确保父目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # 构建编码字典（为所有受攻击变量应用相同配置）
            encoding = {v: encoding_kwargs for v in target_vars}

            output_ds.to_netcdf(
                output_path,
                encoding=encoding,
                format='NETCDF4',
                unlimited_dims=['time'] if 'time' in output_ds.dims else []
            )

            print(f"✅ 攻击文件已生成: {output_path}")

    finally:
        ds.close()

    return output_path