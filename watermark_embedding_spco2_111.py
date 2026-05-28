import numpy as np
from netCDF4 import Dataset
import time
import os
import hashlib
import csv
from tqdm import tqdm

# ========================
# 工具函数：加载水印（64位）
# ========================
def load_watermark(wm_file, length=None):
    """
    从二进制文件加载水印比特。
    如果 length=None，则加载全部比特（自动计算）。
    """
    if not os.path.exists(wm_file):
        raise FileNotFoundError(f"水印文件未找到: {wm_file}")

    with open(wm_file, 'rb') as f:
        data = f.read()

    bits = []
    for byte in data:
        for i in range(7, -1, -1):  # 从高位到低位
            bits.append((byte >> i) & 1)

    if length is not None:
        return bits[:length]
    else:
        return bits  # 返回全部比特


# ========================
# 提取稳定特征点（支持 3D 和 4D）
# ========================
def extract_candidate_points(var, lons, lats, deps, valid_mask):
    """
    支持 3D (T, H, W) 和 4D (T, D, H, W) 数据
    var: (T, [...], H, W)
    valid_mask: ([...], H, W)
    deps: None 或 (D,)
    返回: 稳定点列表，每个元素 {'indices': (d,h,w) 或 (h,w), 'coords': (lon,lat,dep) 或 (lon,lat)}
    """
    shape = var.shape
    Nt = shape[0]
    Nlat, Nlon = shape[-2], shape[-1]

    # 判断是否为 4D 数据
    is_4d = var.ndim == 4
    if is_4d:
        Nd = shape[1]
    else:
        Nd = 1  # 虚拟 depth 维度

    # 如果是 4D，valid_mask 应为 (D, H, W)；如果是 3D，应为 (H, W)
    if is_4d:
        assert valid_mask.shape == (Nd, Nlat, Nlon), f"valid_mask shape error: {valid_mask.shape}"
    else:
        assert valid_mask.shape == (Nlat, Nlon), f"valid_mask shape error: {valid_mask.shape}"
        valid_mask = valid_mask[np.newaxis, ...]  # 变成 (1, H, W)
        var = var[:, np.newaxis, ...]  # 临时扩展为 (T,1,H,W) 方便处理

    stable_points = []
    lon_res = lat_res = 0.083

    def find_start_index(coords, res):
        start_coord = coords[0]
        n = int(np.ceil(start_coord / res))
        if n % 2 == 0:
            n += 1
        aligned_coord = n * res
        start_idx = np.searchsorted(coords, aligned_coord, side='left')
        return start_idx if start_idx < len(coords) else None

    lon_start_idx = find_start_index(lons, lon_res)
    lat_start_idx = find_start_index(lats, lat_res)

    if lon_start_idx is None or lon_start_idx >= Nlon - 1:
        print("⚠️ 经度方向无法构建 2x2 子块：起始索引越界")
        return stable_points

    if lat_start_idx is None or lat_start_idx >= Nlat - 1:
        print("⚠️ 纬度方向无法构建 2x2 子块：起始索引越界")
        return stable_points

    lon_pairs = [(i, i+1) for i in range(lon_start_idx, Nlon-1, 2)]
    lat_pairs = [(j, j+1) for j in range(lat_start_idx, Nlat-1, 2)]
    depth_pairs = [(i, i+1) for i in range(0, Nd-1, 2)] if is_4d else [(0, 0)]  # 单层

    print(f"✅ 经度起始索引: {lon_start_idx} (值: {lons[lon_start_idx]:.6f})")
    print(f"✅ 纬度起始索引: {lat_start_idx} (值: {lats[lat_start_idx]:.6f})")
    print(f"经度划分出 {len(lon_pairs)} 个相邻对")
    print(f"纬度划分出 {len(lat_pairs)} 个相邻对")
    print(f"深度划分出 {len(depth_pairs)} 个相邻对")

    total_blocks = 0
    valid_blocks = 0

    for i1, i2 in tqdm(lon_pairs, desc="特征点提取-经度对", unit="对"):
        for j1, j2 in lat_pairs:
            for d1, d2 in depth_pairs:
                total_blocks += 1
                d2 = d1 + 1 if is_4d else d1  # 4D: d2=d1+1, 3D: d2=d1
                block_valid = valid_mask[d1:d2+1, j1:j2+1, i1:i2+1]  # (D,H,W)
                if not np.any(block_valid):
                    continue

                block = var[:, d1:d2+1, j1:j2+1, i1:i2+1]  # (T,D,H,W)
                data_score = np.where(np.isnan(block), -np.inf, block)
                data_score[:, ~block_valid] = -np.inf
                flat_score = data_score.reshape(Nt, -1)
                max_pos = np.argmax(flat_score, axis=1)
                counts = np.bincount(max_pos, minlength=flat_score.shape[1])
                best_pos = np.argmax(counts)
                freq = counts[best_pos] / Nt

                if freq < 0.5:
                    continue

                best_pos_3d = np.unravel_index(best_pos, block_valid.shape)
                if not block_valid[best_pos_3d]:
                    continue

                abs_d_idx = d1 + best_pos_3d[0] if is_4d else 0
                abs_h_idx = j1 + best_pos_3d[1]
                abs_w_idx = i1 + best_pos_3d[2]

                abs_lon = float(lons[abs_w_idx])
                abs_lat = float(lats[abs_h_idx])
                abs_dep = float(deps[abs_d_idx]) if deps is not None else 0.0

                indices = (abs_d_idx, abs_h_idx, abs_w_idx) if is_4d else (abs_h_idx, abs_w_idx)
                coords = (abs_lon, abs_lat, abs_dep) if deps is not None else (abs_lon, abs_lat)

                stable_points.append({
                    'indices': indices,
                    'coords': coords
                })
                valid_blocks += 1

    print(f"✅ 总共处理 {total_blocks} 个子块")
    print(f"✅ 成功提取 {valid_blocks} 个稳定特征点")
    return stable_points


# ========================
# 找 Pa 和 Pb（距离最远的两点）
# ========================
def find_Pa_Pb(points):
    """points: list of dicts with 'coords'"""
    if len(points) < 2:
        raise ValueError("稳定点不足两个，无法确定 Pa/Pb")
    max_dist = 0
    Pa, Pb = points[0]['coords'], points[1]['coords']
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            p1 = np.array(points[i]['coords'])
            p2 = np.array(points[j]['coords'])
            dist = np.linalg.norm(p1 - p2)
            if dist > max_dist:
                max_dist = dist
                Pa, Pb = points[i]['coords'], points[j]['coords']
    return Pa, Pb


# ========================
# 计算几何签名（用于哈希分组）
# ========================
def compute_geometric_signature(angle, dist_ratio):
    key = f"{angle:.6f},{dist_ratio:.6f}"
    hash_obj = hashlib.md5(key.encode())
    hash_int = int(hash_obj.hexdigest(), 16)
    return hash_int


# ========================
# QIM 水印嵌入（支持 3D/4D）
# ========================
def qim_embed(var, lons, lats, deps, stable_points, Pa, Pb, watermark, delta, log_csv="embedding_log.csv"):
    """
    使用改进的QIM算法嵌入水印，确保稳定点保持极大值特性。

    参数:
    - var: 原始数据 (4D 或 3D numpy array)
    - stable_points: 包含坐标和索引的稳定点列表
    - watermark: 水印比特序列 (如 [1, 0, 1, ...])
    - delta: 量化步长
    """
    var_wm = var.copy().astype(np.float32)

    Pa_arr = np.array(Pa, dtype=np.float64)
    Pb_arr = np.array(Pb, dtype=np.float64)

    print(f"\n🔍 开始嵌入水印，共 {len(stable_points)} 个稳定点参与...")

    csv_data = []
    # 动态构建字段名
    fieldnames = ['point_index', 'lon', 'lat']
    if deps is not None: fieldnames.append('depth')
    fieldnames += ['angle_rad', 'dist_ratio', 'hash_value', 'wm_bit_idx', 'wm_bit',
                   'original_mean', 'embedded_mean', 'delta_abs']

    # 如果时间步较少，记录每个时刻的具体值以便分析
    include_per_timestep = var.shape[0] <= 50
    if include_per_timestep:
        for t in range(var.shape[0]):
            fieldnames.extend([f't{t}_original', f't{t}_embedded'])

    skipped_reasons = {'masked_value': 0, 'nan_value': 0, 'no_valid_timestep': 0, 'other': 0}
    success_count = 0

    for point_idx, point in enumerate(tqdm(stable_points, desc="水印嵌入", unit="点")):
        try:
            coords = point['coords']
            indices = point['indices']

            # --- 1. 生成几何签名 ---
            P_rounded = np.round(np.array(coords, dtype=np.float64), 2)
            v1 = P_rounded - np.round(Pa_arr, 2)
            v2 = np.round(Pb_arr, 2) - np.round(Pa_arr, 2)

            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)

            if norm_v1 < 1e-12 or norm_v2 < 1e-12:
                skipped_reasons['other'] += 1
                continue

            cos_angle = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            dist_ratio = norm_v1 / norm_v2

            # --- 2. 映射水印比特 ---
            # 假设 compute_geometric_signature 已在外部定义
            hash_val = compute_geometric_signature(angle, dist_ratio)
            wm_bit_idx = hash_val % len(watermark)
            wm_bit = int(watermark[wm_bit_idx])

            originals = []
            embeddeds = []

            # --- 3. 逐时间步执行 QIM 嵌入 (保持极大值) ---
            for t in range(var.shape[0]):
                val = var[t][indices]

                if np.ma.is_masked(val):
                    skipped_reasons['masked_value'] += 1
                    continue

                orig_val = float(np.array(val).flatten()[0])
                if np.isnan(orig_val):
                    skipped_reasons['nan_value'] += 1
                    continue

                # --- 核心改进：单向量化逻辑 ---
                # 计算当前值处于第几个步长区间
                step_idx = np.ceil(orig_val / delta)

                if wm_bit == 0:
                    # 映射到最近的偶数步长 (2k)
                    quantized_step = step_idx if step_idx % 2 == 0 else step_idx + 1
                else:
                    # 映射到最近的奇数步长 (2k+1)
                    quantized_step = step_idx if step_idx % 2 != 0 else step_idx + 1

                quantized_val = float(quantized_step * delta)

                # 更新数据
                var_wm[t][indices] = quantized_val

                originals.append(orig_val)
                embeddeds.append(quantized_val)

            if not originals:
                skipped_reasons['no_valid_timestep'] += 1
                continue

            # --- 4. 日志记录 ---
            orig_mean = float(np.mean(originals))
            embe_mean = float(np.mean(embeddeds))

            row = {
                'point_index': point_idx,
                'lon': round(coords[0], 6),
                'lat': round(coords[1], 6),
                'angle_rad': round(float(angle), 8),
                'dist_ratio': round(float(dist_ratio), 8),
                'hash_value': int(hash_val),
                'wm_bit_idx': int(wm_bit_idx),
                'wm_bit': int(wm_bit),
                'original_mean': round(orig_mean, 6),
                'embedded_mean': round(embe_mean, 6),
                'delta_abs': round(abs(embe_mean - orig_mean), 6)
            }
            if deps is not None: row['depth'] = round(coords[2], 6)

            if include_per_timestep:
                for t in range(len(originals)):
                    row[f't{t}_original'] = round(originals[t], 6)
                    row[f't{t}_embedded'] = round(embeddeds[t], 6)

            csv_data.append(row)
            success_count += 1

        except Exception as e:
            skipped_reasons['other'] += 1
            continue

    # 保存 CSV
    try:
        with open(log_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_data)
        print(f"✅ 水印嵌入完成。成功: {success_count}, 日志: {log_csv}")
    except Exception as e:
        print(f"❌ 日志保存失败: {e}")

    return var_wm

# ========================
# 保存加水印的 NetCDF
# ========================
def save_watermarked_netcdf(input_nc, output_nc, var_name, var_wm, Pa, Pb):
    with Dataset(input_nc, 'r') as src, Dataset(output_nc, 'w', format='NETCDF4') as dst:
        # 复制全局属性
        for name in src.ncattrs():
            dst.setncattr(name, src.getncattr(name))

        # 创建维度
        for dimname, dim in src.dimensions.items():
            dst.createDimension(dimname, len(dim) if not dim.isunlimited() else None)

        # 复制坐标变量
        coord_vars = ['time', 'depth', 'lev', 'level', 'latitude', 'longitude']
        for cv in coord_vars:
            if cv in src.variables:
                vsrc = src.variables[cv]
                vtgt = dst.createVariable(cv, vsrc.dtype, vsrc.dimensions)
                for att in vsrc.ncattrs():
                    if att != '_FillValue':
                        vtgt.setncattr(att, vsrc.getncattr(att))
                vtgt[:] = vsrc[:]

        # 创建水印变量
        orig_var = src.variables[var_name]
        fill_value = orig_var.getncattr('_FillValue') if '_FillValue' in orig_var.ncattrs() else None

        kwargs = {'fill_value': fill_value} if fill_value is not None else {}
        wvar = dst.createVariable(var_name, var_wm.dtype, orig_var.dimensions, **kwargs)

        for att in orig_var.ncattrs():
            if att != '_FillValue':
                wvar.setncattr(att, orig_var.getncattr(att))

        wvar[:] = var_wm

        # 保存水印位置
        dst.setncattr('watermark_embedded', 1)
        dst.setncattr('Pa_lon', float(Pa[0]))
        dst.setncattr('Pa_lat', float(Pa[1]))
        if len(Pa) > 2:
            dst.setncattr('Pa_depth', float(Pa[2]))
        dst.setncattr('Pb_lon', float(Pb[0]))
        dst.setncattr('Pb_lat', float(Pb[1]))
        if len(Pb) > 2:
            dst.setncattr('Pb_depth', float(Pb[2]))

        print(f"✅ 水印数据已保存至 {output_nc}")


# ========================
# 主函数
# ========================
def main():
    # ========================
    # 用户可配置参数
    # ========================
    input_nc = r"D:\python_practice\QIM_NC1\co2_2023_southchina_sea_yearly.nc"
    output_nc = r"D:\python_practice\QIM_NC1\result\output_co2_2023_southchina_sea_yearly.nc"
    log_csv = r"D:\python_practice\QIM_NC1\embedding_log.csv"
    var_name = "spco2"
    wm_file = r"D:\python_practice\QIM_NC1\output.bin"
    delta = 0.1  # QIM 步长

    start_time = time.time()
    print("开始嵌入水印...")

    with Dataset(input_nc, 'r') as nc:
        var = nc.variables[var_name][:]
        lons = nc.variables['longitude'][:]
        lats = nc.variables['latitude'][:]

        dims = nc.variables[var_name].dimensions
        has_depth = any(d in ('depth', 'lev', 'level') for d in dims)

        if has_depth:
            for d in ('depth', 'lev', 'level'):
                if d in nc.variables:
                    deps = nc.variables[d][:]
                    break
        else:
            deps = None

    print(f"变量维度: {dims}")
    print(f"变量形状: {var.shape}")
    print(f"数据类型: {var.dtype}")
    print(f"数据范围: min={np.nanmin(var):.4f}, max={np.nanmax(var):.4f}")
    print(f"NaN 数量: {np.isnan(var).sum()}")

    valid_mask = np.all(~np.isnan(var), axis=0)
    n_valid = np.sum(valid_mask)
    print(f"📊 有效点总数（所有时间步均非 NaN）: {n_valid:,} 个网格点")

    stable_points = extract_candidate_points(var, lons, lats, deps, valid_mask)

    if len(stable_points) < 2:
        raise RuntimeError(f"稳定点不足（{len(stable_points)}），无法嵌入水印")

    Pa, Pb = find_Pa_Pb(stable_points)
    print(f"Pa: {Pa}")
    print(f"Pb: {Pb}")

    watermark = load_watermark(wm_file)  # 自动加载全部比特
    print(f"加载水印: {len(watermark)} 位")

    var_wm = qim_embed(var, lons, lats, deps, stable_points, Pa, Pb, watermark, delta, log_csv=log_csv)

    save_watermarked_netcdf(input_nc, output_nc, var_name, var_wm, Pa, Pb)

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\n✅ 水印嵌入完成！")
    print(f"📄 输出文件: {output_nc}")
    print(f"⏱️  总运行时间: {elapsed:.2f} 秒 ({elapsed / 60:.2f} 分钟)")


if __name__ == "__main__":
    main()