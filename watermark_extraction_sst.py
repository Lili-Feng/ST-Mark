import numpy as np
from netCDF4 import Dataset
import os
import hashlib
import csv
import time
from tqdm import tqdm


def save_watermark_bits_to_file(bits, output_bin_path):
    """
    将比特列表保存为二进制文件（与 load_watermark 兼容）

    参数:
        bits: list[int], 比特列表，如 [1,0,1,1,...]
        output_bin_path: str, 输出文件路径，如 'extracted.bin'
    """
    if not bits:
        raise ValueError("比特列表为空，无法保存")

    # 补齐到 8 的倍数（最后不足一字节的部分用 0 填充）
    padded_bits = bits + [0] * ((8 - len(bits) % 8) % 8)

    # 每 8 位合成一个字节（高位在前）
    bytes_list = []
    for i in range(0, len(padded_bits), 8):
        byte_val = 0
        for j in range(8):
            byte_val = (byte_val << 1) | padded_bits[i + j]
        bytes_list.append(byte_val)

    # 写入二进制文件
    with open(output_bin_path, 'wb') as f:
        f.write(bytes(bytes_list))

    print(f"💾 提取的水印已保存为二进制文件: {output_bin_path}")
    print(f"   💡 原始比特数: {len(bits)}, 写入字节数: {len(bytes_list)}")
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
# 保存提取日志
# ========================
def save_extraction_log(extracted_bits, log_csv="extraction_log.csv", details_list=None):
    if details_list is None:
        details_list = []

    fieldnames = ['point_index', 'lon', 'lat']
    if len(details_list) > 0 and 'depth' in details_list[0]:
        fieldnames.append('depth')
    fieldnames += ['angle_rad', 'dist_ratio', 'hash_value', 'wm_bit_idx',
                   'original_mean', 'bit_1_votes', 'bit_0_votes', 'extracted_bit']

    # 检查是否包含 per-timestep 数据
    include_per_timestep = len(details_list) > 0 and 't0_original' in details_list[0]
    if include_per_timestep:
        for t in range(len([k for k in details_list[0].keys() if k.startswith('t') and k.endswith('_original')])):
            fieldnames.append(f't{t}_original')

    with open(log_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details_list)

    print(f"✅ 提取日志已保存至: {log_csv}")


# ========================
# 计算几何签名（必须和嵌入端一致）
# ========================
def compute_geometric_signature(angle, dist_ratio):
    key = f"{angle:.6f},{dist_ratio:.6f}"
    hash_obj = hashlib.md5(key.encode())
    hash_int = int(hash_obj.hexdigest(), 16)
    return hash_int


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
        var = var[:, np.newaxis, ...]  # 临时扩展为 (T,1,H,W)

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
    depth_pairs = [(i, i+1) for i in range(0, Nd-1, 2)] if is_4d else [(0, 0)]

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
                d2 = d1 + 1 if is_4d else d1
                block_valid = valid_mask[d1:d2+1, j1:j2+1, i1:i2+1]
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

                if freq < 0.2:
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
# QIM 水印提取主函数（支持 3D/4D）
# ========================
# ========================
# QIM 水印提取主函数（支持 3D/4D）—— 改进版
# ========================
def qim_extract(wm_file_path, input_nc, var_name, Pa, Pb, delta=0.01, log_csv="extraction_log.csv"):
    """
    从加水印的 NetCDF 文件中提取水印（支持 3D 和 4D 数据）
    自动根据水印文件长度确定提取位数，不再硬编码 64 位。

    参数:
        wm_file_path: 原始水印文件路径（用于获取长度和比对）
        input_nc: 加水印的 NetCDF 文件路径
        var_name: 变量名（如 'thetao'）
        Pa, Pb: 参考点（3D 或 2D）
        delta: QIM 步长
        log_csv: 提取日志保存路径

    返回:
        extracted_bits: 提取出的水印比特列表（长度 = 水印文件总比特数）
    """
    print("🔍 开始提取水印...")

    # 👇 第一步：加载原始水印以获取真实长度
    original_bits = load_watermark(wm_file_path)  # 加载全部比特
    watermark_length = len(original_bits)
    print(f"✅ 水印长度自动检测为: {watermark_length} 位")

    with Dataset(input_nc, 'r') as nc:
        var_wm = nc.variables[var_name][:]
        lons = nc.variables['longitude'][:]
        lats = nc.variables['latitude'][:]

        dims = nc.variables[var_name].dimensions
        has_depth_dim = any(d.lower() in ('depth', 'lev', 'level', 'z') for d in dims)

        deps = None
        if has_depth_dim:
            depth_var_names = ['depth', 'lev', 'level', 'z']
            for dname in depth_var_names:
                if dname in nc.variables:
                    deps = nc.variables[dname][:]
                    break
            if deps is None:
                print("⚠️ 未找到 depth 变量，视为 3D 数据")
                has_depth_dim = False

    # 判断维度
    is_4d = has_depth_dim and var_wm.ndim == 4
    is_3d = (not has_depth_dim) and var_wm.ndim == 3

    if is_4d:
        print(f"✅ 检测到 4D 数据 -> 使用 3D 几何 (lon, lat, depth)")
        use_3d = True
    elif is_3d:
        print(f"✅ 检测到 3D 数据 -> 使用 2D 几何 (lon, lat)")
        use_3d = False
    else:
        raise ValueError(f"不支持的数据维度: shape={var_wm.shape}, dims={dims}")

    # 格式化参考点
    def format_ref_point(p, use_3d):
        p = np.array(p, dtype=np.float64).flatten()
        if use_3d:
            return p[:3] if len(p) >= 3 else np.array([p[0], p[1], 0.0])
        else:
            return p[:2]

    Pa_arr_raw = format_ref_point(Pa, use_3d)
    Pb_arr_raw = format_ref_point(Pb, use_3d)
    Pa_arr = np.round(Pa_arr_raw, 2)
    Pb_arr = np.round(Pb_arr_raw, 2)

    print(f"📍 参考点 Pa: {Pa_arr_raw.tolist()}")
    print(f"📍 参考点 Pb: {Pb_arr_raw.tolist()}")

    # 构建有效掩膜
    valid_mask = np.all(~np.isnan(var_wm), axis=0)
    n_valid = np.sum(valid_mask)
    print(f"📊 有效网格点数量（所有时间步均非 NaN）: {n_valid:,}")

    # 提取稳定特征点
    stable_points = extract_candidate_points(var_wm, lons, lats, deps, valid_mask)
    if len(stable_points) == 0:
        raise RuntimeError("未找到任何稳定特征点，无法提取水印")

    # 👇 关键修改：投票字典按实际水印长度初始化
    vote_dict = {i: {'0': 0, '1': 0} for i in range(watermark_length)}
    extraction_details = []

    print(f"📊 开始逐点解码，共 {len(stable_points)} 个点参与...")

    for idx, pt in enumerate(tqdm(stable_points, desc="水印提取", unit="点")):
        try:
            coords = pt['coords']
            indices = pt['indices']

            if any(i < 0 or i >= s for i, s in zip(indices, var_wm.shape[1:])):
                continue

            # 统一坐标
            if use_3d:
                P_raw = np.array(coords, dtype=np.float64)
                if len(P_raw) == 2:
                    P_raw = np.array([P_raw[0], P_raw[1], 0.0])
            else:
                P_raw = np.array(coords[:2], dtype=np.float64)

            P = np.round(P_raw, 2)

            # 几何计算
            v1 = P - Pa_arr
            v2 = Pb_arr - Pa_arr
            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)
            if norm_v1 < 1e-12 or norm_v2 < 1e-12:
                continue

            cos_angle = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            dist_ratio = norm_v1 / norm_v2

            hash_val = compute_geometric_signature(angle, dist_ratio)
            # 👇 关键：使用实际水印长度进行分组！
            wm_bit_idx = hash_val % watermark_length

            # QIM 投票
            bit_votes = {'0': 0, '1': 0}
            values = []

            for t in range(var_wm.shape[0]):
                try:
                    val = var_wm[t][indices]
                except IndexError:
                    continue
                if np.isnan(val) or np.ma.is_masked(val):
                    continue
                val_float = float(np.array(val).flatten()[0])
                values.append(val_float)

                rem = val_float % delta
                bit = 0 if (rem < 0.25 * delta or rem > 0.75 * delta) else 1
                bit_votes[str(bit)] += 1

            if not values:
                continue

            final_bit = 1 if bit_votes['1'] > bit_votes['0'] else 0
            vote_dict[wm_bit_idx][str(final_bit)] += 1

            # 记录细节
            detail = {
                'point_index': idx,
                'lon': round(P_raw[0], 6),
                'lat': round(P_raw[1], 6),
                'angle_rad': round(float(angle), 8),
                'dist_ratio': round(float(dist_ratio), 8),
                'hash_value': int(hash_val),
                'wm_bit_idx': int(wm_bit_idx),
                'original_mean': round(np.mean(values), 6),
                'bit_0_votes': int(bit_votes['0']),
                'bit_1_votes': int(bit_votes['1']),
                'extracted_bit': final_bit
            }

            if use_3d and len(P_raw) > 2:
                detail['depth'] = round(P_raw[2], 6)

            if var_wm.shape[0] <= 50:
                for t, v in enumerate(values):
                    detail[f't{t}_original'] = round(v, 6)

            extraction_details.append(detail)

        except Exception as e:
            print(f"⚠️  点 {idx} 提取失败: {e}")
            continue

    # 👇 汇总：按 watermark_length 生成提取结果
    extracted_bits = []
    for i in range(watermark_length):
        votes = vote_dict[i]
        bit = 1 if votes['1'] > votes['0'] else 0
        extracted_bits.append(bit)

    print(f"✅ 水印提取完成，共 {watermark_length} 位")
    print(f"📊 提取结果（前 64 位）: {''.join(map(str, extracted_bits[:64]))}...")

    # 比对
    correct_bits = sum(1 for a, b in zip(extracted_bits, original_bits) if a == b)
    accuracy = correct_bits / watermark_length * 100
    print(f"🎯 与原始水印比对准确率: {accuracy:.2f}% ({correct_bits}/{watermark_length})")
    print(f"📜 原始水印（前 64 位）: {''.join(map(str, original_bits[:64]))}...")

    # 保存日志
    save_extraction_log(extracted_bits, log_csv, extraction_details)

    return extracted_bits


# ========================
# 主函数 —— 移除 expected_length
# ========================
def main():
    input_nc = r"D:\python_practice\QIM_NC1\Attack_Result\output_sea_surface_temperature_2023_southchina_sea_yearly.nc"
    wm_file = r"D:\python_practice\QIM_NC1\Attack_Result\watermark_dlou.bin"
    var_name = "sea_surface_temperature_anomaly"
    delta = 0.01
    log_csv = r"D:\python_practice\QIM_NC1\extraction_log.csv"
    extracted_bin = r"D:\python_practice\QIM_NC1\watermark2.bin"

    start_time = time.time()

    Pa = (112.0, 10.583333015441895)
    Pb = (118.16666412353516, 21.08333396911621)

    extracted = qim_extract(
        wm_file_path=wm_file,
        input_nc=input_nc,
        var_name=var_name,
        Pa=Pa,
        Pb=Pb,
        delta=delta,
        log_csv=log_csv
        # ⚠️ 不再传 expected_length！
    )

    save_watermark_bits_to_file(extracted, extracted_bin)

    end_time = time.time()
    elapsed = end_time - start_time
    print("\n🔚 水印提取结束")
    print(f"⏱️  总运行时间: {elapsed:.2f} 秒 ({elapsed / 60:.2f} 分钟)")


if __name__ == "__main__":
    main()