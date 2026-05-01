import numpy as np
from mayavi import mlab
from scipy.special import erfc
import scipy.ndimage as spim
import gc
from collections import deque


# ===============================
# 1. 核心工具：相场动力学演化
# ===============================
def phase_field_evolution(im, steps=5, dt=0.2, gamma=0.01):
    im = im.astype(np.float32)
    for _ in range(steps):
        lap = spim.laplace(im)
        phi_3 = np.power(im, 3)
        potential_derivative = phi_3 - im
        im = im - dt * (potential_derivative - gamma * lap)
        im = np.clip(im, 0, 1)
    return im


# ===============================
# 原始基础工具
# ===============================
def custom_gaussian_filter(input, sigma, order=0, mode="reflect", cval=0.0, truncate=4.0):
    input = np.asarray(input, dtype=np.float32)
    output = np.zeros_like(input)
    if np.isscalar(sigma):
        sigma = np.array([sigma] * input.ndim)
    axes = [(axis, sigma) for axis, sigma in enumerate(sigma) if sigma > 1e-15]
    if len(axes) > 0:
        for axis, sigma in axes:
            output = spim.gaussian_filter1d(input, sigma, axis, order, output, mode, cval, truncate)
            input = output
    else:
        output[...] = input[...]
    return output


def norm_to_uniform(im):
    mean_val = np.mean(im)
    std_val = np.std(im)
    im = (im - mean_val) / std_val
    im = 0.5 * erfc(-im / np.sqrt(2))
    im = (im - im.min()) / (im.max() - im.min() + 1e-7)
    return im.astype(np.float32)


# ===============================
# 2. 局部隔离演化生成
# ===============================
def generate_evolved_layer_mask(shape, blobiness, threshold, steps=4):
    sigma = np.mean(shape) / (40 * blobiness)
    im = np.random.random(shape).astype(np.float32)
    im = custom_gaussian_filter(im, sigma)
    im = norm_to_uniform(im)
    im = phase_field_evolution(im, steps=steps, dt=0.2, gamma=0.1)
    mask = im < threshold
    return mask


# ===============================
# 连通性与曲折度工具
# ===============================
def external_connected_mask(pore):
    visited = np.zeros_like(pore, dtype=bool)
    q = deque()
    for axis in range(3):
        for side in [0, -1]:
            slicer = [slice(None)] * 3;
            slicer[axis] = side
            mask = pore[tuple(slicer)]
            for idx in np.argwhere(mask):
                full = list(idx);
                full.insert(axis, 0 if side == 0 else pore.shape[axis] - 1);
                full = tuple(full)
                if not visited[full]:
                    visited[full] = True;
                    q.append(full)
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in neighbors:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < pore.shape[0] and 0 <= ny < pore.shape[1] and 0 <= nz < pore.shape[2]:
                if pore[nx, ny, nz] and not visited[nx, ny, nz]:
                    visited[nx, ny, nz] = True;
                    q.append((nx, ny, nz))
    return visited


def external_connected_fraction(pore):
    ext = external_connected_mask(pore)
    return ext.sum() / (pore.sum() + 1e-10)


def effective_tortuosity(pore, axis=0):
    ext = external_connected_mask(pore)
    L = pore.shape[axis]
    entry = np.zeros_like(pore, dtype=bool)
    slicer = [slice(None)] * 3;
    slicer[axis] = 0;
    entry[tuple(slicer)] = True;
    entry &= ext
    if not entry.any(): return np.inf
    dist = -np.ones_like(pore, dtype=np.int32)
    q = deque()
    for idx in np.argwhere(entry): dist[tuple(idx)] = 0; q.append(tuple(idx))
    neighbors = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    while q:
        x, y, z = q.popleft()
        for dx, dy, dz in neighbors:
            nx, ny, nz = x + dx, y + dy, z + dz
            if 0 <= nx < pore.shape[0] and 0 <= ny < pore.shape[1] and 0 <= nz < pore.shape[2]:
                if ext[nx, ny, nz] and dist[nx, ny, nz] < 0:
                    dist[nx, ny, nz] = dist[x, y, z] + 1;
                    q.append((nx, ny, nz))
    slicer[axis] = -1;
    exit_dist = dist[tuple(slicer)];
    exit_dist = exit_dist[exit_dist >= 0]
    return np.inf if exit_dist.size == 0 else exit_dist.mean() / L


# ===============================
# 3. 隔离演化生成逻辑
# ===============================
def hierarchical_porosity_generation_isolated(shape, porosities, bloss):
    im_total = np.zeros(shape, dtype=bool)
    names = ["大孔 (Macro)", "中孔 (Meso)", "微孔 (Micro)"]

    for i in range(len(porosities)):
        target_phi_current = porosities[i]
        if target_phi_current <= 1e-7:
            continue

        available_space = ~im_total
        remaining_ratio = available_space.mean()

        if i == 0:  # 大孔
            current_steps = 4
        elif i == 1:  # 中孔
            current_steps = 2
        else:  # 微孔
            current_steps = 0

        gen_threshold = (target_phi_current / remaining_ratio) * 0.95
        iter_count = 0
        while iter_count < 20:
            iter_count += 1
            layer_mask = generate_evolved_layer_mask(shape, bloss[i], gen_threshold, steps=current_steps)
            new_pores = layer_mask & available_space
            current_actual_phi = new_pores.mean()

            if abs(current_actual_phi - target_phi_current) / target_phi_current < 0.02 or current_actual_phi > target_phi_current:
                im_total = im_total | new_pores
                print(
                    f"层级 {i} ({names[i]}) 锁定: 尝试 {iter_count} 次, 步数 {current_steps}, 实际占比: {current_actual_phi:.4f}")
                break
            else:
                gap = target_phi_current - current_actual_phi
                gen_threshold += (gap / remaining_ratio) * 0.8
        gc.collect()
    return im_total


# ===============================
# 4. 可视化与统计分析 (含非线性动态预补偿逻辑)
# ===============================
def visualize_hierarchical_porosity(porosities, bloss, global_steps=1):
    target_porosities = porosities
    target_total_phi = sum(porosities)
    shape = (512, 512, 512)

    # --- 改进：基于层级自身权重的动态预补偿 ---
    macro_t, meso_t, micro_t = target_porosities

    # 1. 微孔补偿：补偿率直接关联微孔自身的密度
    # 逻辑：微孔越多，演化时“并合”概率越高，因此补偿强度随 micro_t 增加
    # 这里使用 2.0 作为增益系数，可根据 512 分辨率下的观察值微调
    k_micro_self = 0.01 * micro_t
    comp_micro = micro_t * (1.0 + k_micro_self)

    # 2. 中孔补偿：中孔越多，越容易合并成大孔；同时要考虑微孔迁入的压力
    # 逻辑：中孔预设值需要缩小，缩小的程度由中孔自身的密度决定
    k_meso_self = 0.01 * meso_t
    comp_meso = max(0.01, meso_t * (1.0 - k_meso_self))

    # 3. 大孔：作为结构的终点，维持原样生成
    comp_macro = macro_t

    # 4. 归一化：确保总孔隙率守恒
    comp_total = comp_macro + comp_meso + comp_micro
    scale = target_total_phi / (comp_total + 1e-10)

    compensated_p = (comp_macro * scale, comp_meso * scale, comp_micro * scale)

    print(f"\n--- 层级自相关补偿报告 ---")
    print(f"原始预设 -> 补偿后生成预设:")
    print(f"大孔: {macro_t:.3f} -> {compensated_p[0]:.4f}")
    print(f"中孔: {meso_t:.3f} -> {compensated_p[1]:.4f} (补偿率: -{k_meso_self * 100:.1f}%)")
    print(f"微孔: {micro_t:.3f} -> {compensated_p[2]:.4f} (补偿率: +{k_micro_self * 100:.1f}%)")
    print(f"---------------------------\n")

    # --- 生成逻辑 ---
    print(f"--- 正在生成 3D 模型 (隔离演化填充模式) ---")
    final_im = hierarchical_porosity_generation_isolated(shape, compensated_p, bloss)

    # --- 统一演化逻辑 ---
    if global_steps > 0:
        print(f"--- 正在执行最终 {global_steps} 次全局统一微调 ---")
        temp_field = final_im.astype(np.float32)
        # 这里的 gamma 也可以根据你的需要调整，gamma 越大，并合效应越明显
        refined_field = phase_field_evolution(temp_field, steps=global_steps, dt=0.1, gamma=0.005)
        final_im = refined_field > 0.5

    # --- 统计逻辑 ---
    print("--- 正在统计各级孔隙实际占比... ---")
    struct_large = np.ones((15, 15, 15))
    struct_medium = np.ones((5, 5, 5))

    im_large = spim.binary_opening(final_im, structure=struct_large)
    im_medium_total = spim.binary_opening(final_im, structure=struct_medium)

    actual_phi_total = np.mean(final_im)
    actual_phi_large = np.mean(im_large)
    actual_phi_medium = max(0, np.mean(im_medium_total) - actual_phi_large)
    actual_phi_micro = max(0, actual_phi_total - np.mean(im_medium_total))

    # 计算连通性
    C_eff = external_connected_fraction(final_im)
    tau_eff = effective_tortuosity(final_im)

    # 打印最终对比表
    print("\n" + "=" * 55)
    print(f"{'孔隙层级':<15} | {'目标设定值':<12} | {'最终模型实际值':<12}")
    print("-" * 55)
    print(f"{'总孔隙率':<15} | {target_total_phi:<15.4f} | {actual_phi_total:<15.4f}")
    print(f"{'大孔 (Macro)':<15} | {target_porosities[0]:<15.4f} | {actual_phi_large:<15.4f}")
    print(f"{'中孔 (Meso)':<15} | {target_porosities[1]:<15.4f} | {actual_phi_medium:<15.4f}")
    print(f"{'微孔 (Micro)':<15} | {target_porosities[2]:<15.4f} | {actual_phi_micro:<15.4f}")
    print("-" * 55)
    print(f"连通部分占比 (C_eff): {C_eff:.4f}")
    print(f"有效曲折度 (tau_eff): {tau_eff:.4f}")
    print("=" * 55 + "\n")

    # [此处省略原有的 Mayavi 渲染逻辑，保持不变]

    # 渲染逻辑
    final_im_render = final_im.astype(np.float32)
    del final_im;
    gc.collect()

    # 1. 创建画布
    mlab.figure(size=(1000, 1000), bgcolor=(1, 1, 1))
    src = mlab.pipeline.scalar_field(final_im_render)

    # 2. 这里的 coefficient 逻辑保持你原有的
    coefficient = 0.3 if bloss[0] <= 3 else (0.5 if bloss[0] <= 7 else 0.1)

    # 3. 绘制等值面（保持原样）
    mlab.pipeline.iso_surface(src, contours=[
        final_im_render.min() + coefficient * (final_im_render.max() - final_im_render.min())], color=(0, 0, 1),
                              opacity=0.4)
    mlab.pipeline.iso_surface(src,
                              contours=[final_im_render.max() - 0.1 * (final_im_render.max() - final_im_render.min())])

    # 4. 绘制边框（保持原样）
    outline = mlab.pipeline.outline(src)
    outline.actor.property.line_width = 3
    outline.actor.property.color = (0, 0, 0)

    # --- 新增步骤：设置视角并保存图片 ---
    # 设置一个标准的 3D 等轴侧视角 (方位角, 仰角, 距离)
    mlab.view(azimuth=135, elevation=65, distance='auto')

    # 生成文件名（包含实际孔隙率）并执行保存
    # size=(2000, 2000) 确保图片足够清晰，可用于论文
    save_name = f"model_phi_{actual_phi_total:.3f}.png"
    print(f"--- 正在保存 3D 渲染图至: {save_name} ---")
    mlab.savefig(save_name, size=(3000, 3000))




    mlab.figure(size=(800, 800), bgcolor=(1, 1, 1))
    src = mlab.pipeline.scalar_field(final_im_render)
    coefficient = 0.3 if bloss[0] <= 3 else (0.5 if bloss[0] <= 7 else 0.1)
    mlab.pipeline.iso_surface(src, contours=[
        final_im_render.min() + coefficient * (final_im_render.max() - final_im_render.min())], color=(0, 0, 1),
                              opacity=0.4)
    mlab.pipeline.iso_surface(src,
                              contours=[final_im_render.max() - 0.1 * (final_im_render.max() - final_im_render.min())])
    outline = mlab.pipeline.outline(src)
    outline.actor.property.line_width = 3
    outline.actor.property.color = (0, 0, 0)
    mlab.view(azimuth=135, elevation=65, distance='auto')
    mlab.savefig(f"compensated_model_{actual_phi_total:.2f}.png", size=(2000, 2000))
    mlab.show()


if __name__ == "__main__":
    # 你可以在这里设置 global_steps 为 1 或其他次数
    visualize_hierarchical_porosity(
        porosities=(0, 0.3099, 0.2407),
        bloss=(0.5, 2.0, 8.0),
        global_steps=1
    )