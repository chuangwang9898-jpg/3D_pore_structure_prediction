def calculate_carbon_porosity_v3(precursor_type, ssa, pv, micro, meso, macro):
    """
    根据实测PV计算总孔隙率，并按比例拆分为微/中/大孔孔隙率
    单位: ssa (m2/g), 其他均为 (cm3/g), 密度 (g/cm3)
    """

    # 预设真密度字典
    density_map = {
        "无烟煤": 1.50, "烟煤": 1.35, "褐煤": 1.30,
        "焦炭": 1.90, "沥青": 1.25, "粉煤灰": 2.40
    }

    if precursor_type not in density_map:
        return f"错误：未定义前驱体类型 '{precursor_type}'"

    rho_true = density_map[precursor_type]

    # 1. 首先计算总孔隙率 (基于您输入的实测 PV)
    # 公式: epsilon = PV / (PV + 1/rho_true)
    v_sample = pv + (1 / rho_true)
    total_porosity = (pv / v_sample) * 100

    # 2. 计算各级孔隙在“总孔容”中的占比
    # 这样即使 micro+meso+macro 不完全等于 pv，也能按比例分配总孔隙率
    pore_sum = micro + meso + macro

    # 如果孔容总和不为0，进行比例分配
    if pore_sum > 0:
        micro_p = total_porosity * (micro / pore_sum)
        meso_p = total_porosity * (meso / pore_sum)
        macro_p = total_porosity * (macro / pore_sum)
    else:
        micro_p = meso_p = macro_p = 0.0

    # 3. 输出结果
    print(f"--- {precursor_type} 基材料孔隙结构报告 ---")
    print(f"【输入数据】 PV: {pv} cm3/g | SSA: {ssa} m2/g")
    print(f"【计算常数】 真密度: {rho_true} g/cm3")
    print(f"【最终结果】")
    print(f"    - 总孔隙率 (Total): {total_porosity:.2f}%")
    print(f"    ------------------------------")
    print(f"    - 微孔孔隙率 (Micro): {micro_p:.2f}%")
    print(f"    - 中孔孔隙率 (Meso):  {meso_p:.2f}%")
    print(f"    - 大孔孔隙率 (Macro): {macro_p:.2f}%")

    # 验证加和是否等于总孔隙率
    print(f"    - 验证加和: {micro_p + meso_p + macro_p:.2f}%")
    print("-" * 45)

    return total_porosity


# --- 这样调用就不会报错了，参数里带上 pv ---
calculate_carbon_porosity_v3(
    precursor_type="沥青",
    ssa=1495.8,
    pv=0.98,
    micro=0.4371,
    meso=0.5629,
    macro=0.00
)

