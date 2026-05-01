import os
import math
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from scipy.optimize import differential_evolution
from catboost import CatBoostRegressor, CatBoostClassifier

# ==========================================
# 1. 路径与模型加载
# ==========================================
MODEL_DIR = "saved_models"
DATA_FILE = "Data_cleaned.xlsx"
FEATURE_COLS_FILE = os.path.join(MODEL_DIR, "feature_cols.joblib")
SCALER_FILE = os.path.join(MODEL_DIR, "scaler_X.joblib")

MODEL_FILES = {
    "SSA": os.path.join(MODEL_DIR, "cat_SSA.cbm"),
    "PV": os.path.join(MODEL_DIR, "cat_PV.cbm"),
    "Micro": os.path.join(MODEL_DIR, "cat_Micro.cbm"),
    "Meso": os.path.join(MODEL_DIR, "cat_Meso.cbm"),
    "Macro_clf": os.path.join(MODEL_DIR, "cat_macro_classifier.cbm"),
    "Macro_log": os.path.join(MODEL_DIR, "cat_macro_log.cbm"),
    "Macro_res1": os.path.join(MODEL_DIR, "cat_macro_resid1.cbm"),
    "Macro_res2": os.path.join(MODEL_DIR, "cat_macro_resid2.cbm"),
}

M_C, M_H, M_O = 12.01, 1.008, 16.00
KOH_BASE = {"BI": 1.00, "EI": 0.00, "OI": 0.10}


# ==========================================
# 2. 核心特征工程
# ==========================================
def build_feature_vector(fixed: Dict[str, float], candidate: Dict[str, float], feature_cols: List[str]):
    feat = dict.fromkeys(feature_cols, 0.0)
    for k, v in fixed.items():
        if k in feat: feat[k] = float(v)

    cb_on = 1.0 if candidate.get("CB", 0) >= 0.5 else 0.0
    pro_o_on = 1.0 if candidate.get("Pro-O", 0) >= 0.5 else 0.0
    pro_a_on = 1.0 if candidate.get("Pro-A", 0) >= 0.5 else 0.0
    post_a_on = 1.0 if candidate.get("Post-A", 0) >= 0.5 else 0.0
    feat["CB"], feat["Pro-O"], feat["Pro-A"], feat["Post-A"] = cb_on, pro_o_on, pro_a_on, post_a_on

    if cb_on > 0.5:
        t1, time1 = float(candidate.get("Temp1", 0)), float(candidate.get("Time1", 0))
        feat["Temp1"], feat["Time1"] = t1, time1
        feat["HTI1"] = time1 * math.exp(t1 / 500.0)
    else:
        feat["Temp1"], feat["Time1"], feat["HTI1"] = 0.0, 0.0, 0.0

    ratio_val = float(candidate.get("ratio", 1.0))
    for a in ["None", "NaOH", "KOH", "K2CO3", "ZnCl2", "Gas"]:
        feat[a] = 1.0 if a == "KOH" else 0.0
    feat["KOH_ratio"] = ratio_val

    feat["Temp2"], feat["Time2"] = float(candidate.get("Temp2", 0)), float(candidate.get("Time2", 0))
    feat["HR"] = float(candidate.get("HR", 0))

    if post_a_on > 0.5:
        feat["HTI2"] = feat["Time2"] * math.exp(feat["Temp2"] / 800.0)
    else:
        feat["HTI2"] = 0.0

    wC, wH, wO, VM = feat["C"], feat["H"], feat["O"], feat["VM"]
    nC, nH, nO = wC / M_C, wH / M_H, wO / M_O
    feat["OFI"], feat["HI"] = nO / (nC + 1e-12), nH / (nC + 1e-12)
    feat["AI"], feat["VPI"] = nC / (nH + nO + 1e-12), VM / (nC + nH + 1e-12)
    feat["BI"], feat["EI"], feat["OI"] = KOH_BASE["BI"] / ratio_val, 0.0, KOH_BASE["OI"] / ratio_val

    return np.array([max(0.0, feat.get(c, 0.0)) for c in feature_cols])


def predict_all(models, scaler, f_cols, x_vec):
    Xs = scaler.transform(x_vec.reshape(1, -1))
    preds = {t: max(0.0, float(models[t].predict(Xs)[0])) for t in ["SSA", "PV", "Micro", "Meso"]}
    prob = models["Macro_clf"].predict_proba(Xs)[0, 1]
    res = float(models["Macro_res1"].predict(Xs)[0] + models["Macro_res2"].predict(Xs)[0])
    macro_raw = max(0.0, math.exp(models["Macro_log"].predict(Xs)[0]) - 1e-9 + res)
    preds["Macro"] = macro_raw if prob > 0.25 else 0.0
    return preds


# ==========================================
# 3. 反向寻优类
# ==========================================
class CarbonOptimizer:
    def __init__(self, models, scaler, f_cols, df_ref, targets):
        self.models, self.scaler, self.f_cols = models, scaler, f_cols
        self.targets = targets
        self.scales = {t: 1.0 / (df_ref[t].mean() + 1e-12) for t in ["SSA", "PV", "Micro", "Meso", "Macro"]}

    def objective(self, x, fixed, keys):
        candidate = {keys[i]: x[i] for i in range(len(keys))}
        x_vec = build_feature_vector(fixed, candidate, self.f_cols)
        preds = predict_all(self.models, self.scaler, self.f_cols, x_vec)

        weights = {"SSA": 6.0, "PV": 1.5, "Micro": 4.0, "Meso": 1.0, "Macro": 0.2}
        error = 0.0
        for t in ["SSA", "PV", "Micro", "Meso", "Macro"]:
            error += weights[t] * ((preds[t] - self.targets.get(t, 0)) * self.scales[t]) ** 2

        penalty = 0.0
        if candidate["CB"] >= 0.5 and candidate["Temp2"] <= candidate["Temp1"]:
            penalty += 50000
        return error + penalty


# ==========================================
# 4. 执行与双结果输出
# ==========================================
def run_and_print_result(name, bounds, opt_engine, fixed_material, keys, models, scaler, f_cols, targets):
    print(f"\n🚀 正在启动优化：{name} ...")
    res = differential_evolution(opt_engine.objective, bounds, args=(fixed_material, keys),
                                 maxiter=100, popsize=20, polish=True, seed=42)

    raw_res = {keys[i]: res.x[i] for i in range(len(keys))}
    report = {}
    for s in ["CB", "Pro-O", "Pro-A", "Post-A"]:
        report[s] = 1 if raw_res[s] >= 0.5 else 0

    # 参数屏蔽逻辑
    if report["CB"] == 1:
        t1_out = raw_res["Temp1"]
        time1_out = raw_res["Time1"]
    else:
        t1_out = -1.0
        time1_out = -1.0

    final_vec = build_feature_vector(fixed_material, raw_res, f_cols)
    final_preds = predict_all(models, scaler, f_cols, final_vec)

    print("-" * 50)
    print(f"【方案报告：{name}】")
    print("-" * 50)
    print(f"工艺组合: 预氧化:{'√' if report['Pro-O'] else '×'} | 预酸洗:{'√' if report['Pro-A'] else '×'} | 预碳化:{'√' if report['CB'] else '×'} | 后酸洗:{'√' if report['Post-A'] else '×'}")
    print(f"浸渍比 (Ratio) : {raw_res['ratio']:.2f}")
    print(f"升温速率 (HR)  : {raw_res['HR']:.1f} ℃/min") # 新增输出项
    print(f"预碳化 T1/t1  : {t1_out:.1f} ℃ / {time1_out:.2f} h")
    print(f"活化温度 T2    : {raw_res['Temp2']:.1f} ℃")
    print(f"活化时间 t2    : {raw_res['Time2']:.2f} h")
    print("-" * 50)
    print("预测性能 vs 目标性能:")
    for t in ["SSA", "PV", "Micro", "Meso", "Macro"]:
        p, g = final_preds[t], targets[t]
        print(f"  {t:<6} -> 预测: {p:>7.2f} (目标 {g:>7.2f}) 偏离: {abs(p - g) / (g + 1e-12) * 100:.1f}%")
    print("-" * 50)


if __name__ == "__main__":
    f_cols = joblib.load(FEATURE_COLS_FILE)
    scaler = joblib.load(SCALER_FILE)
    df_ref = pd.read_excel(DATA_FILE)
    models = {k: (CatBoostClassifier() if "clf" in k else CatBoostRegressor()) for k in MODEL_FILES}
    for k, p in MODEL_FILES.items(): models[k].load_model(p)

    my_targets = {"SSA": 1100, "PV": 0.62, "Micro": 0.6, "Meso": 0.4, "Macro": 0.00}
    my_fixed_material = {"C": 0.586, "H": 0.034, "O": 0.378, "VM": 0.316, "Ash": 0.206,
                         "TP": 0, "AC": 0, "BC": 1, "LC": 0, "Coke": 0, "CA": 0}  #烟煤
    # my_fixed_material = {"C": 0.768, "H": 0.026, "O": 0.053, "VM": 0.13, "Ash": 0.11,
    #                      "TP": 0, "AC": 1, "BC": 0, "LC": 0, "Coke": 0, "CA": 0} # 无烟煤
    # my_fixed_material = {"C": 0.772, "H": 0.017, "O": 0.208, "VM": 0.134, "Ash": 0.155,
    #                      "TP": 0, "AC": 0, "BC": 0, "LC": 0, "Coke": 1, "CA": 0} # 焦炭
    opt_engine = CarbonOptimizer(models, scaler, f_cols, df_ref, my_targets)
    keys = ["ratio", "CB", "Pro-O", "Pro-A", "Post-A", "HR", "Temp1", "Time1", "Temp2", "Time2"]

    # --- 策略 A：常规/中低温区 ---
    bounds_A = [(0.0, 1.2), (0, 1), (0, 1), (0, 1), (0, 1), (1.0, 15.0),
                (350.0, 700.0), (0.1, 2.0), (600.0, 750.0), (0.5, 3.0)]

    # --- 策略 B：强制高温活化区 ---
    bounds_B = [(0.0, 1.2), (0, 1), (0, 1), (0, 1), (0, 1), (1.0, 15.0),
                (350.0, 700.0), (0.1, 2.0), (750.0, 900.0), (0.5, 3.0)]

    run_and_print_result("方案 A (常规/中低温区)", bounds_A, opt_engine, my_fixed_material, keys, models, scaler, f_cols, my_targets)
    run_and_print_result("方案 B (强制高温活化区)", bounds_B, opt_engine, my_fixed_material, keys, models, scaler, f_cols, my_targets)