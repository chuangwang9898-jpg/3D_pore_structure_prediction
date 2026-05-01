import os
import math
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score
from sklearn.model_selection import KFold

# ==========================================
# 1. 配置信息
# ==========================================
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
DATA_FILE = "Data_cleaned.xlsx"
MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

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
ACTIVATOR_BASE = {
    "KOH": {"BI": 1.00, "EI": 0.00, "OI": 0.10},
    "NaOH": {"BI": 0.80, "EI": 0.00, "OI": 0.08},
    "K2CO3": {"BI": 0.40, "EI": 0.00, "OI": 0.30},
    "ZnCl2": {"BI": 0.05, "EI": 1.00, "OI": 0.00},
    "CO2": {"BI": 0.00, "EI": 0.15, "OI": 1.00},
    "H2O": {"BI": 0.00, "EI": 0.05, "OI": 0.80},
    "Gas": {"BI": 0.00, "EI": 0.10, "OI": 0.90},
    "None": {"BI": 0.00, "EI": 0.00, "OI": 0.00},
}


# ==========================================
# 2. 特征工程函数 (高精度回退版)
# ==========================================
def compute_derived_from_base(base: Dict[str, float]) -> Dict[str, float]:
    out = {}
    wC, wH, wO = base.get("C", 0.0), base.get("H", 0.0), base.get("O", 0.0)
    VM, Ash = base.get("VM", 0.0), base.get("Ash", 0.0)
    nC, nH, nO = wC / M_C, wH / M_H, wO / M_O
    out["n_C"], out["n_H"], out["n_O"] = nC, nH, nO
    # 恢复旧版高 R2 算式：使用原始质量比进行除法
    out["OFI"] = (wO / M_O) / (wC / M_C + 1e-12)
    out["HI"] = (wH / M_H) / (wC / M_C + 1e-12)
    out["AI"] = nC / (nH + nO + 1e-12)
    out["VPI"] = VM / (nC + nH + 1e-12)
    return out


def compute_BIO_from_activator(activator: str, ratio: float) -> Tuple[float, float, float]:
    if activator in ["None", None] or ratio <= 0: return 0.0, 0.0, 0.0
    base = ACTIVATOR_BASE.get(activator, ACTIVATOR_BASE["None"])
    return base["BI"] / (ratio + 1e-12), base["EI"] / (ratio + 1e-12), base["OI"] / (ratio + 1e-12)


def build_feature_vector(fixed: Dict[str, float], candidate: Dict[str, float], feature_cols: List[str]):
    feat = dict.fromkeys(feature_cols, 0.0)
    for k, v in fixed.items():
        if k in feat: feat[k] = float(v)
    for k, v in candidate.items():
        if k in ["activator", "ratio"]: continue
        if k in feat: feat[k] = float(v)

    activ = candidate.get("activator", "None")
    ratio_val = float(candidate.get("ratio", 0.0))
    for a in ACTIVATOR_BASE.keys():
        if a in feat: feat[a] = 1.0 if a == activ else 0.0

    # 比例列填充
    ratio_col = f"{activ}_ratio"
    if ratio_col in feat: feat[ratio_col] = ratio_val

    # 恢复旧版 HTI 逻辑：允许缺失值 (-1) 通过指数转换映射
    if feat.get("CB", 0) >= 0.5:
        feat["HTI1"] = feat.get("Time1", 0) * math.exp(feat.get("Temp1", 0) / 500.0)
    if feat.get("Post-A", 0) >= 0.5:
        feat["HTI2"] = feat.get("Time2", 0) * math.exp(feat.get("Temp2", 0) / 800.0)

    feat["BI"], feat["EI"], feat["OI"] = compute_BIO_from_activator(activ, ratio_val)
    base_elements = {k: feat.get(k, 0.0) for k in ["C", "H", "O", "VM", "Ash"]}
    derived = compute_derived_from_base(base_elements)
    for k, v in derived.items(): feat[k] = v
    return np.array([feat.get(c, 0.0) for c in feature_cols])


# ==========================================
# 3. 训练模块 (回归原值物理拟合)
# ==========================================
def train_models_cv():
    if not os.path.exists(DATA_FILE): return
    df = pd.read_excel(DATA_FILE)
    print(f"📊 正在处理 {len(df)} 条数据，执行高 R2 逻辑深度训练...")

    targets = ["SSA", "PV", "Micro", "Meso", "Macro"]
    potential_cols = [c for c in df.columns if c not in targets]
    feature_cols = [c for c in potential_cols if df[c].dtype.kind in "biufc"]
    extra_list = ["HTI1", "HTI2", "BI", "EI", "OI", "OFI", "HI", "AI", "VPI", "n_C", "n_H", "n_O"]
    for extra in extra_list:
        if extra not in feature_cols: feature_cols.append(extra)

    X_list = [build_feature_vector({k: r[k] for k in potential_cols if k in r},
                                   {"activator": r.get("activator", "None"), "ratio": r.get("ratio", 0.0)},
                                   feature_cols) for _, r in df.iterrows()]
    X = np.array(X_list)
    joblib.dump(feature_cols, FEATURE_COLS_FILE)
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    joblib.dump(scaler, SCALER_FILE)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_params = {
        'iterations': 4000, 'learning_rate': 0.03, 'depth': 7,
        'l2_leaf_reg': 10, 'random_strength': 1.2, 'bagging_temperature': 0.2,
        'od_type': 'Iter', 'od_wait': 100, 'verbose': False, 'random_seed': 42
    }

    print("-" * 65)
    print(f"{'Target':<10} | {'Train R2':<15} | {'Val R2 (CV)':<15}")
    print("-" * 65)

    for t in ["SSA", "PV", "Micro", "Meso"]:
        y = df[t].fillna(0).values
        # 修正点：SSA 取消 log1p，直接使用原值拟合
        t_r2_list, v_r2_list = [], []
        for train_idx, val_idx in kf.split(X_scaled):
            model = CatBoostRegressor(**reg_params)
            model.fit(X_scaled[train_idx], y[train_idx], eval_set=(X_scaled[val_idx], y[val_idx]), use_best_model=True)
            t_r2_list.append(r2_score(y[train_idx], model.predict(X_scaled[train_idx])))
            v_r2_list.append(r2_score(y[val_idx], model.predict(X_scaled[val_idx])))

        CatBoostRegressor(**reg_params).fit(X_scaled, y).save_model(MODEL_FILES[t])
        print(f"{t:<10} | {np.mean(t_r2_list):.4f}        | {np.mean(v_r2_list):.4f}")

    # Macro 逻辑
    y_macro = df["Macro"].fillna(0).values
    y_clf = (y_macro > 0).astype(int)
    CatBoostClassifier(iterations=1000, verbose=False).fit(X_scaled, y_clf).save_model(MODEL_FILES["Macro_clf"])
    mask = y_macro > 0
    if mask.any():
        log_m = CatBoostRegressor(iterations=1500, verbose=False).fit(X_scaled[mask], np.log(y_macro[mask] + 1e-9))
        log_m.save_model(MODEL_FILES["Macro_log"])
        res_val = y_macro - (np.exp(log_m.predict(X_scaled)) - 1e-9)
        CatBoostRegressor(iterations=1000, verbose=False).fit(X_scaled, res_val).save_model(MODEL_FILES["Macro_res1"])
        CatBoostRegressor(iterations=1000, verbose=False).fit(X_scaled, res_val).save_model(MODEL_FILES["Macro_res2"])

    print("-" * 65)
    print("✅ SSA 物理拟合与 R2 逻辑修复完成。")


# ==========================================
# 4. 加载与预测 (同步移除 expm1)
# ==========================================
def load_all_resources():
    f, s = joblib.load(FEATURE_COLS_FILE), joblib.load(SCALER_FILE)
    models = {k: (CatBoostClassifier() if "clf" in k else CatBoostRegressor()) for k in MODEL_FILES}
    for k, m in models.items(): m.load_model(MODEL_FILES[k])
    return models, s, f


def predict_forward(models, scaler, feature_cols, x_raw):
    Xs = scaler.transform(x_raw.reshape(1, -1))
    # 修正点：SSA 直接预测原值
    preds = {t: max(0.0, float(models[t].predict(Xs)[0])) for t in ["SSA", "PV", "Micro", "Meso"]}
    prob = models["Macro_clf"].predict_proba(Xs)[0, 1]
    res = float(models["Macro_res1"].predict(Xs)[0] + models["Macro_res2"].predict(Xs)[0])
    preds["Macro_prob"], preds["Macro"] = prob, (
        max(0.0, math.exp(models["Macro_log"].predict(Xs)[0]) - 1e-9 + res) if prob > 0.25 else 0.0)
    return preds


if __name__ == "__main__":
    train_models_cv()
    m, s, f = load_all_resources()
    test_fixed = {"TP": 1, "C": 0.911, "H": 0.053, "O": 0.023, "VM": 0.454, "Ash": 0.001}
    test_cand = {"activator": "KOH", "ratio": 0.48, "CB": 0, "Temp1": -1, "Time1": -1, "HR": 5, "Post-A": 1,
                 "Temp2": 700, "Time2": 2}
    res = predict_forward(m, s, f, build_feature_vector(test_fixed, test_cand, f))
    print("\n--- 修复版预测结果 ---")
    for k, v in res.items():
        if k == "SSA":
            unit = " m²/g"
        elif k == "Macro_prob":
            unit = " (Probability)"
        elif k in "PV":
            unit = " cm³/g"
        else:
            unit = ""
        print(f"{k:<10}: {v:.4f}{unit}")