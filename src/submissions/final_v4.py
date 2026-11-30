"""Version finale (V4) : mélange NNLS de [fxsev, moyenne de 4 Tweedie 1,2, mse] (poids hors pli),
chaque composante entraînée sur tout le train avec 3 graines moyennées. Écrit submission_V4.csv."""
import json, pickle, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from scipy.optimize import nnls
from v4common import load, BASE
warnings.filterwarnings("ignore")
t0 = time.time()
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")]); Xt = d["Xt"][X.columns]
CH, AA, N, AAt, ids = d["CH"], d["AA"], d["N"], d["AAt"], d["ids"]; CHp = np.maximum(CH, 0)

# --- poids du mélange sur les prédictions hors pli (plis d'origine) ---
o1 = pd.read_pickle("oof.pkl"); o4 = pd.read_pickle("oof_v4.pkl")
T4 = pickle.load(open("v4_tune.pkl", "rb")); T5 = pickle.load(open("v5_tune.pkl", "rb"))
tw_avg = np.mean([o4.tw12.values, T4["ff03"]["oof"], T5["ff03_catsmooth"]["oof"], T5["ff03_extra"]["oof"]], 0)
P = np.column_stack([o1.fxsev.values, tw_avg, o1.mse.values]); w, _ = nnls(P, CH)
rm = lambda p: float(np.sqrt(np.mean((CH - p) ** 2)))
print("poids [fxsev, tweedie_moy4, mse] =", w.round(3), "| RMSE hors pli (poids pleins)", round(rm(P @ w), 2), flush=True)

# --- nombres d'itérations : moyenne des arrêts précoces x 1,1 ---
it_tw = {"ref": int(np.mean(json.load(open("cv4_results.json"))["iters"]["tw12"]) * 1.1),
         "ff03": int(np.mean(T4["ff03"]["iters"]) * 1.1), "ff03cs": int(np.mean(T5["ff03_catsmooth"]["iters"]) * 1.1),
         "ff03x": int(np.mean(T5["ff03_extra"]["iters"]) * 1.1)}
it_mse = int(np.mean(json.load(open("cv_results.json"))["iters"]["mse"]) * 1.1)
it_freq = int(np.mean(json.load(open("cv4_results.json"))["iters"].get("freq", json.load(open("cv_results.json"))["iters"]["freq"])) * 1.1)
print("itérations", it_tw, "mse", it_mse, "freq", it_freq, flush=True)

SEEDS = [0, 1, 2]
TW = {"objective": "tweedie", "tweedie_variance_power": 1.2}
TW_VARIANTS = {"ref": {}, "ff03": {"feature_fraction": 0.3},
               "ff03cs": {"feature_fraction": 0.3, "cat_smooth": 50, "min_data_per_group": 200, "cat_l2": 50},
               "ff03x": {"feature_fraction": 0.3, "extra_trees": True}}
def avg_seeds(params, dataset_fn, n_iter, predict):
    return np.mean([predict(lgb.train({**params, "seed": s}, dataset_fn(), n_iter)) for s in SEEDS], 0)

# 1) quatre Tweedie moyennés
tw_t = []
for nm, extra in TW_VARIANTS.items():
    tw_t.append(avg_seeds({**BASE, **TW, **extra}, lambda: lgb.Dataset(X, CHp / AA, weight=AA), it_tw[nm], lambda m: m.predict(Xt) * AAt))
    print("tweedie", nm, "ok", round(time.time() - t0), "s", flush=True)
tw_t = np.mean(tw_t, 0)
# 2) régression directe
mse_t = avg_seeds({**BASE, "objective": "regression", "min_child_samples": 1000}, lambda: lgb.Dataset(X, CH), it_mse, lambda m: m.predict(Xt))
print("mse ok", round(time.time() - t0), "s", flush=True)
# 3) fréquence Poisson x coût gamma recalé
freq_t = avg_seeds({**BASE, "objective": "poisson"}, lambda: lgb.Dataset(X, N / AA, weight=AA), it_freq, lambda m: m.predict(Xt))
cmv = np.where(N > 0, CH / np.maximum(N, 1), 0); pos = (N > 0) & (cmv > 0); claims = N > 0
sev_models = [lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7, "seed": s}, lgb.Dataset(X[pos], cmv[pos], weight=N[pos]), 300) for s in SEEDS]
p0 = (CH == 0)[claims].mean(); cm_bar = CH.sum() / N.sum()
sev_tr = np.mean([m.predict(X[claims]) for m in sev_models], 0); k = cm_bar / np.average(sev_tr * (1 - p0), weights=N[claims])
fxsev_t = freq_t * np.mean([m.predict(Xt) for m in sev_models], 0) * (1 - p0) * k * AAt
print("fréquence x coût ok", round(time.time() - t0), "s", flush=True)

charge = np.maximum(np.column_stack([fxsev_t, tw_t, mse_t]) @ w, 0)
sub = pd.DataFrame({"ID": ids, "FREQ": freq_t, "CM": charge / (freq_t * AAt), "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
sub.to_csv("submission_V4.csv", index=False)
pickle.dump({"fxsev": fxsev_t, "tw": tw_t, "mse": mse_t, "freq": freq_t, "w": w}, open("test_preds_v4.pkl", "wb"))
ex = pd.read_csv("submission_example.csv"); v3 = pd.read_csv("submission_V3.csv")
print("colonnes", list(sub.columns) == list(ex.columns), "| ID", (sub.ID.values == ex.ID.values).all(), "| NaN", sub.isna().sum().sum(),
      "| neg", (sub[["FREQ", "CM", "CHARGE"]] < 0).sum().sum(), "| cohérence", np.abs(sub.FREQ * sub.CM * sub.ANNEE_ASSURANCE - sub.CHARGE).max())
print("CHARGE moyenne", sub.CHARGE.mean().round(1), "| corr V3", np.corrcoef(sub.CHARGE, v3.CHARGE)[0, 1].round(3), "| écrit submission_V4.csv", round(time.time() - t0), "s")
