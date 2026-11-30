"""V7 = 0,5 x V6 (modèles entraînés sur tout le train, 5 graines) + 0,5 x bagging sur les plis
(chaque composante entraînée sur 5 sous-ensembles à 80 %, arrêt précoce sur le pli restant, prédictions test moyennées).
Même recette V2 : fxcm, fxsev, Tweedie 1,5, mse ; mêmes poids NNLS."""
import json, pickle, time, numpy as np, pandas as pd, lightgbm as lgb, warnings
from v4common import load, BASE
warnings.filterwarnings("ignore"); t0 = time.time()
d = load()
X = d["X"].drop(columns=[c for c in d["X"].columns if c.startswith("DEP_")]); Xt = d["Xt"][X.columns]
CH, AA, N, AAt, ids, fold = d["CH"], d["AA"], d["N"], d["AAt"], d["ids"], d["fold"]; CHp = np.maximum(CH, 0)
w = json.load(open("blend.json"))["weights"]
es = lambda: [lgb.early_stopping(150, verbose=False)]
preds = {k: [] for k in ["fxcm", "fxsev", "tweedie", "mse"]}
for k in range(5):
    tr, va = fold != k, fold == k; t = time.time()
    dtr = lgb.Dataset(X[tr], N[tr] / AA[tr], weight=AA[tr])
    m = lgb.train({**BASE, "objective": "poisson", "metric": "poisson", "seed": 10 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], N[va] / AA[va], weight=AA[va], reference=dtr)], callbacks=es())
    fr = m.predict(Xt)
    Ntr, CHtr = N[tr], CH[tr]; cmv = np.where(Ntr > 0, CHtr / np.maximum(Ntr, 1), 0); pos = (Ntr > 0) & (cmv > 0); claims = Ntr > 0
    ms = lgb.train({**BASE, "objective": "gamma", "min_child_samples": 100, "num_leaves": 7, "seed": 10 + k}, lgb.Dataset(X[tr][pos], cmv[pos], weight=Ntr[pos]), 300)
    p0 = (CHtr == 0)[claims].mean(); cm_bar = CHtr.sum() / Ntr.sum()
    kk = cm_bar / np.average(ms.predict(X[tr][claims]) * (1 - p0), weights=Ntr[claims])
    preds["fxcm"].append(fr * cm_bar * AAt); preds["fxsev"].append(fr * ms.predict(Xt) * (1 - p0) * kk * AAt)
    dtr = lgb.Dataset(X[tr], CHp[tr] / AA[tr], weight=AA[tr])
    m = lgb.train({**BASE, "objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "tweedie", "seed": 10 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], CHp[va] / AA[va], weight=AA[va], reference=dtr)], callbacks=es())
    preds["tweedie"].append(m.predict(Xt) * AAt)
    dtr = lgb.Dataset(X[tr], CH[tr])
    m = lgb.train({**BASE, "objective": "regression", "metric": "rmse", "min_child_samples": 1000, "seed": 10 + k}, dtr, 4000,
                  valid_sets=[lgb.Dataset(X[va], CH[va], reference=dtr)], callbacks=es())
    preds["mse"].append(m.predict(Xt))
    print(f"pli {k} ok {time.time()-t:.0f}s", flush=True)
bag = {k: np.mean(v, 0) for k, v in preds.items()}
charge_bag = np.maximum(sum(w[c] * bag[c] for c in bag), 0)
v6 = pd.read_csv("submission_V6.csv"); assert (v6.ID.values == ids).all()
charge = 0.5 * v6.CHARGE.values + 0.5 * charge_bag
freq = 0.5 * v6.FREQ.values + 0.5 * np.mean([p / (cm_bar * AAt) for p in preds["fxcm"]], 0)
sub = pd.DataFrame({"ID": ids, "FREQ": freq, "CM": charge / (freq * AAt), "ANNEE_ASSURANCE": AAt, "CHARGE": charge})
sub.to_csv("submission_V7.csv", index=False); pickle.dump(bag, open("test_preds_bag_v7.pkl", "wb"))
print("bagging seul vs V6 : corr", np.corrcoef(charge_bag, v6.CHARGE)[0, 1].round(4), "| moy", charge_bag.mean().round(1), v6.CHARGE.mean().round(1))
print("colonnes ok | NaN", sub.isna().sum().sum(), "| neg", (sub[["FREQ", "CM", "CHARGE"]] < 0).sum().sum(), "| cohérence", np.abs(sub.FREQ * sub.CM * sub.ANNEE_ASSURANCE - sub.CHARGE).max(),
      "| corr V6", np.corrcoef(sub.CHARGE, v6.CHARGE)[0, 1].round(4), "| écrit submission_V7.csv", round(time.time() - t0))
